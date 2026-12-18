use std::collections::VecDeque;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use serde::{Deserialize, Serialize};
use transcribe_rs::onnx::Quantization;
use transcribe_rs::onnx::moonshine::{MoonshineModel, MoonshineVariant};
use transcribe_rs::whisper_cpp::{WhisperEngine, WhisperLoadParams};
use transcribe_rs::{OrtAccelerator, SpeechModel, TranscribeOptions, set_ort_accelerator};

const TARGET_SAMPLE_RATE: u32 = 16_000;
const VAD_FRAME_SAMPLES: usize = 256; // Earshot requires 256 samples (16 ms @ 16 kHz)
const PRE_ROLL_FRAMES: usize = 10; // ~160 ms kept before speech starts
const SILENCE_HANGOVER_FRAMES: usize = 32; // ~512 ms of silence ends an utterance
const MIN_UTTERANCE_SAMPLES: usize = 4_800; // Ignore bursts shorter than 0.3 s
/// Cap a single utterance at 30 seconds so sustained noise cannot grow memory
/// unboundedly and long monologues flush periodically.
const MAX_UTTERANCE_SAMPLES: usize = 30 * TARGET_SAMPLE_RATE as usize;

const DEFAULT_MODEL_URL: &str = "https://blob.handy.computer/moonshine-base.tar.gz";

const USAGE: &str = "\
Usage: archon-voice [OPTIONS]

Options:
  --model-dir <PATH>    Path to the Moonshine base model directory
                        (default: $XDG_DATA_HOME/archon/models/moonshine-base
                         or ~/.local/share/archon/models/moonshine-base)
  --engine <NAME>       STT engine: moonshine (default) or whisper
  --whisper-model <P>   Path to the Whisper GGML model file (with --engine whisper;
                        default: ~/.local/share/archon/models/whisper/ggml-large-v3-turbo.bin)
  --gpu                 Use GPU for Whisper inference (requires a GPU-enabled build,
                        e.g. `--features voice-cuda` / `voice-vulkan` / `voice-metal`)
  --language <LANG>     Transcription language code (default: en)
  --json                Emit newline-delimited JSON events on stdout
  --inject              Forward each transcript to a running Archon instance
                        via its IPC listener (default 127.0.0.1:47810; override
                        with ARCHON_IPC_HOST / ARCHON_IPC_PORT).
                        Requires Archon started with `--listen`; exits non-zero
                        if no instance is listening.
  --submit              With --inject, auto-submit the text instead of staging
                        it in the prompt box (default: stage only).
  --notify              Send desktop notifications (via notify-send): a single
                        'Ready' notification with a Cancel button when listening
                        starts, plus each transcript result and any errors.
                        Useful when running without a persistent terminal.
  --skill <NAME>        With --inject, prepend `@<NAME>` to each transcript so
                        Archon activates that skill (e.g. `--skill feature` sends
                        `@feature <transcript>`). Requires --inject.
  --loop                Keep listening for more utterances after each transcript.
                        Default is one-shot: stop and release the mic after the
                        first transcribed utterance.
  -h, --help            Show this help and exit

Transcribes microphone input using a local STT engine (Moonshine or Whisper).
Stop cleanly by sending `stop` or `{\"cmd\":\"stop\"}` on stdin (or closing stdin),
pressing Ctrl+C, or sending SIGTERM (e.g. `pkill archon-voice`). Cancelling
releases the microphone immediately and discards any in-progress utterance.
";

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliOptions {
    engine: String,
    model_dir: PathBuf,
    whisper_model_path: PathBuf,
    use_gpu: bool,
    language: String,
    json: bool,
    inject: bool,
    submit: bool,
    skill: Option<String>,
    one_shot: bool,
    show_help: bool,
    notify: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum VoiceEvent {
    Loading { model_dir: String },
    Listening,
    Speaking,
    Transcribing,
    Transcript { text: String },
    Error { message: String },
    Stopped,
}

#[derive(Debug, Deserialize)]
struct ControlCommand {
    cmd: String,
}

enum LoopMsg {
    Audio(Vec<f32>),
    Stop { flush: bool },
}

#[derive(Debug, Clone, PartialEq)]
enum VadAction {
    SpeechStarted,
    /// Speech ended without meeting the minimum voiced duration (e.g. a click
    /// or cough); callers can transition UI indicators back to `Listening`.
    SpeechCancelled,
    Utterance(Vec<f32>),
}

/// Default XDG data path for the Moonshine base model:
/// `$XDG_DATA_HOME/archon/models/moonshine-base` (or `~/.local/share/archon/models/moonshine-base`).
fn default_model_dir() -> PathBuf {
    dirs::data_dir()
        .map(|d| d.join("archon").join("models").join("moonshine-base"))
        .unwrap_or_else(|| PathBuf::from("models/moonshine-base"))
}

/// Default XDG data path for the Whisper GGML model file:
/// `$XDG_DATA_HOME/archon/models/whisper/ggml-large-v3-turbo.bin`.
fn default_whisper_model_path() -> PathBuf {
    dirs::data_dir()
        .map(|d| {
            d.join("archon")
                .join("models")
                .join("whisper")
                .join("ggml-large-v3-turbo.bin")
        })
        .unwrap_or_else(|| PathBuf::from("models/whisper/ggml-large-v3-turbo.bin"))
}

/// Voice settings read from the Archon config file (`~/.config/archon/config.toml`).
/// Only the fields relevant to the standalone sidecar are deserialized.
#[derive(Debug, Default, Deserialize)]
struct VoiceConfig {
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    whisper_use_gpu: Option<bool>,
    #[serde(default)]
    whisper_model_path: Option<String>,
}

/// Loads the `[voice]` section from the Archon config file, if it exists.
/// Returns `None` when the file is missing or unparseable (non-fatal).
fn load_voice_config() -> Option<VoiceConfig> {
    let config_path = dirs::config_dir()?.join("archon").join("config.toml");
    let content = std::fs::read_to_string(&config_path).ok()?;
    let parsed: toml::Value = toml::from_str(&content).ok()?;
    let voice_table = parsed.get("voice")?;
    let engine = voice_table
        .get("engine")
        .and_then(|v| v.as_str())
        .map(String::from);
    let language = voice_table
        .get("language")
        .and_then(|v| v.as_str())
        .map(String::from);
    let whisper_use_gpu = voice_table.get("whisper_use_gpu").and_then(|v| v.as_bool());
    let whisper_model_path = voice_table
        .get("whisper_model_path")
        .and_then(|v| v.as_str())
        .map(String::from)
        .filter(|s| !s.is_empty());
    Some(VoiceConfig {
        engine,
        language,
        whisper_use_gpu,
        whisper_model_path,
    })
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    // Load config-file defaults (CLI args override these).
    let cfg = load_voice_config();

    let mut model_dir: Option<PathBuf> = None;
    let mut language = cfg
        .as_ref()
        .and_then(|c| c.language.clone())
        .unwrap_or_else(|| String::from("en"));
    let mut json = false;
    let mut inject = false;
    let mut submit = false;
    let mut notify = false;
    let mut skill: Option<String> = None;
    let mut one_shot = true;
    let mut show_help = false;
    let mut engine = cfg
        .as_ref()
        .and_then(|c| c.engine.clone())
        .unwrap_or_else(|| String::from("moonshine"));
    let mut whisper_model_path: Option<PathBuf> = cfg
        .as_ref()
        .and_then(|c| c.whisper_model_path.clone())
        .map(PathBuf::from);
    let mut use_gpu = cfg.as_ref().and_then(|c| c.whisper_use_gpu).unwrap_or(true);

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                show_help = true;
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--inject" => {
                inject = true;
                i += 1;
            }
            "--submit" => {
                submit = true;
                i += 1;
            }
            "--notify" => {
                notify = true;
                i += 1;
            }
            "--loop" => {
                one_shot = false;
                i += 1;
            }
            "--skill" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("Missing value for --skill\n\n{USAGE}"))?;
                if value.trim().is_empty() {
                    return Err(format!("--skill cannot be empty\n\n{USAGE}"));
                }
                skill = Some(value.clone());
                i += 2;
            }
            "--model-dir" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("Missing value for --model-dir\n\n{USAGE}"))?;
                if value.trim().is_empty() {
                    return Err(format!("--model-dir cannot be empty\n\n{USAGE}"));
                }
                model_dir = Some(PathBuf::from(value));
                i += 2;
            }
            "--language" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("Missing value for --language\n\n{USAGE}"))?;
                if value.trim().is_empty() {
                    return Err(format!("--language cannot be empty\n\n{USAGE}"));
                }
                language = value.clone();
                i += 2;
            }
            "--engine" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("Missing value for --engine\n\n{USAGE}"))?;
                if value.trim().is_empty() {
                    return Err(format!("--engine cannot be empty\n\n{USAGE}"));
                }
                engine = value.clone();
                i += 2;
            }
            "--whisper-model" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("Missing value for --whisper-model\n\n{USAGE}"))?;
                if value.trim().is_empty() {
                    return Err(format!("--whisper-model cannot be empty\n\n{USAGE}"));
                }
                whisper_model_path = Some(PathBuf::from(value));
                i += 2;
            }
            "--gpu" => {
                use_gpu = true;
                i += 1;
            }
            other => {
                if let Some(value) = other.strip_prefix("--model-dir=") {
                    if value.trim().is_empty() {
                        return Err(format!("--model-dir cannot be empty\n\n{USAGE}"));
                    }
                    model_dir = Some(PathBuf::from(value));
                    i += 1;
                } else if let Some(value) = other.strip_prefix("--language=") {
                    if value.trim().is_empty() {
                        return Err(format!("--language cannot be empty\n\n{USAGE}"));
                    }
                    language = value.to_string();
                    i += 1;
                } else if let Some(value) = other.strip_prefix("--engine=") {
                    if value.trim().is_empty() {
                        return Err(format!("--engine cannot be empty\n\n{USAGE}"));
                    }
                    engine = value.to_string();
                    i += 1;
                } else if let Some(value) = other.strip_prefix("--whisper-model=") {
                    if value.trim().is_empty() {
                        return Err(format!("--whisper-model cannot be empty\n\n{USAGE}"));
                    }
                    whisper_model_path = Some(PathBuf::from(value));
                    i += 1;
                } else if let Some(value) = other.strip_prefix("--skill=") {
                    if value.trim().is_empty() {
                        return Err(format!("--skill cannot be empty\n\n{USAGE}"));
                    }
                    skill = Some(value.to_string());
                    i += 1;
                } else {
                    return Err(format!("Unknown argument: {other}\n\n{USAGE}"));
                }
            }
        }
    }

    if submit && !inject {
        return Err("--submit requires --inject\n\n{USAGE}".to_string());
    }

    if skill.is_some() && !inject {
        return Err("--skill requires --inject\n\n{USAGE}".to_string());
    }

    let normalized_engine = engine.trim().to_ascii_lowercase();
    if normalized_engine != "moonshine" && normalized_engine != "whisper" {
        return Err(format!(
            "Unknown --engine '{engine}' (expected 'moonshine' or 'whisper')\n\n{USAGE}"
        ));
    }

    Ok(CliOptions {
        engine: normalized_engine,
        model_dir: model_dir.unwrap_or_else(default_model_dir),
        whisper_model_path: whisper_model_path.unwrap_or_else(default_whisper_model_path),
        use_gpu,
        language,
        json,
        inject,
        submit,
        skill,
        one_shot,
        show_help,
        notify,
    })
}

/// Parses a single stdin control line. Returns `true` if it requests a graceful stop.
fn parse_stop_command(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.eq_ignore_ascii_case("stop") || trimmed.eq_ignore_ascii_case("quit") {
        return true;
    }
    if let Ok(cmd) = serde_json::from_str::<ControlCommand>(trimmed) {
        return cmd.cmd.eq_ignore_ascii_case("stop") || cmd.cmd.eq_ignore_ascii_case("quit");
    }
    false
}

#[derive(Clone)]
struct EventEmitter {
    json: bool,
    inject: bool,
    submit: bool,
    skill: Option<String>,
    out: Arc<Mutex<io::Stdout>>,
    /// The most recent failed `--inject` delivery, if any. A failed inject is
    /// fatal: `run()` surfaces this so the process exits non-zero.
    inject_error: Arc<Mutex<Option<String>>>,
    /// When true, send a desktop notification (via `notify-send`) after each
    /// transcript result and on errors, so the caller does not need a
    /// persistent terminal to see the outcome.
    notify: bool,
}

impl EventEmitter {
    fn new(json: bool, inject: bool, submit: bool, skill: Option<String>, notify: bool) -> Self {
        Self {
            json,
            inject,
            submit,
            skill,
            out: Arc::new(Mutex::new(io::stdout())),
            inject_error: Arc::new(Mutex::new(None)),
            notify,
        }
    }

    /// Records a failed `--inject` delivery so the session can fail with a
    /// non-zero exit code instead of silently succeeding.
    fn record_inject_error(&self, message: String) {
        if let Ok(mut guard) = self.inject_error.lock() {
            *guard = Some(message);
        }
    }

    fn emit(&self, event: &VoiceEvent) {
        if self.json {
            if let Ok(line) = serde_json::to_string(event)
                && let Ok(mut guard) = self.out.lock()
            {
                let _ = writeln!(guard, "{line}");
                let _ = guard.flush();
            }
            return;
        }

        match event {
            VoiceEvent::Listening => {
                if self.inject {
                    eprintln!(
                        "Listening... Injecting transcripts into Archon (Ctrl+C or `stop` to quit)."
                    );
                } else {
                    eprintln!(
                        "Listening... Speak into your microphone (Ctrl+C or `stop` to quit)."
                    );
                }
                // The single "Ready — speak now" notification (with a Cancel action
                // button) is sent from `run()` on the first ready transition rather than
                // here, because wiring up the Cancel button requires access to the
                // stop-request / loop-channel state that only exists in `run()`.
            }
            // `Loading` / `Speaking` / `Transcribing` / `Stopped` are intentionally
            // silent in the human-readable path so the only pre-utterance line the user
            // sees is the `Listening...` banner. The events are still emitted for JSON
            // mode and the TUI's status indicator. (The previous "Loading model…"
            // notification was removed so only a single startup notification appears —
            // see `send_ready_notification_with_cancel` in `run()`.)
            VoiceEvent::Loading { .. }
            | VoiceEvent::Speaking
            | VoiceEvent::Transcribing
            | VoiceEvent::Stopped => {}
            VoiceEvent::Transcript { text } => {
                if let Ok(mut guard) = self.out.lock() {
                    let _ = writeln!(guard, ">> {text}");
                    let _ = guard.flush();
                }
                if self.inject {
                    // Prepend the requested skill so Archon's `submit_prompt()`
                    // pipeline activates it (e.g. `@feature <transcript>`). The
                    // raw transcript above is left unprefixed for display.
                    let send_text = match &self.skill {
                        Some(name) => format!("@{name} {text}"),
                        None => text.clone(),
                    };
                    match send_to_archon(&send_text, self.submit) {
                        Ok(reply) => {
                            eprintln!("  [injected: {reply}]");
                            if self.notify {
                                send_notification(
                                    "Archon Voice",
                                    &format!("✓ {text}\n(injected: {reply})"),
                                    false,
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("  [inject failed: {e}]");
                            if self.notify {
                                send_notification("Archon Voice", &format!("✗ {text}\n{e}"), true);
                            }
                            // A failed inject (e.g. no Archon instance listening)
                            // is fatal: record it so `run()` exits non-zero.
                            self.record_inject_error(e);
                        }
                    }
                } else if self.notify {
                    send_notification("Archon Voice", &format!("✓ {text}"), false);
                }
            }
            VoiceEvent::Error { message } => {
                eprintln!("Error: {message}");
                if self.notify {
                    send_notification("Archon Voice", &format!("Error: {message}"), true);
                }
            }
        }
    }
}

/// Sends a desktop notification via `notify-send`.
///
/// The `notify-send` round-trip runs in a background thread and is awaited with
/// a bounded timeout, so a slow or hung D-Bus daemon can never stall the caller
/// (this is invoked on every transcript/error from the transcription worker).
/// On timeout we log and continue; the orphaned `notify-send` finishes on its
/// own or is reaped when the process exits. Failures are logged to stderr and
/// `/tmp/archon-voice-notify.log` for diagnostics.
///
/// Uses critical urgency for errors so the notification persists until
/// dismissed by the user (dunst `critical` notifications do not auto-expire).
fn send_notification(title: &str, body: &str, urgent: bool) {
    use std::time::Duration;

    let mut cmd = std::process::Command::new("notify-send");
    cmd.args(["-a", "archon-voice"]);
    if urgent {
        cmd.arg("-u").arg("critical");
    }
    cmd.args([title, body]);

    // `cmd.output()` blocks until the child exits; running it inline would let a
    // hung notify-send stall the caller indefinitely. Delegate to a thread and
    // wait with a bounded timeout instead.
    let (tx, rx) = mpsc::channel::<Result<std::process::Output, std::io::Error>>();
    let _worker = thread::spawn(move || {
        let _ = tx.send(cmd.output());
    });

    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(out)) => {
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                eprintln!(
                    "[archon-voice] notify-send failed ({}): {}",
                    out.status,
                    stderr.trim()
                );
                log_notify_error(title, &format!("exit {}: {}", out.status, stderr.trim()));
            }
        }
        Ok(Err(e)) => {
            eprintln!("[archon-voice] failed to spawn notify-send: {e}");
            log_notify_error(title, &format!("spawn error: {e}"));
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            eprintln!("[archon-voice] notify-send timed out; continuing without blocking");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            eprintln!("[archon-voice] notify-send worker exited unexpectedly");
        }
    }
}

/// Returns `true` if the `notify-send --action` stdout indicates the user clicked
/// the Cancel button. `notify-send` prints the clicked action's id to stdout on
/// click (here, `cancel`); an empty or different value means the notification was
/// dismissed or no action was selected.
fn cancel_action_selected(stdout: &str) -> bool {
    stdout.trim() == "cancel"
}

/// Sends the single startup "Ready — speak now" notification with a **Cancel**
/// action button, and cancels the voice session if the user clicks it.
///
/// `notify-send --action=cancel=Cancel` blocks until the user either clicks the
/// Cancel button or dismisses the notification; on click it prints the action id
/// (`cancel`) to stdout and exits. This must be called from a dedicated thread
/// (the caller must not block): when the user clicks Cancel we trigger the same
/// graceful-stop path as SIGINT/SIGTERM — set `stop_requested` and send a
/// non-flushing `Stop` so the microphone is released immediately and any
/// in-progress utterance is discarded.
///
/// Deliberately does NOT set `cancelled_by_signal`, so no redundant "Cancelled"
/// notification is sent: the user already saw and clicked the Cancel button.
fn send_ready_notification_with_cancel(
    stop_requested: Arc<AtomicBool>,
    loop_tx_slot: Arc<Mutex<Option<mpsc::Sender<LoopMsg>>>>,
) {
    use std::process::Stdio;

    let mut cmd = std::process::Command::new("notify-send");
    cmd.args(["-a", "archon-voice"]);
    cmd.arg("--action").arg("cancel=Cancel");
    cmd.args(["--", "Archon Voice", "Ready — speak now"]);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let (tx, rx) = mpsc::channel::<Result<std::process::Output, std::io::Error>>();
    let _worker = thread::spawn(move || {
        let _ = tx.send(cmd.output());
    });

    // Block until `notify-send` returns (user clicked Cancel or dismissed it).
    match rx.recv() {
        Ok(Ok(out)) => {
            if cancel_action_selected(&String::from_utf8_lossy(&out.stdout)) {
                eprintln!("\n[Cancel clicked — cancelling voice input]");
                stop_requested.store(true, Ordering::SeqCst);
                if let Ok(guard) = loop_tx_slot.lock()
                    && let Some(ref tx) = *guard
                {
                    let _ = tx.send(LoopMsg::Stop { flush: false });
                }
            }
        }
        Ok(Err(e)) => {
            eprintln!("[archon-voice] failed to spawn notify-send: {e}");
        }
        Err(_) => {
            eprintln!("[archon-voice] notify-send worker exited unexpectedly");
        }
    }
}

/// Appends a notification failure to a log file for post-hoc diagnosis.
///
/// The transcript `body` is intentionally NOT written: it can contain sensitive
/// spoken content, and the log lives in shared `/tmp`. Only non-sensitive
/// context (title, error reason, D-Bus address) is recorded. On Unix the file
/// is created owner-only (`0600`) as defense-in-depth.
fn log_notify_error(title: &str, error: &str) {
    use std::io::Write;
    let path = "/tmp/archon-voice-notify.log";
    if let Some(mut f) = open_notify_log(path) {
        let dbus = std::env::var("DBUS_SESSION_BUS_ADDRESS").unwrap_or_else(|_| "<unset>".into());
        let _ = writeln!(f, "{} | {} | {error} | DBUS={dbus}", chrono_now(), title);
    }
}

/// Opens the notification-failure log for appending, creating it owner-only
/// (`0600`) on Unix so it is not world-readable on multi-user systems.
fn open_notify_log(path: &str) -> Option<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)
            .ok()
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
    }
}

/// Returns a short timestamp string without pulling in `chrono`.
fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Simple epoch-seconds is sufficient for debugging.
    format!("epoch={secs}")
}

fn validate_model_dir(model_dir: &Path) -> Result<(), String> {
    if !model_dir.is_dir() {
        return Err(format!(
            "Moonshine model directory not found at '{}'. \
             Run `archon voice download` (or extract {DEFAULT_MODEL_URL} there).",
            model_dir.display()
        ));
    }

    let has_entry = std::fs::read_dir(model_dir)
        .map_err(|e| {
            format!(
                "Failed to read model directory '{}': {e}",
                model_dir.display()
            )
        })?
        .filter_map(Result::ok)
        .any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_none_or(|name| !name.starts_with('.'))
        });

    if !has_entry {
        return Err(format!(
            "Moonshine model directory '{}' is empty. \
             Run `archon voice download` (or extract {DEFAULT_MODEL_URL} there).",
            model_dir.display()
        ));
    }

    Ok(())
}

/// Verifies that the Whisper GGML model file exists and is non-empty.
fn validate_whisper_model(model_path: &Path) -> Result<(), String> {
    if !model_path.is_file() {
        return Err(format!(
            "Whisper model file not found at '{}'. \n\
             Run `archon voice download --engine whisper` (or download a GGML model there).",
            model_path.display()
        ));
    }

    let size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        return Err(format!(
            "Whisper model file '{}' is empty.",
            model_path.display()
        ));
    }

    Ok(())
}

fn load_model(
    is_whisper: bool,
    model_path: &Path,
    use_gpu: bool,
) -> Result<Box<dyn SpeechModel>, Box<dyn Error>> {
    if is_whisper {
        // Silence whisper.cpp / GGML's default stderr logging (model-load dumps,
        // backend init, KV/compute-buffer sizes, etc.) so the only line the user
        // sees before an utterance is our `Listening...` banner. With neither
        // `whisper-rs/log_backend` nor `whisper-rs/tracing_backend` enabled, this
        // installs no-op callbacks that discard all whisper/GGML log messages.
        // Safe to call repeatedly.
        whisper_rs::install_logging_hooks();
        // Whisper (whisper.cpp) uses its own accelerator; `use_gpu` is a no-op
        // fallback to CPU when the crate was built without a GPU backend.
        let params = WhisperLoadParams {
            use_gpu,
            ..Default::default()
        };
        return Ok(Box::new(WhisperEngine::load_with_params(
            model_path, params,
        )?));
    }

    // Configure GPU acceleration before loading the Moonshine ONNX model.
    set_ort_accelerator(OrtAccelerator::Auto);

    Ok(Box::new(MoonshineModel::load(
        model_path,
        MoonshineVariant::Base,
        &Quantization::FP32,
    )?))
}

/// Simple linear resampler from mic sample rate to 16 kHz mono f32.
fn to_16k_mono<T>(input: &[T], channels: usize, in_rate: u32) -> Vec<f32>
where
    T: Sample,
    f32: FromSample<T>,
{
    if channels == 0 || in_rate == 0 || input.is_empty() {
        return Vec::new();
    }

    let mono: Vec<f32> = input
        .chunks_exact(channels)
        .map(|frame| frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32)
        .collect();

    if in_rate == TARGET_SAMPLE_RATE || mono.is_empty() {
        return mono;
    }

    let ratio = f64::from(in_rate) / f64::from(TARGET_SAMPLE_RATE);
    let out_len = (mono.len() as f64 / ratio) as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = mono[idx];
            let b = *mono.get(idx + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}

fn build_typed_input_stream<T>(
    device: &cpal::Device,
    stream_config: &cpal::StreamConfig,
    channels: usize,
    sample_rate: u32,
    audio_tx: mpsc::Sender<LoopMsg>,
    err_emitter: EventEmitter,
) -> Result<cpal::Stream, Box<dyn Error>>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        stream_config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let resampled = to_16k_mono(data, channels, sample_rate);
            if !resampled.is_empty() {
                let _ = audio_tx.send(LoopMsg::Audio(resampled));
            }
        },
        move |err| {
            err_emitter.emit(&VoiceEvent::Error {
                message: format!("Audio stream error: {err}"),
            });
        },
        None,
    )?;
    Ok(stream)
}

fn build_input_stream_for_config(
    device: &cpal::Device,
    config: cpal::SupportedStreamConfig,
    audio_tx: mpsc::Sender<LoopMsg>,
    err_emitter: EventEmitter,
) -> Result<cpal::Stream, Box<dyn Error>> {
    let channels = config.channels() as usize;
    let sample_rate = config.sample_rate().0;
    let sample_format = config.sample_format();
    let stream_config: cpal::StreamConfig = config.into();

    match sample_format {
        SampleFormat::F32 => build_typed_input_stream::<f32>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::I16 => build_typed_input_stream::<i16>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::U16 => build_typed_input_stream::<u16>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::I32 => build_typed_input_stream::<i32>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::U32 => build_typed_input_stream::<u32>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::I8 => build_typed_input_stream::<i8>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::U8 => build_typed_input_stream::<u8>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        SampleFormat::F64 => build_typed_input_stream::<f64>(
            device,
            &stream_config,
            channels,
            sample_rate,
            audio_tx,
            err_emitter,
        ),
        other => Err(format!("Unsupported microphone sample format: {other}").into()),
    }
}

/// Frame-by-frame VAD utterance segmenter with pre-roll, silence hangover,
/// minimum voiced-duration filtering, maximum utterance cap, and clean flush on stop.
struct VadSegmenter {
    pending: Vec<f32>,
    pre_roll: VecDeque<[f32; VAD_FRAME_SAMPLES]>,
    utterance: Vec<f32>,
    voiced_samples: usize,
    speaking: bool,
    silence_frames: usize,
}

impl VadSegmenter {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES),
            utterance: Vec::new(),
            voiced_samples: 0,
            speaking: false,
            silence_frames: 0,
        }
    }

    fn is_speaking(&self) -> bool {
        self.speaking
    }

    fn push_samples<F>(&mut self, chunk: &[f32], mut is_voice_frame: F) -> Vec<VadAction>
    where
        F: FnMut(&[f32; VAD_FRAME_SAMPLES]) -> bool,
    {
        let mut actions = Vec::new();
        self.pending.extend_from_slice(chunk);

        while self.pending.len() >= VAD_FRAME_SAMPLES {
            let mut frame = [0.0f32; VAD_FRAME_SAMPLES];
            for (dst, src) in frame
                .iter_mut()
                .zip(self.pending.drain(..VAD_FRAME_SAMPLES))
            {
                *dst = src;
            }

            let is_voice = is_voice_frame(&frame);

            if is_voice {
                if !self.speaking {
                    self.speaking = true;
                    self.voiced_samples = 0;
                    for prev in &self.pre_roll {
                        self.utterance.extend_from_slice(prev);
                    }
                    self.pre_roll.clear();
                    actions.push(VadAction::SpeechStarted);
                }
                self.silence_frames = 0;
                self.voiced_samples += VAD_FRAME_SAMPLES;
                self.utterance.extend_from_slice(&frame);

                if self.utterance.len() >= MAX_UTTERANCE_SAMPLES {
                    self.speaking = false;
                    self.silence_frames = 0;
                    self.voiced_samples = 0;
                    actions.push(VadAction::Utterance(std::mem::take(&mut self.utterance)));
                }
            } else if self.speaking {
                self.utterance.extend_from_slice(&frame);
                self.silence_frames += 1;

                if self.silence_frames >= SILENCE_HANGOVER_FRAMES
                    || self.utterance.len() >= MAX_UTTERANCE_SAMPLES
                {
                    self.speaking = false;
                    self.silence_frames = 0;
                    let voiced = self.voiced_samples;
                    self.voiced_samples = 0;

                    if voiced >= MIN_UTTERANCE_SAMPLES {
                        actions.push(VadAction::Utterance(std::mem::take(&mut self.utterance)));
                    } else {
                        self.utterance.clear();
                        actions.push(VadAction::SpeechCancelled);
                    }
                }
            } else {
                if self.pre_roll.len() == PRE_ROLL_FRAMES {
                    self.pre_roll.pop_front();
                }
                self.pre_roll.push_back(frame);
            }
        }

        actions
    }

    /// Flushes any in-progress speech utterance (used when stopping gracefully
    /// so the user's final words are not dropped).
    fn flush(&mut self) -> Option<Vec<f32>> {
        self.speaking = false;
        self.silence_frames = 0;
        let voiced = self.voiced_samples;
        self.voiced_samples = 0;
        self.pre_roll.clear();
        self.pending.clear();

        if voiced >= MIN_UTTERANCE_SAMPLES {
            Some(std::mem::take(&mut self.utterance))
        } else {
            self.utterance.clear();
            None
        }
    }
}

/// Spawns a background thread that watches for SIGINT (Ctrl+C) and SIGTERM
/// (e.g. `pkill archon-voice`, or a second compositor hotkey) and translates
/// either into a graceful cancel: it sets `stop_requested` and sends a
/// non-flushing `Stop` to the VAD loop so the microphone is released
/// immediately and any in-progress utterance is discarded (a deliberate cancel
/// should not inject or announce a half-finished sentence).
///
/// A second signal force-exits, covering the case where the graceful stop is
/// stuck (e.g. a long inference call) — tap cancel once to stop cleanly, twice
/// to hard-kill. Returns the thread handle so the caller keeps it alive for the
/// duration of `run()`.
///
/// The desktop notification is intentionally NOT sent from this thread: the
/// main thread may exit (killing all threads) before this thread reaches that
/// point. Instead, we set `cancelled_by_signal` and the main thread sends the
/// notification after cleanup, just before returning.
#[cfg(unix)]
fn spawn_signal_stop_handler(
    stop_requested: Arc<AtomicBool>,
    loop_tx_slot: Arc<Mutex<Option<mpsc::Sender<LoopMsg>>>>,
    cancelled_by_signal: Arc<AtomicBool>,
) -> Option<thread::JoinHandle<()>> {
    use signal_hook::consts::signal::{SIGINT, SIGTERM};
    use signal_hook::iterator::Signals;

    Some(thread::spawn(move || {
        let mut signals = match Signals::new([SIGINT, SIGTERM]) {
            Ok(signals) => signals,
            Err(e) => {
                eprintln!("Warning: could not install signal handler: {e}");
                return;
            }
        };

        let mut first = true;
        for sig in signals.forever() {
            let name = if sig == SIGINT { "SIGINT" } else { "SIGTERM" };
            if first {
                first = false;
                eprintln!("\n[{name} received — cancelling voice input]");
                stop_requested.store(true, Ordering::SeqCst);
                cancelled_by_signal.store(true, Ordering::SeqCst);
                if let Ok(guard) = loop_tx_slot.lock()
                    && let Some(ref tx) = *guard
                {
                    let _ = tx.send(LoopMsg::Stop { flush: false });
                }
            } else {
                eprintln!("\n[{name} received again — forcing exit]");
                std::process::exit(130);
            }
        }
    }))
}

/// Non-Unix fallback: SIGINT/SIGTERM do not exist, so there is no external
/// signal-based cancel path (the stdin watcher remains the only stop mechanism).
#[cfg(not(unix))]
fn spawn_signal_stop_handler(
    _stop_requested: Arc<AtomicBool>,
    _loop_tx_slot: Arc<Mutex<Option<mpsc::Sender<LoopMsg>>>>,
    _cancelled_by_signal: Arc<AtomicBool>,
) -> Option<thread::JoinHandle<()>> {
    None
}

fn run(opts: CliOptions, emitter: &EventEmitter) -> Result<(), Box<dyn Error>> {
    // 0. Pre-flight: if `--inject` is set, verify an Archon IPC listener is
    //    reachable *before* paying for model load + mic capture + inference.
    //    Without this the user would wait through the entire transcription
    //    pipeline only to discover there is no instance to inject into.
    if opts.inject {
        let (host, port) = archon_endpoint();
        check_archon_reachable(&host, port)?;
    }

    // 1. Resolve the active engine and its model path, then validate before
    //    touching any inference runtime.
    let is_whisper = opts.engine == "whisper";
    let model_path: PathBuf = if is_whisper {
        opts.whisper_model_path.clone()
    } else {
        opts.model_dir.clone()
    };
    if is_whisper {
        validate_whisper_model(&model_path)?;
    } else {
        validate_model_dir(&model_path)?;
    }

    // 2. Spawn the stdin control watcher *before* loading the model so a stop
    //    command or parent EOF arriving during `Loading` aborts cleanly without
    //    ever opening the microphone.
    //
    // In one-shot mode the app manages its own lifetime (stops after the first
    // transcript), so we skip the watcher: an immediately-closed stdin (e.g.
    // when launched from a compositor hotkey with no terminal) must not
    // trigger an early exit before the microphone is even opened.
    let stop_requested = Arc::new(AtomicBool::new(false));
    let cancelled_by_signal = Arc::new(AtomicBool::new(false));
    let loop_tx_slot: Arc<Mutex<Option<mpsc::Sender<LoopMsg>>>> = Arc::new(Mutex::new(None));
    if !opts.one_shot {
        let watcher_stop = Arc::clone(&stop_requested);
        let watcher_tx_slot = Arc::clone(&loop_tx_slot);
        let _stdin_watcher = thread::spawn(move || {
            let stdin = io::stdin();
            let mut lock = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                let flush = match lock.read_line(&mut line) {
                    Ok(0) | Err(_) => false,
                    Ok(_) => {
                        if !parse_stop_command(&line) {
                            continue;
                        }
                        true
                    }
                };
                watcher_stop.store(true, Ordering::SeqCst);
                if let Ok(guard) = watcher_tx_slot.lock()
                    && let Some(ref tx) = *guard
                {
                    let _ = tx.send(LoopMsg::Stop { flush });
                }
                break;
            }
        });
    }

    // 2b. Install a SIGINT/SIGTERM handler so the session can be cancelled from
    //     outside — Ctrl+C in a terminal, or `pkill archon-voice` / a second
    //     compositor hotkey when launched without a TTY (the common one-shot +
    //     `--notify` case). This is the only reliable cancel path in one-shot
    //     mode, where the stdin watcher above is intentionally skipped.
    let _signal_handler = spawn_signal_stop_handler(
        Arc::clone(&stop_requested),
        Arc::clone(&loop_tx_slot),
        Arc::clone(&cancelled_by_signal),
    );

    emitter.emit(&VoiceEvent::Loading {
        model_dir: model_path.display().to_string(),
    });

    // 3. Load the speech model (Whisper or Moonshine).
    let mut model = load_model(is_whisper, &model_path, opts.use_gpu)?;
    if stop_requested.load(Ordering::SeqCst) {
        emitter.emit(&VoiceEvent::Stopped);
        return Ok(());
    }

    let options = TranscribeOptions {
        language: Some(opts.language),
        ..Default::default()
    };

    // 4. Register the VAD loop channel with the stdin watcher *before* opening
    //    the microphone, then re-check `stop_requested` to close any race window.
    let (loop_tx, loop_rx) = mpsc::channel::<LoopMsg>();
    if let Ok(mut guard) = loop_tx_slot.lock() {
        *guard = Some(loop_tx.clone());
    }
    if stop_requested.load(Ordering::SeqCst) {
        emitter.emit(&VoiceEvent::Stopped);
        return Ok(());
    }

    // 5. Shared coordination flags so the worker knows whether to transition
    //    the UI back to `listening` after finishing an utterance.
    let is_speaking = Arc::new(AtomicBool::new(false));
    let is_stopping = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(AtomicUsize::new(0));

    // 6. Dedicated transcription worker thread so inference never blocks VAD.
    let (utterance_tx, utterance_rx) = mpsc::sync_channel::<Vec<f32>>(4);
    let worker_emitter = emitter.clone();
    let worker_speaking = Arc::clone(&is_speaking);
    let worker_stopping = Arc::clone(&is_stopping);
    let worker_in_flight = Arc::clone(&in_flight);
    // One-shot: after the first successful transcript, ask the VAD loop to stop
    // and release the microphone instead of looping back to listen for more.
    let worker_one_shot = opts.one_shot;
    let worker_loop_tx = loop_tx.clone();

    let worker = thread::spawn(move || {
        while let Ok(samples) = utterance_rx.recv() {
            let mut stop_after = false;
            match model.transcribe(&samples, &options) {
                Ok(res) => {
                    let text = res.text.trim();
                    if !text.is_empty() {
                        if worker_one_shot {
                            // One-shot capture complete: mark stopping and signal
                            // the VAD loop *before* emitting (which may block on
                            // `--inject` TCP I/O) so the mic is released immediately
                            // and no post-transcript VAD events fire. `flush: false`
                            // because this utterance was already transcribed;
                            // `Stopped` is still emitted only after `worker.join()`.
                            stop_after = true;
                            worker_stopping.store(true, Ordering::SeqCst);
                            let _ = worker_loop_tx.send(LoopMsg::Stop { flush: false });
                        }
                        worker_emitter.emit(&VoiceEvent::Transcript {
                            text: text.to_string(),
                        });
                        // A failed `--inject` is fatal: stop processing further
                        // utterances and signal the VAD loop (mirroring the
                        // one-shot path above) so `run()` releases the mic and
                        // exits non-zero promptly instead of idling until stdin
                        // closes.
                        if worker_emitter
                            .inject_error
                            .lock()
                            .map(|g| g.is_some())
                            .unwrap_or(false)
                        {
                            worker_stopping.store(true, Ordering::SeqCst);
                            let _ = worker_loop_tx.send(LoopMsg::Stop { flush: false });
                            break;
                        }
                    }
                }
                Err(e) => {
                    worker_emitter.emit(&VoiceEvent::Error {
                        message: format!("Transcription error: {e}"),
                    });
                }
            }

            let remaining = worker_in_flight.fetch_sub(1, Ordering::SeqCst) - 1;
            if stop_after {
                break;
            }
            if remaining == 0
                && !worker_speaking.load(Ordering::SeqCst)
                && !worker_stopping.load(Ordering::SeqCst)
            {
                worker_emitter.emit(&VoiceEvent::Listening);
            }
        }
    });

    // 7. Set up cpal default input device, dispatching on its reported sample format.
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or("No default microphone found")?;
    let config = device.default_input_config()?;

    let stream = build_input_stream_for_config(&device, config, loop_tx.clone(), emitter.clone())?;
    stream.play()?;

    emitter.emit(&VoiceEvent::Listening);

    // When `--notify` is active (non-JSON), show the single startup "Ready — speak
    // now" notification with a Cancel action button. This replaces the previous
    // separate "Loading model…" notification, so only ONE notification appears at
    // startup. `notify-send --action` blocks until the user clicks Cancel or dismisses
    // it, so run it on its own thread; clicking Cancel triggers the same graceful-stop
    // path as SIGINT/SIGTERM (releases the mic and discards any in-progress utterance).
    if opts.notify && !opts.json {
        let _ready_notify = thread::spawn(move || {
            send_ready_notification_with_cancel(
                Arc::clone(&stop_requested),
                Arc::clone(&loop_tx_slot),
            );
        });
    }

    // 7. Non-blocking VAD loop.
    let mut detector = earshot::Detector::default();
    let mut segmenter = VadSegmenter::new();
    let mut flush_on_stop = false;

    while let Ok(msg) = loop_rx.recv() {
        match msg {
            LoopMsg::Audio(chunk) => {
                if is_stopping.load(Ordering::SeqCst) {
                    break;
                }
                let actions =
                    segmenter.push_samples(&chunk, |frame| detector.predict_f32(frame) > 0.5);
                is_speaking.store(segmenter.is_speaking(), Ordering::SeqCst);

                for action in actions {
                    match action {
                        VadAction::SpeechStarted => {
                            emitter.emit(&VoiceEvent::Speaking);
                        }
                        VadAction::SpeechCancelled => {
                            if in_flight.load(Ordering::SeqCst) == 0 && !segmenter.is_speaking() {
                                emitter.emit(&VoiceEvent::Listening);
                            }
                        }
                        VadAction::Utterance(samples) => {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            match utterance_tx.try_send(samples) {
                                Ok(()) => {
                                    emitter.emit(&VoiceEvent::Transcribing);
                                }
                                Err(mpsc::TrySendError::Full(_)) => {
                                    let remaining = in_flight.fetch_sub(1, Ordering::SeqCst) - 1;
                                    emitter.emit(&VoiceEvent::Error {
                                        message: "Transcription queue full; dropping utterance."
                                            .into(),
                                    });
                                    if remaining == 0 && !segmenter.is_speaking() {
                                        emitter.emit(&VoiceEvent::Listening);
                                    }
                                }
                                Err(mpsc::TrySendError::Disconnected(_)) => {
                                    in_flight.fetch_sub(1, Ordering::SeqCst);
                                }
                            }
                        }
                    }
                }
            }
            LoopMsg::Stop { flush } => {
                flush_on_stop = flush;
                break;
            }
        }
    }

    // 8. Release the microphone immediately before finishing any final transcription.
    is_stopping.store(true, Ordering::SeqCst);
    is_speaking.store(false, Ordering::SeqCst);
    drop(stream);
    drop(loop_rx);

    if flush_on_stop && let Some(final_samples) = segmenter.flush() {
        in_flight.fetch_add(1, Ordering::SeqCst);
        if utterance_tx.try_send(final_samples).is_ok() {
            emitter.emit(&VoiceEvent::Transcribing);
        } else {
            in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    drop(utterance_tx);
    let _ = worker.join();

    // A failed `--inject` is fatal: surface it so `main()` emits the Error +
    // Stopped events and exits non-zero (previously the error was printed to
    // stderr and the process still exited 0).
    if let Some(err) = emitter.inject_error.lock().ok().and_then(|mut g| g.take()) {
        return Err(err.into());
    }

    // If cancelled by an external signal (SIGINT/SIGTERM), send the "Cancelled"
    // notification from the main thread. The signal handler thread may already
    // have been killed by the time we reach here, so doing it here guarantees
    // the D-Bus round-trip completes before the process exits.
    if cancelled_by_signal.load(Ordering::SeqCst) && opts.notify {
        send_notification("Archon Voice", "Cancelled", false);
    }

    emitter.emit(&VoiceEvent::Stopped);

    Ok(())
}

/// Normalizes a configured host string by trimming whitespace and stripping
/// optional IPv6 brackets (e.g. `"[::1]"` -> `"::1"`).
fn normalize_host(host: &str) -> &str {
    let trimmed = host.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
}

/// Formats `host` and `port` for display, bracketing raw IPv6 literals.
fn format_host_port(host: &str, port: u16) -> String {
    let host = normalize_host(host);
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Resolves the Archon IPC endpoint. Defaults to loopback `127.0.0.1:47810`;
/// override with `ARCHON_IPC_HOST` / `ARCHON_IPC_PORT`. Must match the
/// host/port Archon was started with (`ipc.host` / `ipc.port` in config).
fn archon_endpoint() -> (String, u16) {
    let host = std::env::var("ARCHON_IPC_HOST")
        .ok()
        .map(|s| normalize_host(&s).to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port = std::env::var("ARCHON_IPC_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(47810);
    (host, port)
}

/// Quick TCP connect probe to verify an Archon IPC listener is reachable.
///
/// Used as a pre-flight check before starting the expensive
/// model-load → mic-capture → transcription pipeline so that a missing
/// Archon instance fails immediately instead of after several seconds of
/// inference work.
fn check_archon_reachable(host: &str, port: u16) -> Result<(), String> {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
    let display_addr = format_host_port(host, port);

    let addrs: Vec<std::net::SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Failed to resolve Archon IPC address '{display_addr}': {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "No socket addresses resolved for Archon IPC endpoint '{display_addr}'."
        ));
    }

    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, PROBE_TIMEOUT) {
            Ok(_) => return Ok(()),
            Err(e) => last_err = Some(e),
        }
    }
    let err_detail = last_err.map_or_else(|| "unreachable".to_string(), |e| e.to_string());
    Err(format!(
        "No running Archon instance found at '{display_addr}' ({err_detail}).\n\
         Start Archon with `--listen` (or set `ipc.enabled = true`) first."
    ))
}

/// Connects to a running Archon instance's IPC listener and injects `text`.
///
/// Returns the server's status reply (e.g. `"ok"`) on success, or an error
/// message if no instance is reachable.
fn send_to_archon(text: &str, submit: bool) -> Result<String, String> {
    let (host, port) = archon_endpoint();
    send_to_archon_at(text, submit, &host, port)
}

/// [`send_to_archon`] against an explicit endpoint. Split out so tests can
/// target a reserved ephemeral port without touching `ARCHON_IPC_*`.
fn send_to_archon_at(text: &str, submit: bool, host: &str, port: u16) -> Result<String, String> {
    use std::io::Read as _;
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    const IO_TIMEOUT: Duration = Duration::from_secs(5);
    const MAX_REPLY_BYTES: u64 = 1024;

    let display_addr = format_host_port(host, port);

    let addrs: Vec<std::net::SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Failed to resolve Archon IPC address '{display_addr}': {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "No socket addresses resolved for Archon IPC endpoint '{display_addr}'."
        ));
    }

    let mut last_err = None;
    let mut connected = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, IO_TIMEOUT) {
            Ok(s) => {
                connected = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = connected.ok_or_else(|| {
        let err_detail = last_err.map_or_else(|| "unreachable".to_string(), |e| e.to_string());
        format!(
            "No running Archon instance found at '{display_addr}' ({err_detail}).\n\
             Start Archon with `--listen` (or set `ipc.enabled = true`) first."
        )
    })?;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let payload = serde_json::json!({ "text": text, "submit": submit });
    let mut wire = payload.to_string();
    wire.push('\n');
    stream
        .write_all(wire.as_bytes())
        .map_err(|e| format!("Failed to write to Archon: {e}"))?;

    let mut reader = std::io::BufReader::new(stream.take(MAX_REPLY_BYTES));
    let mut reply = String::new();
    let n = reader
        .read_line(&mut reply)
        .map_err(|e| format!("Failed to read reply from Archon at '{display_addr}': {e}"))?;
    if n == 0 {
        return Err(format!(
            "Archon at '{display_addr}' closed the connection without replying."
        ));
    }
    let reply = reply.trim().to_string();

    if reply.starts_with("error:") {
        Err(reply)
    } else {
        Ok(reply)
    }
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let json_hint = raw_args.iter().any(|a| a == "--json");

    let opts = match parse_args(&raw_args) {
        Ok(opts) => opts,
        Err(err) => {
            if json_hint {
                EventEmitter::new(true, false, false, None, false)
                    .emit(&VoiceEvent::Error { message: err });
            } else {
                eprintln!("{err}");
            }
            std::process::exit(2);
        }
    };

    if opts.show_help {
        print!("{USAGE}");
        std::process::exit(0);
    }

    let emitter = EventEmitter::new(
        opts.json,
        opts.inject,
        opts.submit,
        opts.skill.clone(),
        opts.notify,
    );
    if let Err(err) = run(opts, &emitter) {
        emitter.emit(&VoiceEvent::Error {
            message: err.to_string(),
        });
        emitter.emit(&VoiceEvent::Stopped);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parse_defaults() {
        let opts = parse_args(&[]).unwrap();
        assert_eq!(opts.model_dir, default_model_dir());
        assert_eq!(opts.language, "en");
        assert!(!opts.json);
        assert!(!opts.inject);
        assert!(!opts.submit);
        assert!(opts.one_shot);
        assert!(!opts.show_help);
    }

    #[test]
    fn parse_loop_flag_disables_one_shot() {
        let opts = parse_args(&args("--loop")).unwrap();
        assert!(!opts.one_shot);
        // --loop is independent of the other flags.
        let opts = parse_args(&args("--inject --submit --loop")).unwrap();
        assert!(opts.inject);
        assert!(opts.submit);
        assert!(!opts.one_shot);
    }

    #[test]
    fn parse_flags_and_values() {
        let opts = parse_args(&args("--json --model-dir /tmp/moonshine --language fr")).unwrap();
        assert!(opts.json);
        assert_eq!(opts.model_dir, PathBuf::from("/tmp/moonshine"));
        assert_eq!(opts.language, "fr");
    }

    #[test]
    fn parse_engine_defaults_to_moonshine() {
        let opts = parse_args(&[]).unwrap();
        assert_eq!(opts.engine, "moonshine");
        assert!(!opts.use_gpu);
        assert_eq!(opts.whisper_model_path, default_whisper_model_path());
    }

    #[test]
    fn parse_engine_whisper_with_model_and_gpu() {
        let opts = parse_args(&args("--engine whisper --whisper-model /opt/w.bin --gpu")).unwrap();
        assert_eq!(opts.engine, "whisper");
        assert_eq!(opts.whisper_model_path, PathBuf::from("/opt/w.bin"));
        assert!(opts.use_gpu);
    }

    #[test]
    fn parse_engine_equals_syntax() {
        let opts = parse_args(&args("--engine=whisper --whisper-model=/opt/w.bin")).unwrap();
        assert_eq!(opts.engine, "whisper");
        assert_eq!(opts.whisper_model_path, PathBuf::from("/opt/w.bin"));
    }

    #[test]
    fn parse_engine_is_case_insensitive() {
        let opts = parse_args(&args("--engine WHISPER")).unwrap();
        assert_eq!(opts.engine, "whisper");
    }

    #[test]
    fn parse_engine_invalid_rejected() {
        let err = parse_args(&args("--engine parakeet")).unwrap_err();
        assert!(err.contains("moonshine' or 'whisper'"), "got: {err}");
    }

    #[test]
    fn parse_engine_empty_rejected() {
        let err = parse_args(&["--engine".into(), "".into()]).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
        let err = parse_args(&["--engine=".into()]).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
    }

    #[test]
    fn parse_inject_flags() {
        let opts = parse_args(&args("--inject --submit")).unwrap();
        assert!(opts.inject);
        assert!(opts.submit);
        assert!(!opts.json);
    }

    #[test]
    fn parse_notify_flag() {
        let opts = parse_args(&args("--notify")).unwrap();
        assert!(opts.notify);
        // --notify is independent of --inject.
        let opts = parse_args(&args("--notify --inject --submit")).unwrap();
        assert!(opts.notify);
        assert!(opts.inject);
        assert!(opts.submit);
    }

    #[test]
    fn cancel_action_selected_parses_notify_send_stdout() {
        // notify-send prints the clicked action id to stdout; anything else
        // (empty, whitespace, a different action) means "not cancelled".
        assert!(cancel_action_selected("cancel"));
        assert!(cancel_action_selected("  cancel\n"));
        assert!(!cancel_action_selected(""));
        assert!(!cancel_action_selected("   "));
        assert!(!cancel_action_selected("dismiss"));
    }

    #[test]
    fn parse_submit_without_inject_errors() {
        let err = parse_args(&args("--submit")).unwrap_err();
        assert!(err.contains("--inject"), "got: {err}");
    }

    #[test]
    fn parse_skill_flag() {
        let opts = parse_args(&args("--inject --skill feature")).unwrap();
        assert!(opts.inject);
        assert_eq!(opts.skill.as_deref(), Some("feature"));
        assert!(!opts.submit);
    }

    #[test]
    fn parse_skill_requires_inject() {
        let err = parse_args(&args("--skill feature")).unwrap_err();
        assert!(err.contains("--inject"), "got: {err}");
    }

    #[test]
    fn parse_skill_equals_syntax() {
        let opts = parse_args(&args("--inject --skill=refactor")).unwrap();
        assert!(opts.inject);
        assert_eq!(opts.skill.as_deref(), Some("refactor"));
    }

    #[test]
    fn parse_skill_empty_errors() {
        let err = parse_args(&["--inject".into(), "--skill".into(), "".into()]).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
        let err = parse_args(&["--inject".into(), "--skill=".into()]).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
    }

    #[test]
    fn parse_equals_syntax() {
        let opts = parse_args(&args("--model-dir=/opt/model --language=es")).unwrap();
        assert_eq!(opts.model_dir, PathBuf::from("/opt/model"));
        assert_eq!(opts.language, "es");
    }

    #[test]
    fn parse_help_flag() {
        let opts = parse_args(&args("--help")).unwrap();
        assert!(opts.show_help);
    }

    #[test]
    fn unknown_argument_errors() {
        assert!(parse_args(&args("parakeet")).is_err());
        assert!(parse_args(&args("--backend moonshine")).is_err());
        assert!(parse_args(&args("--model-dir")).is_err());
        assert!(parse_args(&["--model-dir".into(), "".into()]).is_err());
        assert!(parse_args(&["--model-dir=".into()]).is_err());
    }

    #[test]
    fn parse_stop_commands() {
        assert!(parse_stop_command("stop\n"));
        assert!(parse_stop_command("  STOP  "));
        assert!(parse_stop_command("quit"));
        assert!(parse_stop_command(r#"{"cmd":"stop"}"#));
        assert!(parse_stop_command(r#"{"cmd":"QUIT"}"#));
        assert!(!parse_stop_command("hello"));
        assert!(!parse_stop_command(r#"{"cmd":"pause"}"#));
    }

    #[test]
    fn event_json_format_matches_protocol() {
        let s = serde_json::to_string(&VoiceEvent::Transcript {
            text: "hello archon".into(),
        })
        .unwrap();
        assert_eq!(s, r#"{"event":"transcript","text":"hello archon"}"#);

        let l = serde_json::to_string(&VoiceEvent::Listening).unwrap();
        assert_eq!(l, r#"{"event":"listening"}"#);
    }

    #[test]
    fn resampler_handles_stereo_downmix_and_rate_conversion() {
        // 48 kHz stereo -> 16 kHz mono (3:1 downsampling)
        let mut stereo = Vec::new();
        for _ in 0..30 {
            stereo.push(0.25);
            stereo.push(0.75);
        }
        let out = to_16k_mono(&stereo, 2, 48_000);
        assert_eq!(out.len(), 10);
        for sample in out {
            assert!((sample - 0.5).abs() < 1e-5, "got {sample}");
        }
    }

    #[test]
    fn resampler_handles_zero_channels_or_rate() {
        assert!(to_16k_mono(&[1.0f32, 2.0], 0, 16_000).is_empty());
        assert!(to_16k_mono(&[1.0f32, 2.0], 1, 0).is_empty());
    }

    #[test]
    fn resampler_converts_i16_and_u16_samples() {
        let i16_in = [i16::MAX / 2, i16::MAX / 2];
        let out_i16 = to_16k_mono(&i16_in, 1, 16_000);
        assert_eq!(out_i16.len(), 2);
        assert!((out_i16[0] - 0.5).abs() < 1e-3, "got {}", out_i16[0]);

        let u16_in = [u16::MAX / 2 + 1, u16::MAX / 2 + 1];
        let out_u16 = to_16k_mono(&u16_in, 1, 16_000);
        assert_eq!(out_u16.len(), 2);
        assert!(out_u16[0].abs() < 1e-3, "got {}", out_u16[0]);
    }

    #[test]
    fn vad_segmenter_emits_speech_started_and_utterance_with_preroll() {
        let mut seg = VadSegmenter::new();

        // Feed 2 silent frames into pre-roll.
        let silent = vec![0.0f32; VAD_FRAME_SAMPLES * 2];
        assert!(seg.push_samples(&silent, |_| false).is_empty());

        // Feed enough voice frames to exceed MIN_UTTERANCE_SAMPLES (4800 / 256 = 19 frames).
        let voiced = vec![0.5f32; VAD_FRAME_SAMPLES * 20];
        let actions = seg.push_samples(&voiced, |_| true);
        assert_eq!(actions, vec![VadAction::SpeechStarted]);
        assert!(seg.is_speaking());

        // Feed silence hangover frames to complete utterance.
        let hangover = vec![0.0f32; VAD_FRAME_SAMPLES * SILENCE_HANGOVER_FRAMES];
        let actions = seg.push_samples(&hangover, |_| false);
        assert_eq!(actions.len(), 1);
        match &actions[0] {
            VadAction::Utterance(samples) => {
                // 2 pre-roll + 20 voiced + 32 hangover = 54 frames
                assert_eq!(
                    samples.len(),
                    VAD_FRAME_SAMPLES * (2 + 20 + SILENCE_HANGOVER_FRAMES)
                );
            }
            other => panic!("expected utterance, got {other:?}"),
        }
        assert!(!seg.is_speaking());
    }

    #[test]
    fn vad_segmenter_ignores_short_bursts() {
        let mut seg = VadSegmenter::new();
        let short_burst = vec![0.5f32; VAD_FRAME_SAMPLES * 3];
        let actions = seg.push_samples(&short_burst, |_| true);
        assert_eq!(actions, vec![VadAction::SpeechStarted]);

        let hangover = vec![0.0f32; VAD_FRAME_SAMPLES * SILENCE_HANGOVER_FRAMES];
        let actions = seg.push_samples(&hangover, |_| false);
        assert_eq!(actions, vec![VadAction::SpeechCancelled]);
        assert!(!seg.is_speaking());
    }

    #[test]
    fn vad_segmenter_flush_returns_active_utterance_on_stop() {
        let mut seg = VadSegmenter::new();
        let voiced = vec![0.5f32; VAD_FRAME_SAMPLES * 20];
        let _ = seg.push_samples(&voiced, |_| true);
        assert!(seg.is_speaking());

        let flushed = seg.flush().expect("expected flushed utterance");
        assert_eq!(flushed.len(), VAD_FRAME_SAMPLES * 20);
        assert!(!seg.is_speaking());
    }

    #[test]
    fn validate_model_dir_rejects_missing_and_empty() {
        let missing = PathBuf::from("/nonexistent/archon-voice-model-dir-test");
        let err = validate_model_dir(&missing).unwrap_err();
        assert!(err.contains("archon voice download"), "got: {err}");

        let tmp =
            std::env::temp_dir().join(format!("archon-voice-empty-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let err = validate_model_dir(&tmp).unwrap_err();
        assert!(err.contains("empty"), "got: {err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn format_host_port_handles_ipv4_ipv6_and_whitespace() {
        assert_eq!(format_host_port(" 127.0.0.1 ", 47810), "127.0.0.1:47810");
        assert_eq!(format_host_port("::1", 47810), "[::1]:47810");
        assert_eq!(format_host_port(" [::1] ", 47810), "[::1]:47810");
    }

    #[test]
    fn send_to_archon_fails_with_hint_when_nothing_is_listening() {
        // Reserve an ephemeral port, then release it so nothing is listening.
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let err = send_to_archon_at("hello", false, "127.0.0.1", port).unwrap_err();
        assert!(err.contains("No running Archon instance"), "got: {err}");
        assert!(err.contains("--listen"), "got: {err}");
    }

    #[test]
    fn check_archon_reachable_fails_when_nothing_is_listening() {
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let err = check_archon_reachable("127.0.0.1", port).unwrap_err();
        assert!(err.contains("No running Archon instance"), "got: {err}");
        assert!(err.contains("--listen"), "got: {err}");
    }

    #[test]
    fn check_archon_reachable_succeeds_when_listener_is_up() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // Accept in a background thread so the probe's connect succeeds.
        let server = std::thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            drop(sock);
        });
        assert!(check_archon_reachable("127.0.0.1", port).is_ok());
        server.join().unwrap();
    }

    #[test]
    fn send_to_archon_round_trips_ok_reply() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            use std::io::{BufRead as _, Write as _};
            let (sock, _) = listener.accept().unwrap();
            let mut io = std::io::BufReader::new(sock);
            let mut line = String::new();
            assert!(io.read_line(&mut line).unwrap() > 0);
            assert!(line.contains(r#""text":"hello""#), "got: {line}");
            assert!(line.contains(r#""submit":true"#), "got: {line}");
            let mut sock = io.into_inner();
            let _ = sock.write_all(b"ok\n");
        });
        let reply = send_to_archon_at("hello", true, "127.0.0.1", port).unwrap();
        assert_eq!(reply, "ok");
        server.join().unwrap();
    }

    #[test]
    fn send_to_archon_surfaces_error_reply() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            use std::io::{BufRead as _, Write as _};
            let (sock, _) = listener.accept().unwrap();
            let mut io = std::io::BufReader::new(sock);
            let mut line = String::new();
            let _ = io.read_line(&mut line);
            let mut sock = io.into_inner();
            let _ = sock.write_all(b"error: prompt box busy\n");
        });
        let err = send_to_archon_at("hello", false, "127.0.0.1", port).unwrap_err();
        assert!(err.contains("prompt box busy"), "got: {err}");
        server.join().unwrap();
    }

    #[test]
    fn failed_inject_is_recorded_for_fatal_exit() {
        let emitter = EventEmitter::new(true, true, false, None, false);
        assert!(emitter.inject_error.lock().unwrap().is_none());
        emitter.record_inject_error("No running Archon instance found".into());
        let fatal = emitter.inject_error.lock().unwrap().clone();
        assert_eq!(fatal.as_deref(), Some("No running Archon instance found"));
    }
}
