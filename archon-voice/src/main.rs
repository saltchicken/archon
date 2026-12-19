mod config;
mod input;
mod output;
mod pipeline;
mod server;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::mpsc;

#[derive(Debug, Parser)]
#[command(
    name = "archon-voice",
    version,
    about = "Standalone voice-to-text server for Archon (Whisper STT + Earshot VAD)"
)]
struct Cli {
    /// Port to listen on in server mode (WebSocket + HTTP)
    #[arg(short, long, global = true, default_value_t = 8765)]
    port: u16,

    /// Bind address in server mode
    #[arg(long, global = true, default_value = "127.0.0.1")]
    host: String,

    /// Path to Whisper GGML model file (.bin)
    #[arg(short, long, global = true)]
    model: Option<PathBuf>,

    /// Target language (BCP-47, e.g. "en", "de", or "auto")
    #[arg(short, long, global = true, default_value = "en")]
    language: String,

    /// Archon IPC host for text injection
    #[arg(
        long,
        global = true,
        env = "ARCHON_IPC_HOST",
        default_value = "127.0.0.1"
    )]
    archon_host: String,

    /// Archon IPC port for text injection
    #[arg(long, global = true, env = "ARCHON_IPC_PORT", default_value_t = 47810)]
    archon_port: u16,

    /// Forward transcribed utterances to a running Archon instance via IPC
    #[arg(long, global = true)]
    inject: bool,

    /// Auto-submit injected text in Archon instead of staging in the prompt box (requires --inject)
    #[arg(long, global = true)]
    submit: bool,

    /// Prepend `@<NAME>` to injected transcripts so Archon activates that skill (requires --inject)
    #[arg(long, global = true)]
    skill: Option<String>,

    /// In mic mode, keep listening after each utterance instead of stopping after the first transcript
    #[arg(name = "loop", long = "loop", global = true)]
    keep_listening: bool,

    /// Log filter level (e.g. "info", "debug", "warn")
    #[arg(long, global = true, default_value = "info")]
    log: String,

    /// Mode of operation (defaults to `server`)
    #[command(subcommand)]
    mode: Option<Mode>,
}

#[derive(Debug, Clone, Subcommand)]
enum Mode {
    /// Run as WebSocket + HTTP server (default)
    Server,
    /// Capture from local microphone (one-shot by default; pass --loop for continuous)
    Mic,
    /// Transcribe a WAV audio file and print (or inject) the transcript
    File {
        /// Path to WAV audio file
        path: PathBuf,
    },
}

impl Cli {
    fn validate(&self) -> Result<()> {
        if let Some(ref skill) = self.skill
            && skill.trim().is_empty()
        {
            bail!("--skill cannot be empty");
        }
        if self.submit && !self.inject {
            bail!("--submit requires --inject");
        }
        if self.skill.is_some() && !self.inject {
            bail!("--skill requires --inject");
        }
        Ok(())
    }

    fn into_config(self) -> (config::ServerConfig, Mode) {
        let mode = self.mode.unwrap_or(Mode::Server);
        let cfg = config::ServerConfig {
            host: self.host,
            port: self.port,
            model_path: self.model,
            language: self.language,
            // GPU is mandatory: archon-voice only runs on a GPU backend. A CPU-only
            // build refuses to start (see `stt::ensure_gpu_backend_available`).
            gpu: true,
            archon_host: self.archon_host,
            archon_port: self.archon_port,
            inject: self.inject,
            submit: self.submit,
            skill: self.skill.map(|s| s.trim().to_string()),
            one_shot: !self.keep_listening,
        };
        (cfg, mode)
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    cli.validate()?;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| cli.log.clone().into()),
        )
        .init();

    let (cfg, mode) = cli.into_config();

    match mode {
        Mode::Server => run_server(cfg).await,
        Mode::Mic => run_mic_mode(cfg).await,
        Mode::File { path } => run_file_mode(cfg, path).await,
    }
}

/// Waits for either SIGINT (Ctrl+C) or SIGTERM (on Unix).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

async fn run_server(cfg: config::ServerConfig) -> Result<()> {
    let addr = output::archon_ipc::format_host_port(&cfg.host, cfg.port);
    tracing::info!("Starting archon-voice on {addr}");

    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;
    tracing::info!("Whisper engine ready");

    let state = server::AppState {
        stt,
        config: cfg.clone(),
    };
    let app = server::build_app(state);

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("Failed to bind {addr}"))?;

    tracing::info!("Web UI:    http://{addr}/");
    tracing::info!("HTTP API:  POST http://{addr}/transcribe  |  GET http://{addr}/health");
    tracing::info!("WebSocket: ws://{addr}/ws");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server failed")?;

    tracing::info!("archon-voice stopped cleanly");
    Ok(())
}

async fn run_mic_mode(cfg: config::ServerConfig) -> Result<()> {
    // Pre-flight check before paying for model load + recording.
    if cfg.inject {
        output::archon_ipc::check_archon_reachable(&cfg.archon_host, cfg.archon_port).await?;
    }

    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;
    let mut mic = input::mic::MicCapture::start()?;
    let mut vad = pipeline::vad::VadSegmenter::new();

    if cfg.one_shot {
        tracing::info!("Listening (one-shot)... Speak now (Ctrl+C / SIGTERM to cancel).");
    } else {
        tracing::info!("Listening (loop mode)... Speak now (Ctrl+C / SIGTERM to stop).");
    }

    // Offload Whisper inference + IPC to a worker task so the mic capture loop
    // stays non-blocking and releases the microphone immediately on one-shot or cancel.
    let (utterance_tx, mut utterance_rx) = mpsc::channel::<Vec<f32>>(4);
    let (stop_tx, mut stop_rx) = mpsc::channel::<()>(1);
    let fatal_err = Arc::new(tokio::sync::Mutex::new(None::<String>));
    let cancelled = Arc::new(AtomicBool::new(false));

    let worker_cfg = cfg.clone();
    let worker_stt = stt.clone();
    let worker_fatal = Arc::clone(&fatal_err);
    let worker_cancelled = Arc::clone(&cancelled);

    let worker = tokio::spawn(async move {
        while let Some(samples) = utterance_rx.recv().await {
            if worker_cancelled.load(Ordering::SeqCst) {
                break;
            }
            tracing::info!("Transcribing {} samples...", samples.len());
            match worker_stt.transcribe(samples, None).await {
                Ok(raw) => {
                    let text = raw.trim();
                    if text.is_empty() {
                        continue;
                    }
                    println!(">> {text}");

                    if worker_cfg.one_shot {
                        // Signal the mic loop to drop the stream immediately before IPC I/O.
                        let _ = stop_tx.try_send(());
                    }

                    if worker_cfg.inject {
                        let payload = worker_cfg.format_for_archon(text);
                        match output::archon_ipc::send_to_archon(
                            &worker_cfg.archon_host,
                            worker_cfg.archon_port,
                            &payload,
                            worker_cfg.submit,
                        )
                        .await
                        {
                            Ok(reply) => {
                                tracing::info!("Injected into Archon ({reply})");
                            }
                            Err(e) => {
                                tracing::error!("Archon IPC injection failed: {e}");
                                *worker_fatal.lock().await = Some(e.to_string());
                                let _ = stop_tx.try_send(());
                                break;
                            }
                        }
                    }

                    if worker_cfg.one_shot {
                        break;
                    }
                }
                Err(e) => {
                    tracing::error!("Transcription error: {e}");
                }
            }
        }
    });

    let sig = shutdown_signal();
    tokio::pin!(sig);

    loop {
        tokio::select! {
            _ = &mut sig => {
                tracing::info!("Cancel signal received — releasing microphone.");
                cancelled.store(true, Ordering::SeqCst);
                break;
            }
            _ = stop_rx.recv() => {
                break;
            }
            maybe_chunk = mic.recv() => {
                let Some(chunk) = maybe_chunk else {
                    break;
                };
                for action in vad.push_samples(&chunk) {
                    match action {
                        pipeline::vad::VadAction::SpeechStarted => {
                            tracing::debug!("Speech started");
                        }
                        pipeline::vad::VadAction::SpeechCancelled => {
                            tracing::debug!("Short burst cancelled");
                        }
                        pipeline::vad::VadAction::Utterance(samples) => {
                            if utterance_tx.try_send(samples).is_err() {
                                tracing::warn!("Transcription queue full; dropping utterance.");
                            }
                        }
                    }
                }
            }
        }
    }

    // Release the microphone hardware immediately before waiting on the worker.
    drop(mic);
    drop(utterance_tx);
    let _ = worker.await;

    if let Some(err) = fatal_err.lock().await.take() {
        bail!("{err}");
    }

    Ok(())
}

async fn run_file_mode(cfg: config::ServerConfig, path: PathBuf) -> Result<()> {
    if cfg.inject {
        output::archon_ipc::check_archon_reachable(&cfg.archon_host, cfg.archon_port).await?;
    }

    tracing::info!("Transcribing WAV file: {}", path.display());
    let stt = pipeline::stt::WhisperStt::load(&cfg).await?;
    let text = stt.transcribe_file(&path, None).await?;
    let trimmed = text.trim();
    println!("{trimmed}");

    if cfg.inject && !trimmed.is_empty() {
        let payload = cfg.format_for_archon(trimmed);
        let reply = output::archon_ipc::send_to_archon(
            &cfg.archon_host,
            cfg.archon_port,
            &payload,
            cfg.submit,
        )
        .await?;
        tracing::info!("Injected into Archon ({reply})");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_definition_has_no_flag_collisions() {
        // Catches short-flag collisions (e.g. `-h` vs `--help`, `-l` vs `-l`).
        Cli::command().debug_assert();
    }

    #[test]
    fn cli_parses_one_shot_default_and_loop_override() {
        let one_shot = Cli::try_parse_from(["archon-voice", "mic"]).unwrap();
        one_shot.validate().unwrap();
        let (cfg, mode) = one_shot.into_config();
        assert!(matches!(mode, Mode::Mic));
        assert!(cfg.one_shot);

        let looping = Cli::try_parse_from(["archon-voice", "mic", "--loop"]).unwrap();
        looping.validate().unwrap();
        let (cfg, _) = looping.into_config();
        assert!(!cfg.one_shot);
    }

    #[test]
    fn cli_validates_inject_submit_and_skill() {
        let bad_submit = Cli::try_parse_from(["archon-voice", "mic", "--submit"]).unwrap();
        assert!(bad_submit.validate().is_err());

        let bad_skill = Cli::try_parse_from(["archon-voice", "mic", "--skill", "feature"]).unwrap();
        assert!(bad_skill.validate().is_err());

        let empty_skill =
            Cli::try_parse_from(["archon-voice", "mic", "--inject", "--skill", "   "]).unwrap();
        assert!(empty_skill.validate().is_err());

        let valid = Cli::try_parse_from([
            "archon-voice",
            "mic",
            "--inject",
            "--submit",
            "--skill",
            "feature",
        ])
        .unwrap();
        valid.validate().unwrap();
        let (cfg, _) = valid.into_config();
        assert!(cfg.inject);
        assert!(cfg.submit);
        // GPU is mandatory and no longer a CLI flag.
        assert!(cfg.gpu);
        assert_eq!(cfg.skill.as_deref(), Some("feature"));
        assert_eq!(cfg.format_for_archon("run tests"), "@feature run tests");
    }
}
