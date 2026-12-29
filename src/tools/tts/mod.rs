//! `tts` — streaming text-to-speech playback via a local or remote ZONOS3 server.
//!
//! Connects to the ZONOS3 native `/v2/generate` streaming API, feeds progressive
//! float32 PCM chunks to a dedicated `rodio` playback thread, supports the full
//! Voice Design steering-bundle parameter set, and supports session-cached voice
//! cloning via `POST /v2/speakers`.

mod client;
mod controls;
mod playback;

pub(crate) use playback::is_playback_active;

use self::{
    client::{ZonosClient, format_speaker_list},
    controls::{
        GenerateParams, SpeakerMode, SpeakerSource, StreamDecode, build_generate_payload,
        ensure_finite, format_presets,
    },
    playback::{PlaybackSession, PlaybackStats, stop_active_playback, stream_to_playback},
};
use crate::config::expand_tilde;
use crate::engine::{BackgroundTaskSpec, cancel_hook};
use crate::tools::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::resolve_input_audio_local,
    executor::utils::path::{ensure_within_root, resolve_existing_under},
};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
    time::Instant,
};

/// Upper bound on reference voice clip / speaker embedding files read into base64.
const MAX_SPEAKER_FILE_BYTES: u64 = 50 * 1024 * 1024;
const TTS_BG_EXTERNAL_KEY: &str = "tts:active";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TtsAction {
    /// Synthesize text and stream audio playback to the local output device.
    #[default]
    Speak,
    /// Upload a reference audio clip to `POST /v2/speakers` and cache it as a
    /// reusable session-scoped speaker ID.
    Clone,
    /// List available default and session-cached voices via `GET /v2/speakers`.
    ListSpeakers,
    /// Print built-in Voice Design presets and their steering control values.
    ListPresets,
    /// Immediately stop any currently playing TTS audio.
    Stop,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TtsArgs {
    /// Action to perform (`speak` [default], `clone`, `list_speakers`,
    /// `list_presets`, or `stop`).
    #[serde(default)]
    action: TtsAction,
    /// Text to synthesize (`speak`).
    #[serde(default)]
    text: String,
    /// Optional ZONOS3 server URL override (bare `host:port` defaults to `http://`).
    /// Falls back to `[tts].server_url` in config.
    #[serde(default)]
    server_url: String,
    /// Voice / speaker ID or label from `list_speakers` (`speaker_embedding_id`).
    /// Omit to use `[tts].default_voice`; pass `""` to omit speaker conditioning.
    /// Mutually exclusive with `voice_clip` and `voice_embedding`.
    #[serde(default)]
    voice: Option<String>,
    /// Reference audio clip for zero-shot voice cloning (`speak` ->
    /// `speaker_audio_base64`, or `clone` -> `POST /v2/speakers`). Accepts a
    /// local audio path or session handle (`a#1`, `last_audio`, `last_attached_audio`).
    /// Mutually exclusive with `voice` and `voice_embedding` for `speak`.
    #[serde(default)]
    voice_clip: Option<String>,
    /// Saved `.npy` / `.npz` speaker embedding file (`speaker_embedding_base64`).
    /// Mutually exclusive with `voice` and `voice_clip`.
    #[serde(default)]
    voice_embedding: Option<String>,
    /// Optional `X-TTS-Session-ID` header value for session-cached voices.
    /// Defaults to `[tts].session_id` or the active Archon session ID.
    #[serde(default)]
    session_id: Option<String>,
    /// Speaker conditioning path (`"embedding"` or `"reference"`). Automatically
    /// set to `"embedding"` when any embedding-space (`raw`) Voice Design control
    /// is active.
    #[serde(default)]
    speaker_mode: Option<SpeakerMode>,
    /// Seconds of audio to buffer before starting playback (`>= 0.0`). Falls back
    /// to `[tts].prebuffer_secs`.
    #[serde(default)]
    prebuffer: Option<f64>,

    // --- Voice Design: preset & accent ---
    /// Built-in Voice Design preset name (e.g. `"Young Australian"`,
    /// `"BBC newsreader"`, `"Late-night radio"`, or `"none"`). Explicit sliders
    /// and `controls` override preset values.
    #[serde(default)]
    preset: Option<String>,
    /// Steering-bundle accent by label or id (e.g. `Australia`/`australian`,
    /// `England`/`british`, `Scotland`/`scottish`, `Ireland`/`irish`,
    /// `Wales`/`welsh`, `"North America"`/`american`, `India`/`indian`,
    /// `Hindi`/`hin`, `Spanish`/`spa`, `French`/`fra`, `Portuguese`/`por`,
    /// `German`/`deu`, `Vietnamese`/`vie`, `Polish`/`pol`, `Mandarin`/`cmn`,
    /// or `"none"`).
    #[serde(default)]
    accent: Option<String>,
    /// Strength for `accent` and `accent_adapter` (default `1.0`; typical safe
    /// range `0.0..=1.5`).
    #[serde(default)]
    accent_strength: Option<f64>,
    /// Server LoRA accent adapter name (from `GET /v2/capabilities` `accents`).
    #[serde(default)]
    accent_adapter: Option<String>,

    // --- Voice Design: Who / Pitch (raw embedding space) ---
    /// Gender steering: negative = masculine, positive = feminine (`-3..3`, safe `-2..2`).
    #[serde(default)]
    gender: Option<f64>,
    /// Age steering: negative = younger, positive = older (`-3..3`, safe `-2..2`).
    #[serde(default)]
    age: Option<f64>,
    /// Pitch steering: negative = lower, positive = higher (`-3..3`, safe `-2..2`).
    #[serde(default)]
    pitch: Option<f64>,
    /// Intonation range: negative = monotone, positive = varied (`-3..3`, safe `-2..2`).
    #[serde(default)]
    range: Option<f64>,

    // --- Voice Design: Texture & Room (raw embedding space) ---
    /// Deep voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    deep: Option<f64>,
    /// Bright / shrill voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    bright: Option<f64>,
    /// Husky voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    husky: Option<f64>,
    /// Raspy voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    raspy: Option<f64>,
    /// Soft voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    soft: Option<f64>,
    /// Authoritative voice quality (`0..6`, safe `0..4`).
    #[serde(default)]
    authority: Option<f64>,
    /// Room / channel: negative = phone, positive = studio (`-4..6`, safe `-2..4`).
    #[serde(default)]
    room: Option<f64>,

    // --- Voice Design: Delivery (hidden space) ---
    /// Projection: negative = whisper, positive = loud (`-3..4`, safe `-1.5..2`).
    #[serde(default)]
    projection: Option<f64>,
    /// Pace: negative = slower, positive = faster (`-3..3`, safe `-2..2`).
    #[serde(default)]
    pace: Option<f64>,
    /// Read vs chatty: negative = careful reading, positive = spontaneous (`-5..5`, safe `-4..4`).
    #[serde(default)]
    chatty: Option<f64>,
    /// Hesitation: negative = fluent, positive = hesitant (`-8..20`, safe `-8..8`).
    #[serde(default)]
    hesitant: Option<f64>,
    /// Liveliness: negative = flat, positive = lively (`-16..16`, safe `-8..8`).
    #[serde(default)]
    lively: Option<f64>,
    /// Emphasis dose (`0..6`); expands to `emphasis_nv_nodur.emphasis` (4x) +
    /// `mood.arousal` (1x).
    #[serde(default)]
    emphasis: Option<f64>,

    // --- Voice Design: Mood (hidden space) ---
    /// Valence: negative = negative emotion, positive = positive (`-6..6`, safe `-4..4`).
    #[serde(default)]
    valence: Option<f64>,
    /// Arousal: negative = calm, positive = excited (`-6..6`, safe `-4..4`).
    #[serde(default)]
    arousal: Option<f64>,
    /// Angry emotion (`0..6`, safe `0..4`).
    #[serde(default)]
    angry: Option<f64>,
    /// Happy emotion (`0..6`, safe `0..4`).
    #[serde(default)]
    happy: Option<f64>,
    /// Sad emotion (`0..8`, safe `0..6`).
    #[serde(default)]
    sad: Option<f64>,
    /// Calm / serene emotion (`0..8`, safe `0..6`).
    #[serde(default)]
    calm: Option<f64>,
    /// Scared emotion (`0..14`, safe `0..12`).
    #[serde(default)]
    scared: Option<f64>,
    /// Confused emotion (`0..4`, safe `0..3`).
    #[serde(default)]
    confused: Option<f64>,

    // --- Steering schedule & raw overrides ---
    /// Steer-then-hold fraction in `[0, 1]` (server default `0.35`; `1.0` = constant).
    #[serde(default)]
    steer_hold: Option<f64>,
    /// Seconds at full steering dose before ramping down to `steer_hold` (`0..600`).
    #[serde(default)]
    steer_onset: Option<f64>,
    /// Seconds for linear ramp from full dose to `steer_hold` (`0..600`; `0` = step).
    #[serde(default)]
    steer_ramp: Option<f64>,
    /// Guidance scale on the hidden-space delta (requires `speaker_mode = "embedding"`; `1.0` = off).
    #[serde(default)]
    controls_cfg_scale: Option<f64>,
    /// Raw steering control overrides as `{"<set>.<direction>": dose}`. Dose `0`
    /// removes a control set by a preset or slider.
    #[serde(default)]
    controls: BTreeMap<String, f64>,

    // --- Generation options ---
    /// Text-normalization language code (e.g. `en_us`, `en_gb`, `fr_fr`, `pt_br`, `cmn`).
    #[serde(default)]
    language: Option<String>,
    /// Whether to normalize numbers/dates/currency (default `true`; pass `false` to disable).
    #[serde(default)]
    text_normalization: Option<bool>,
    /// Sampling seed (`0..=4294967295`).
    #[serde(default)]
    seed: Option<u32>,
    /// Sampling temperature (server default `0.75`).
    #[serde(default)]
    temperature: Option<f64>,
    /// Reference speaker CFG scale (`>= 0`; `1.0` = off).
    #[serde(default)]
    speaker_cfg_scale: Option<f64>,
    /// Enable LACI alignment-guarded decoding.
    #[serde(default)]
    laci: bool,
    /// Streaming decode strategy (`"prefix"` or `"whole"`).
    #[serde(default)]
    stream_decode: Option<StreamDecode>,
    /// Audio decoder id (from `GET /v2/capabilities` `decoders`).
    #[serde(default)]
    decoder: Option<String>,

    // --- Execution control ---
    /// Block until audio playback completes (default `false` in interactive TUI,
    /// where streaming plays in the background after the initial HTTP handshake).
    #[serde(default)]
    wait: Option<bool>,
    /// Return the JSON `/v2/generate` request payload without contacting the server.
    #[serde(default)]
    dry_run: bool,
}

impl TtsArgs {
    fn to_generate_params(&self) -> GenerateParams {
        GenerateParams {
            preset: self.preset.clone(),
            accent: self.accent.clone(),
            accent_strength: self.accent_strength,
            accent_adapter: self.accent_adapter.clone(),
            gender: self.gender,
            age: self.age,
            pitch: self.pitch,
            range: self.range,
            deep: self.deep,
            bright: self.bright,
            husky: self.husky,
            raspy: self.raspy,
            soft: self.soft,
            authority: self.authority,
            room: self.room,
            projection: self.projection,
            pace: self.pace,
            chatty: self.chatty,
            hesitant: self.hesitant,
            lively: self.lively,
            emphasis: self.emphasis,
            valence: self.valence,
            arousal: self.arousal,
            angry: self.angry,
            happy: self.happy,
            sad: self.sad,
            calm: self.calm,
            scared: self.scared,
            confused: self.confused,
            controls: self.controls.clone(),
            speaker_mode: self.speaker_mode,
            steer_hold: self.steer_hold,
            steer_onset: self.steer_onset,
            steer_ramp: self.steer_ramp,
            controls_cfg_scale: self.controls_cfg_scale,
            language: self.language.clone(),
            text_normalization: self.text_normalization,
            seed: self.seed,
            temperature: self.temperature,
            speaker_cfg_scale: self.speaker_cfg_scale,
            laci: self.laci,
            stream_decode: self.stream_decode,
            decoder: self.decoder.clone(),
        }
    }
}

fn resolve_session_id<'a>(arg: Option<&'a str>, ctx: &'a ToolContext) -> Option<&'a str> {
    if let Some(s) = arg.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(s);
    }
    let cfg_sid = ctx.config.tts.session_id.trim();
    if !cfg_sid.is_empty() {
        return Some(cfg_sid);
    }
    ctx.session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn resolve_readable_file(raw: &str, ctx: &ToolContext, label: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("`{label}` path must not be empty.");
    }
    let expanded_path = expand_tilde(trimmed);
    if expanded_path.is_absolute() {
        if !expanded_path.exists() {
            bail!("Target {label} file does not exist: '{trimmed}'");
        }
        let canon = dunce::canonicalize(&expanded_path)
            .with_context(|| format!("Failed to resolve {label} path '{trimmed}'"))?;
        if ensure_within_root(&canon, &ctx.root, label).is_ok() {
            return Ok(canon);
        }
        for root in ctx.extra_read_roots() {
            if ensure_within_root(&canon, &root, label).is_ok() {
                return Ok(canon);
            }
        }
        bail!(
            "Security violation: {label} path '{trimmed}' is outside the workspace and configured `app.read_roots`."
        );
    }
    resolve_existing_under(&ctx.root, trimmed, label)
}

async fn read_base64_capped(path: &Path, label: &str) -> Result<String> {
    let meta = tokio::fs::metadata(path)
        .await
        .with_context(|| format!("Failed to inspect {label} file '{}'", path.display()))?;
    if !meta.is_file() {
        bail!("{label} path is not a regular file: '{}'", path.display());
    }
    if meta.len() > MAX_SPEAKER_FILE_BYTES {
        bail!(
            "{label} file '{}' is {} bytes, exceeding the {} MiB limit.",
            path.display(),
            meta.len(),
            MAX_SPEAKER_FILE_BYTES / (1024 * 1024)
        );
    }
    let bytes = tokio::fs::read(path)
        .await
        .with_context(|| format!("Failed to read {label} file '{}'", path.display()))?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&bytes))
}

async fn resolve_speaker_source(
    args: &TtsArgs,
    ctx: &ToolContext,
) -> Result<(SpeakerSource, bool)> {
    let count = [
        args.voice.is_some(),
        args.voice_clip.is_some(),
        args.voice_embedding.is_some(),
    ]
    .into_iter()
    .filter(|&x| x)
    .count();
    if count > 1 {
        bail!("`voice`, `voice_clip`, and `voice_embedding` are mutually exclusive.");
    }

    if let Some(raw_clip) = args.voice_clip.as_deref() {
        if raw_clip.trim().is_empty() {
            return Ok((SpeakerSource::None, false));
        }
        let path = resolve_input_audio_local(raw_clip, ctx)?;
        let b64 = read_base64_capped(&path, "voice_clip").await?;
        return Ok((SpeakerSource::AudioBase64(b64), false));
    }

    if let Some(raw_emb) = args.voice_embedding.as_deref() {
        if raw_emb.trim().is_empty() {
            return Ok((SpeakerSource::None, false));
        }
        let path = resolve_readable_file(raw_emb, ctx, "voice_embedding")?;
        let b64 = read_base64_capped(&path, "voice_embedding").await?;
        return Ok((SpeakerSource::EmbeddingBase64(b64), false));
    }

    match args.voice.as_deref() {
        Some(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                Ok((SpeakerSource::None, false))
            } else {
                Ok((SpeakerSource::VoiceId(trimmed.to_string()), false))
            }
        }
        None => {
            let default_voice = ctx.config.tts.default_voice.trim();
            if default_voice.is_empty() {
                Ok((SpeakerSource::None, true))
            } else {
                Ok((SpeakerSource::VoiceId(default_voice.to_string()), true))
            }
        }
    }
}

fn format_playback_stats(stats: &PlaybackStats) -> String {
    let mut out = String::new();
    let verb = if stats.stopped_early {
        "Stopped TTS playback"
    } else {
        "Played TTS audio"
    };
    let ch_label = match stats.channels {
        1 => "mono".to_string(),
        2 => "stereo".to_string(),
        n => format!("{n}ch"),
    };
    let _ = write!(
        out,
        "{verb}: {:.2} s audio ({} Hz, {ch_label}) in {:.2} s wall time",
        stats.duration_secs, stats.sample_rate, stats.wall_secs
    );
    if let Some(ttfa) = stats.ttfa_ms {
        let _ = write!(out, ", TTFA {ttfa:.0} ms");
    }
    if let Some(seed) = &stats.seed {
        let _ = write!(out, ", seed {seed}");
    }
    if let Some((requested, resolved)) = &stats.resolved_voice {
        let _ = write!(out, "\nResolved voice {requested:?} -> {resolved}");
    }
    if stats.dropped_bytes > 0 {
        let _ = write!(
            out,
            "\nNote: dropped {} trailing byte(s) that did not form a full f32 sample.",
            stats.dropped_bytes
        );
    }
    out
}

fn short_preview(text: &str, max_chars: usize) -> String {
    let single_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

async fn run_speak(args: &TtsArgs, ctx: &ToolContext) -> Result<String> {
    let prebuffer_secs = match args.prebuffer {
        Some(v) => {
            let v = ensure_finite("prebuffer", v)?;
            if v < 0.0 {
                bail!("`prebuffer` must be >= 0, got {v}");
            }
            v
        }
        None => ctx.config.tts.prebuffer_secs.max(0.0),
    };

    let (speaker, used_default_voice) = resolve_speaker_source(args, ctx).await?;
    let mut params = args.to_generate_params();
    if params.pace.is_none() {
        let cfg_pace = ctx.config.tts.default_pace;
        if cfg_pace != 0.0 {
            params.pace = Some(cfg_pace);
        }
    }
    let mut body = build_generate_payload(&args.text, &speaker, &params)?;

    if args.dry_run {
        return serde_json::to_string_pretty(&body)
            .context("Failed to serialize dry-run /v2/generate payload");
    }

    let client = ZonosClient::connect(&args.server_url, ctx).await?;
    let session_id = resolve_session_id(args.session_id.as_deref(), ctx);
    let t0 = Instant::now();
    let gen_stream = client
        .open_generate_stream(&mut body, session_id, used_default_voice)
        .await?;

    // Cancel any previous background TTS task before replacing the audio stream.
    if let Some(spawner) = &ctx.bg_tasks {
        let _ = spawner.cancel_by_external_key_without_hook(|k| k == TTS_BG_EXTERNAL_KEY);
    }

    let sample_rate = gen_stream.sample_rate;
    let channels = gen_stream.channels;
    let playback = PlaybackSession::start(sample_rate, channels)?;

    if let Some(spawner) = &ctx.bg_tasks
        && args.wait != Some(true)
    {
        let cancel_handle = playback.cancel_handle();
        let label = format!("speak \"{}\"", short_preview(&args.text, 40));
        let bg_session_id = ctx.session_id.clone().unwrap_or_default();
        spawner.spawn_with_cancel(
            BackgroundTaskSpec {
                session_id: bg_session_id,
                tool_name: "tts:speak".to_string(),
                label,
                include_in_context: false,
                external_key: Some(TTS_BG_EXTERNAL_KEY.to_string()),
                quiet_on_success: true,
            },
            Some(cancel_hook(move || async move {
                cancel_handle.cancel();
            })),
            move |progress| async move {
                progress.report(format!("streaming {sample_rate} Hz audio"));
                let stats = stream_to_playback(gen_stream, playback, prebuffer_secs, t0).await?;
                Ok(format_playback_stats(&stats))
            },
        );

        return Ok("Speaking.".to_string());
    }

    let stats = stream_to_playback(gen_stream, playback, prebuffer_secs, t0).await?;
    Ok(format_playback_stats(&stats))
}

async fn run_clone(args: &TtsArgs, ctx: &ToolContext) -> Result<String> {
    let raw_clip = args
        .voice_clip
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "`tts clone` requires `voice_clip` (a local audio path or session handle like `a#1` / `last_audio`)."
            )
        })?;
    let session_id = resolve_session_id(args.session_id.as_deref(), ctx).ok_or_else(|| {
        anyhow::anyhow!(
            "`tts clone` requires a `session_id` (or an active Archon session / `[tts].session_id`) for `X-TTS-Session-ID`."
        )
    })?;
    let path = resolve_input_audio_local(raw_clip, ctx)?;
    let audio_b64 = read_base64_capped(&path, "voice_clip").await?;
    let client = ZonosClient::connect(&args.server_url, ctx).await?;
    let cloned = client.clone_speaker(&audio_b64, session_id).await?;

    let mut out = format!(
        "Cached cloned speaker on {} (session_id={session_id}):\n  id: {}",
        client.base_url_display(),
        cloned.id
    );
    if let Some(label) = cloned.label {
        let _ = write!(out, "\n  label: {label}");
    }
    let _ = write!(
        out,
        "\nPass `voice=\"{}\"` on subsequent `tts speak` calls in this session.",
        cloned.id
    );
    Ok(out)
}

async fn run_list_speakers(args: &TtsArgs, ctx: &ToolContext) -> Result<String> {
    let client = ZonosClient::connect(&args.server_url, ctx).await?;
    let session_id = resolve_session_id(args.session_id.as_deref(), ctx);
    let speakers = client.fetch_speakers(session_id).await?;
    Ok(format!(
        "Voices on {}:\n{}",
        client.base_url_display(),
        format_speaker_list(&speakers)
    ))
}

fn run_list_presets() -> String {
    format!("Built-in Voice Design presets:\n{}", format_presets())
}

fn run_stop(ctx: &ToolContext) -> String {
    let cancelled_jobs = ctx
        .bg_tasks
        .as_ref()
        .map(|spawner| spawner.cancel_by_external_key_without_hook(|k| k == TTS_BG_EXTERNAL_KEY))
        .unwrap_or_default();
    let stopped_audio = stop_active_playback();

    if stopped_audio || !cancelled_jobs.is_empty() {
        if cancelled_jobs.is_empty() {
            "Stopped active TTS playback.".to_string()
        } else {
            format!(
                "Stopped active TTS playback (cancelled background job(s): {}).",
                cancelled_jobs.join(", ")
            )
        }
    } else {
        "No active TTS playback to stop.".to_string()
    }
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "tts";
    const DESCRIPTION: &'static str = "Stream text-to-speech playback via a local or remote ZONOS3 server (configured under `[tts]` in config; native `/v2/generate` API with full Voice Design steering controls and session-scoped voice cloning). Actions: `speak` (default — synthesize `text` and stream float32 PCM audio to local speakers; supports `voice`, `voice_clip` [local path or session handle `a#N`/`last_audio`], `voice_embedding`, `preset`, `accent`/`accent_strength`, `accent_adapter`, Voice Design sliders [`gender`, `age`, `pitch`, `range`, `deep`, `bright`, `husky`, `raspy`, `soft`, `authority`, `room`, `projection`, `pace`, `chatty`, `hesitant`, `lively`, `emphasis`, `valence`, `arousal`, `angry`, `happy`, `sad`, `calm`, `scared`, `confused`], raw `controls` overrides, `steer_hold`/`steer_onset`/`steer_ramp`, `seed`, `temperature`, `dry_run=true`, and `wait=true`; plays in the background in interactive sessions after the initial server handshake), `clone` (upload `voice_clip` via `POST /v2/speakers` with `X-TTS-Session-ID` and return a reusable speaker ID), `list_speakers` (list available voices via `GET /v2/speakers`), `list_presets` (show built-in Voice Design presets offline), `stop` (immediately silence active TTS playback).";
    const SUBACTIONS: &'static [&'static str] =
        &["speak", "clone", "list_speakers", "list_presets", "stop"];
    const DEFAULT_ACTION: Option<&'static str> = Some("speak");
    const PARAM_HINT: &'static str = "[speak|clone|list_speakers|list_presets|stop] [text=...] [voice=...|voice_clip=...|voice_embedding=...] [preset=...] [accent=...] [accent_strength=1.0] [pace=...] [projection=...] [controls={...}] [steer_hold=0.35] [seed=...] [wait=true] [dry_run=true]";
    const SHORT_SUMMARY: &'static str = "Stream text-to-speech via ZONOS3 with Voice Design controls and voice cloning (speak, clone, list_speakers, list_presets, stop).";
    type Args = TtsArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("speak") {
            "speak" => &["text"],
            "clone" => &["voice_clip"],
            "list_speakers" | "list_presets" | "stop" => &[],
            _ => &["text"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("speak");
        match action {
            "speak" => {
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                if text.trim().is_empty() {
                    Some("speak".to_string())
                } else {
                    Some(format!("speak \"{}\"", short_preview(text, 44)))
                }
            }
            "clone" => {
                let clip = args
                    .get("voice_clip")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(c) = clip {
                    let name = Path::new(c)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(c);
                    Some(format!("clone [{name}]"))
                } else {
                    Some("clone".to_string())
                }
            }
            other => Some(other.to_string()),
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }

    fn quiet_manual_on_success(args: &Value) -> bool {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("speak");
        matches!(action, "speak" | "stop")
            && args.get("dry_run").and_then(Value::as_bool) != Some(true)
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            TtsAction::Speak => run_speak(&args, ctx).await,
            TtsAction::Clone => run_clone(&args, ctx).await,
            TtsAction::ListSpeakers => run_list_speakers(&args, ctx).await,
            TtsAction::ListPresets => Ok(run_list_presets()),
            TtsAction::Stop => Ok(run_stop(ctx)),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use serde_json::json;

    fn test_ctx(root: PathBuf, cfg: Config) -> ToolContext {
        ToolContext {
            root,
            max_output_size: 64 * 1024,
            active_skill: None,
            session_id: Some("sess-test".into()),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[tokio::test]
    async fn list_presets_and_stop_work_offline() {
        let ctx = test_ctx(std::env::temp_dir(), Config::default());

        let presets_args: TtsArgs =
            serde_json::from_value(json!({ "action": "list_presets" })).unwrap();
        let presets = Tool::execute(presets_args, &ctx).await.unwrap();
        assert!(presets.contains("BBC newsreader"));
        assert!(presets.contains("Young Australian"));

        let stop_args: TtsArgs = serde_json::from_value(json!({ "action": "stop" })).unwrap();
        let stopped = Tool::execute(stop_args, &ctx).await.unwrap();
        assert!(stopped.contains("TTS playback"));
    }

    #[tokio::test]
    async fn dry_run_returns_v2_generate_payload_without_network() {
        let ctx = test_ctx(std::env::temp_dir(), Config::default());
        let args: TtsArgs = serde_json::from_value(json!({
            "text": "G'day from Archon",
            "accent": "Australia",
            "steer_hold": 0.35,
            "dry_run": true,
        }))
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            parsed,
            json!({
                "text": "G'day from Archon",
                "stream": true,
                "format": "pcm",
                "speaker_embedding_id": "glow",
                "speaker_mode": "embedding",
                "controls": {
                    "accents_en.australian": 1.0,
                },
                "steer_hold": 0.35,
            })
        );
    }

    #[tokio::test]
    async fn rejects_mutually_exclusive_speaker_sources() {
        let ctx = test_ctx(std::env::temp_dir(), Config::default());
        let args: TtsArgs = serde_json::from_value(json!({
            "text": "hello",
            "voice": "glow",
            "voice_clip": "sample.wav",
            "dry_run": true,
        }))
        .unwrap();
        let err = Tool::execute(args, &ctx).await.unwrap_err();
        assert!(err.to_string().contains("mutually exclusive"));
    }

    #[test]
    fn positional_keys_and_header_labels() {
        let empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("speak", &empty), &["action"]);
        assert_eq!(Tool::positional_keys("clone", &empty), &["action"]);
        assert_eq!(Tool::positional_keys("hello world", &empty), &["text"]);

        let mut clone_map = serde_json::Map::new();
        clone_map.insert("action".into(), json!("clone"));
        assert_eq!(Tool::positional_keys("a#1", &clone_map), &["voice_clip"]);

        assert_eq!(
            Tool::header_label(&json!({ "text": "Hello   world" })).as_deref(),
            Some("speak \"Hello world\"")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "clone", "voice_clip": "/tmp/foo.wav" }))
                .as_deref(),
            Some("clone [foo.wav]")
        );
    }

    #[test]
    fn quiet_manual_on_success_matches_speak_and_stop_only() {
        assert!(Tool::quiet_manual_on_success(&json!({ "text": "hi" })));
        assert!(Tool::quiet_manual_on_success(
            &json!({ "action": "speak", "text": "hi" })
        ));
        assert!(Tool::quiet_manual_on_success(&json!({ "action": "stop" })));
        assert!(!Tool::quiet_manual_on_success(
            &json!({ "action": "speak", "text": "hi", "dry_run": true })
        ));
        assert!(!Tool::quiet_manual_on_success(
            &json!({ "action": "list_speakers" })
        ));
        assert!(!Tool::quiet_manual_on_success(
            &json!({ "action": "list_presets" })
        ));
        assert!(!Tool::quiet_manual_on_success(
            &json!({ "action": "clone", "voice_clip": "a#1" })
        ));
    }
}
