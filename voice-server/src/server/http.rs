//! HTTP endpoints: web UI, health probe, and one-shot audio transcription.

use crate::config::format_with_skill;
use crate::input::websocket::frame_to_samples;
use crate::output::archon_ipc::{format_host_port, send_to_archon};
use crate::pipeline::resample::{TARGET_SAMPLE_RATE, resample_mono_f32};
use crate::server::AppState;
use axum::Json;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Html;
use serde::Deserialize;
use serde_json::{Value, json};

const INDEX_HTML: &str = include_str!("../../web/index.html");

/// `GET /` — serves the built-in browser dictation test client.
pub async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

/// `GET /health` — liveness & capability probe.
pub async fn health(State(state): State<AppState>) -> Json<Value> {
    let archon_ipc = format_host_port(&state.config.archon_host, state.config.archon_port);
    Json(json!({
        "status": "ok",
        "language": state.config.language,
        "gpu": state.config.gpu,
        "archon_ipc": archon_ipc,
        "inject_default": state.config.inject,
        "submit_default": state.config.submit,
        "skill_default": state.config.skill,
    }))
}

/// Optional query parameters for `POST /transcribe`.
#[derive(Debug, Default, Deserialize)]
pub struct TranscribeQuery {
    /// Source PCM sample rate in Hz (defaults to 16000).
    pub sample_rate: Option<u32>,
    /// Optional language override (e.g. `"en"`, `"auto"`).
    pub language: Option<String>,
    /// Override whether to inject the transcript into Archon IPC.
    pub inject: Option<bool>,
    /// Override whether injected text auto-submits in Archon.
    pub submit: Option<bool>,
    /// Override `@<skill>` prefix when injecting into Archon.
    pub skill: Option<String>,
}

/// `POST /transcribe` — one-shot transcription of raw PCM `f32` LE mono audio.
///
/// Returns `{"text": "...", "injected": true|false, "skill": ...}` on success.
pub async fn transcribe(
    State(state): State<AppState>,
    Query(query): Query<TranscribeQuery>,
    body: Bytes,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Empty audio body" })),
        ));
    }

    let raw_samples = frame_to_samples(&body);
    if raw_samples.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Invalid audio data (expected little-endian f32 PCM)" })),
        ));
    }

    let src_rate = query.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
    if src_rate == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "sample_rate must be > 0" })),
        ));
    }
    let samples = resample_mono_f32(&raw_samples, src_rate);

    let text = state
        .stt
        .transcribe(samples, query.language)
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("Transcription failed: {e}") })),
            )
        })?;
    let trimmed = text.trim().to_string();

    let should_inject = query.inject.unwrap_or(state.config.inject);
    let submit = query.submit.unwrap_or(state.config.submit);
    let effective_skill = match query.skill {
        Some(s) if s.trim().is_empty() => None,
        Some(s) => Some(s),
        None => state.config.skill.clone(),
    };

    let mut injected = false;
    if should_inject && !trimmed.is_empty() {
        let payload = format_with_skill(&trimmed, effective_skill.as_deref());
        send_to_archon(
            &state.config.archon_host,
            state.config.archon_port,
            &payload,
            submit,
        )
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": format!("Archon IPC injection failed: {e}"),
                    "text": trimmed,
                })),
            )
        })?;
        injected = true;
    }

    Ok(Json(json!({
        "text": trimmed,
        "injected": injected,
        "skill": effective_skill,
    })))
}
