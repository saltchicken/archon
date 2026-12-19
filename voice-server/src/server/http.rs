/// HTTP endpoints: health check and one-shot transcription.

use crate::server::AppState;
use axum::{extract::State, http::StatusCode, Json};
use serde_json::{json, Value};

/// `GET /health` — liveness probe.
pub async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

/// `POST /transcribe` — one-shot transcription.
///
/// Accepts raw PCM f32 mono audio in the request body (16 kHz).
/// Returns `{"text": "..."}` on success.
pub async fn transcribe(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Empty audio body" })),
        ));
    }

    // Interpret as f32 LE samples
    let samples: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    if samples.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Invalid audio data (not f32)" })),
        ));
    }

    let stt = state.stt.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut guard = stt.blocking_lock();
        guard.transcribe_sync(&samples)
    })
    .await;

    match result {
        Ok(Ok(text)) => Ok(Json(json!({ "text": text.trim() }))),
        Ok(Err(e)) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Transcription failed: {}", e) })),
        )),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Task panicked: {}", e) })),
        )),
    }
}
