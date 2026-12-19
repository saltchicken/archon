/// WebSocket endpoint for streaming audio in / transcripts out.
///
/// Protocol:
/// - Client → Server: binary frames containing PCM f32 mono samples (16 kHz)
/// - Server → Client: text frames with JSON events:
///   - `{"type":"status","state":"listening"|"processing"}`
///   - `{"type":"transcript","text":"..."}`

use crate::input::websocket::frame_to_samples;
use crate::output::events::{StatusEvent, TranscriptEvent};
use crate::pipeline::vad::VadSegmenter;
use crate::server::AppState;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};

pub async fn websocket_handler(ws: WebSocketUpgrade) -> impl IntoResponse {
    ws.on_upgrade(handle_socket)
}

async fn handle_socket(mut socket: WebSocket, State(state): State<AppState>) {
    let mut vad = VadSegmenter::new();

    // Send initial status
    send_status(&mut socket, StatusEvent::listening()).await;

    while let Some(Ok(msg)) = socket.next().await {
        match msg {
            Message::Binary(data) => {
                let samples = frame_to_samples(&data);
                if samples.is_empty() {
                    continue;
                }

                // Feed through VAD (assumes 16 kHz mono from client)
                let segments = vad.push_samples(&samples);

                for segment in segments {
                    send_status(&mut socket, StatusEvent::processing()).await;

                    // Transcribe (blocking work off the async runtime)
                    let stt = state.stt.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        let mut guard = stt.blocking_lock();
                        guard.transcribe_sync(&segment)
                    })
                    .await;

                    match result {
                        Ok(Ok(text)) => {
                            if !text.trim().is_empty() {
                                send_transcript(&mut socket, text).await;
                            }
                        }
                        Ok(Err(e)) => {
                            tracing::error!("Transcription error: {}", e);
                        }
                        Err(e) => {
                            tracing::error!("Transcription task failed: {}", e);
                        }
                    }
                }

                send_status(&mut socket, StatusEvent::listening()).await;
            }
            Message::Close(_) => break,
            Message::Ping(data) => {
                let _ = socket.send(Message::Pong(data)).await;
            }
            _ => {}
        }
    }

    // Flush any remaining utterance on disconnect
    if let Some(segment) = vad.flush() {
        let stt = state.stt.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut guard = stt.blocking_lock();
            guard.transcribe_sync(&segment)
        })
        .await;

        if let Ok(Ok(text)) = result {
            if !text.trim().is_empty() {
                send_transcript(&mut socket, text).await;
            }
        }
    }

    tracing::info!("WebSocket client disconnected");
}

async fn send_status(socket: &mut WebSocket, event: StatusEvent) {
    if let Ok(msg) = serde_json::to_string(&event) {
        let _ = socket.send(Message::Text(msg)).await;
    }
}

async fn send_transcript(socket: &mut WebSocket, text: String) {
    let evt = TranscriptEvent::new(text);
    if let Ok(msg) = serde_json::to_string(&evt) {
        let _ = socket.send(Message::Text(msg)).await;
    }
}
