//! Axum web server: WebSocket bridge to the engine, HTTP handlers, and event
//! broadcast fan-out to all connected clients.

use crate::{
    engine::protocol::{EngineCommand, EngineEvent},
    web::protocol::WireEvent,
};
use axum::{
    Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{IntoResponse, Json, Response},
    routing::get,
};
use futures_util::{SinkExt, StreamExt};
use tokio::sync::broadcast;
use tokio::sync::mpsc::UnboundedSender;

/// Shared state for the web server handlers.
#[derive(Clone)]
pub struct WebState {
    /// Send commands to the engine.
    pub cmd_tx: UnboundedSender<EngineCommand>,
    /// Broadcast events to all connected WebSocket clients.
    pub event_broadcast: broadcast::Sender<WireEvent>,
}

/// Build the axum router with all routes.
pub fn build_router(state: WebState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/health", get(health_handler))
        .route("/ws", get(ws_upgrade))
        .with_state(state)
}

// ─────────────────────────────────────────────────────────────────────────────
// HTTP handlers
// ─────────────────────────────────────────────────────────────────────────────

/// Serve the embedded single-page application.
async fn index_handler() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        include_str!("../../web/index.html"),
    )
}

/// Health-check endpoint returning server status and connected client count.
async fn health_handler(State(state): State<WebState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "connected_clients": state.event_broadcast.receiver_count(),
    }))
}

// ─────────────────────────────────────────────────────────────────────────────
// WebSocket bridge
// ─────────────────────────────────────────────────────────────────────────────

/// Upgrade an HTTP connection to WebSocket.
async fn ws_upgrade(ws: WebSocketUpgrade, State(state): State<WebState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

/// Handle a single WebSocket connection: read commands from the client and
/// forward broadcast events back.
async fn handle_ws(socket: WebSocket, state: WebState) {
    let (mut ws_tx, mut ws_rx) = socket.split();

    // Subscribe to the shared broadcast channel for engine events.
    let mut event_sub = state.event_broadcast.subscribe();

    // Channel for ad-hoc outgoing messages (e.g. error responses from the reader).
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<String>(8);

    // Writer task: forward broadcast events + ad-hoc messages to this client.
    let writer = tokio::spawn(async move {
        loop {
            tokio::select! {
                recv_result = event_sub.recv() => {
                    match recv_result {
                        Ok(event) => {
                            let json = match serde_json::to_string(&event) {
                                Ok(j) => j,
                                Err(e) => {
                                    tracing::warn!("Failed to serialize WireEvent: {e}");
                                    continue;
                                }
                            };
                            if ws_tx.send(Message::Text(json.into())).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(n)) => {
                            tracing::debug!("WS client lagged, skipped {n} events");
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                msg = out_rx.recv() => {
                    match msg {
                        Some(text) => {
                            if ws_tx.send(Message::Text(text.into())).await.is_err() {
                                break;
                            }
                        }
                        None => break, // all senders dropped
                    }
                }
            }
        }
    });

    // Reader loop: receive WireCommands from the client and forward to engine.
    while let Some(Ok(msg)) = ws_rx.next().await {
        match msg {
            Message::Text(text) => {
                match serde_json::from_str::<crate::web::protocol::WireCommand>(&text) {
                    Ok(cmd) => {
                        if state.cmd_tx.send(cmd.to_engine_command()).is_err() {
                            tracing::warn!("Engine command channel closed; dropping WS client");
                            break;
                        }
                    }
                    Err(e) => {
                        let err = serde_json::json!({
                            "type": "error",
                            "message": format!("Invalid command: {e}")
                        })
                        .to_string();
                        if out_tx.send(err).await.is_err() {
                            break;
                        }
                    }
                }
            }
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => {}
            // Ignore binary and other message types.
            _ => {}
        }
    }

    let _ = writer.await;
    tracing::debug!("WebSocket client disconnected");
}

// ─────────────────────────────────────────────────────────────────────────────
// Event broadcaster
// ─────────────────────────────────────────────────────────────────────────────

/// Spawn a task that reads engine events and broadcasts them as `WireEvent` to
/// all connected WebSocket clients.
pub fn spawn_event_broadcaster(
    mut ev_rx: tokio::sync::mpsc::UnboundedReceiver<EngineEvent>,
    broadcast_tx: broadcast::Sender<WireEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = ev_rx.recv().await {
            let wire_event = WireEvent::from(event);
            // `send` returns Err if there are no active receivers — that's fine,
            // new clients may connect later.
            if broadcast_tx.send(wire_event).is_err() {
                continue;
            }
        }
        tracing::info!("Event broadcaster exiting (engine channel closed)");
    })
}
