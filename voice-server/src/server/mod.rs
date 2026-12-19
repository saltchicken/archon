pub mod http;
pub mod ws;

use crate::config::ServerConfig;
use crate::pipeline::stt::WhisperStt;
use axum::{
    routing::{get, post},
    Router,
};
use std::sync::Arc;
use tokio::sync::Mutex;

/// Shared application state for the Axum server.
pub struct AppState {
    pub stt: Arc<Mutex<WhisperStt>>,
    pub config: ServerConfig,
}

/// Build the Axum router with all routes.
pub fn build_app(state: AppState) -> Router {
    let cors = tower_http::cors::CorsLayer::permissive();

    Router::new()
        .route("/health", get(http::health))
        .route("/transcribe", post(http::transcribe))
        .route("/ws", get(ws::websocket_handler))
        .layer(cors)
        .with_state(state)
}
