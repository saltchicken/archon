pub mod http;
pub mod ws;

use crate::config::ServerConfig;
use crate::pipeline::stt::WhisperStt;
use axum::Router;
use axum::http::{HeaderValue, Method, header};
use axum::routing::{get, post};
use tower_http::cors::{AllowOrigin, CorsLayer};

/// Shared application state for the Axum server.
#[derive(Clone)]
pub struct AppState {
    pub stt: WhisperStt,
    pub config: ServerConfig,
}

/// Returns `true` if the `Origin` header targets a loopback host (`localhost`,
/// `127.0.0.1`, or `[::1]`) over HTTP/HTTPS.
///
/// Restricting CORS to loopback origins allows a local webapp (or dev server on
/// any port) to call `archon-voice`, while preventing arbitrary external sites
/// from sending audio or injecting prompts into Archon.
pub fn is_loopback_origin(origin: &HeaderValue) -> bool {
    let Ok(raw) = origin.to_str() else {
        return false;
    };
    let Some(rest) = raw
        .strip_prefix("http://")
        .or_else(|| raw.strip_prefix("https://"))
    else {
        return false;
    };
    // Strip optional path (origins shouldn't have one, reject if present).
    if rest.contains('/') {
        return false;
    }

    if let Some(ipv6_rest) = rest.strip_prefix("[::1]") {
        return ipv6_rest.is_empty()
            || ipv6_rest
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
    }

    let (host, port) = match rest.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (rest, None),
    };
    if let Some(p) = port
        && (p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()))
    {
        return false;
    }

    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

/// Builds the Axum router with all HTTP + WebSocket routes.
pub fn build_app(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| {
            is_loopback_origin(origin)
        }))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT]);

    Router::new()
        .route("/", get(http::index))
        .route("/health", get(http::health))
        .route("/transcribe", post(http::transcribe))
        .route("/ws", get(ws::websocket_handler))
        .layer(cors)
        .with_state(state)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn loopback_origin_predicate_allows_local_and_rejects_external() {
        let allowed = [
            "http://localhost",
            "http://localhost:3000",
            "https://localhost:5173",
            "http://127.0.0.1:8765",
            "http://[::1]:8765",
            "http://[::1]",
        ];
        for o in allowed {
            assert!(
                is_loopback_origin(&HeaderValue::from_str(o).unwrap()),
                "should allow {o}"
            );
        }

        let denied = [
            "https://evil.example.com",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "http://192.168.1.10:3000",
            "http://localhost:abc",
            "http://localhost:3000/path",
            "null",
        ];
        for o in denied {
            assert!(
                !is_loopback_origin(&HeaderValue::from_str(o).unwrap()),
                "should deny {o}"
            );
        }
    }
}
