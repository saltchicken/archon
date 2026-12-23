//! Axum web server: WebSocket bridge to the engine, HTTP handlers, auth/origin
//! hardening, initial state synchronization, and event broadcast fan-out.

use crate::{
    config::Config,
    engine::protocol::{EngineCommand, EngineEvent},
    web::protocol::{
        WireCommand, WireEvent, WireMemory, WireSessionToolState, WireSkillDefinition,
    },
};
use anyhow::{Context, Result, bail};
use axum::{
    Router,
    extract::{
        Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Json, Response},
    routing::get,
};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::{RwLock, broadcast, mpsc::UnboundedSender, oneshot, watch};

/// Name of the `HttpOnly; SameSite=Strict` cookie carrying the session token.
pub const AUTH_COOKIE_NAME: &str = "archon_web_token";

/// Cached snapshot of the latest engine state so newly connected or
/// reconnecting WebSocket clients immediately receive current model, memory,
/// skills, tools, chat history, plan, pinned pages, and pending prompts.
pub struct WebStateSnapshot {
    config: Config,
    model: String,
    num_ctx: u32,
    max_tool_output_size: usize,
    chat: Option<WireEvent>,
    memory: WireEvent,
    skills: WireEvent,
    session_tools: WireEvent,
    plan: Option<WireEvent>,
    pinned_pages: Option<WireEvent>,
    attachments: Option<WireEvent>,
    token_usage: Option<WireEvent>,
    sessions: Option<WireEvent>,
    pending_approval: Option<WireEvent>,
    pending_truncated: Option<WireEvent>,
    background_tasks: Option<WireEvent>,
}

impl WebStateSnapshot {
    /// Seed the initial snapshot from startup config and target model before
    /// any engine events have been emitted.
    pub fn new(config: Config, model: String) -> Self {
        let num_ctx = config.context_for_model(&model);
        let max_tool_output_size = config.max_tool_output_for_model(&model);
        let memory = WireEvent::MemoryUpdated {
            global_memory: WireMemory::from(&config.global_memory),
            workspace_memory: WireMemory::from(&config.workspace_memory),
        };
        let skills = WireEvent::SkillsUpdated {
            skills: config
                .skills
                .iter()
                .map(WireSkillDefinition::from)
                .collect(),
        };
        let session_tools = WireEvent::SessionToolsUpdated {
            state: WireSessionToolState {
                loaded: Vec::new(),
                force_enabled: Vec::new(),
                force_disabled: Vec::new(),
            },
        };
        Self {
            config,
            model,
            num_ctx,
            max_tool_output_size,
            chat: None,
            memory,
            skills,
            session_tools,
            plan: None,
            pinned_pages: None,
            attachments: None,
            token_usage: None,
            sessions: None,
            pending_approval: None,
            pending_truncated: None,
            background_tasks: None,
        }
    }

    /// Update the cached snapshot from an outgoing engine event.
    pub fn apply_engine_event(&mut self, event: &EngineEvent, wire: &WireEvent) {
        match event {
            EngineEvent::ChatUpdated { num_ctx, .. } => {
                self.num_ctx = *num_ctx;
                self.chat = Some(wire.clone());
                self.pending_approval = None;
                self.pending_truncated = None;
            }
            EngineEvent::MemoryUpdated { .. } => {
                self.memory = wire.clone();
            }
            EngineEvent::SkillsUpdated(_) => {
                self.skills = wire.clone();
            }
            EngineEvent::ModelConfigUpdated {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                self.model.clone_from(model);
                self.num_ctx = *num_ctx;
                self.max_tool_output_size = *max_tool_output_size;
            }
            EngineEvent::WorkspaceSwitched {
                config,
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                self.config = (**config).clone();
                self.model.clone_from(model);
                self.num_ctx = *num_ctx;
                self.max_tool_output_size = *max_tool_output_size;
                self.memory = WireEvent::MemoryUpdated {
                    global_memory: WireMemory::from(&config.global_memory),
                    workspace_memory: WireMemory::from(&config.workspace_memory),
                };
                self.skills = WireEvent::SkillsUpdated {
                    skills: config
                        .skills
                        .iter()
                        .map(WireSkillDefinition::from)
                        .collect(),
                };
                self.pending_approval = None;
                self.pending_truncated = None;
            }
            EngineEvent::SessionToolsUpdated(_) => {
                self.session_tools = wire.clone();
            }
            EngineEvent::PlanUpdated { .. } => {
                self.plan = Some(wire.clone());
            }
            EngineEvent::PinnedPagesUpdated(_) => {
                self.pinned_pages = Some(wire.clone());
            }
            EngineEvent::AttachmentsUpdated(_) => {
                self.attachments = Some(wire.clone());
            }
            EngineEvent::TokenUsageUpdated { .. } => {
                self.token_usage = Some(wire.clone());
            }
            EngineEvent::SessionsListed(_) => {
                self.sessions = Some(wire.clone());
            }
            EngineEvent::ToolApprovalRequested { .. } => {
                self.pending_approval = Some(wire.clone());
            }
            EngineEvent::TruncatedToolResolutionRequested { .. } => {
                self.pending_truncated = Some(wire.clone());
            }
            EngineEvent::BackgroundTasksUpdated(_) => {
                self.background_tasks = Some(wire.clone());
            }
            EngineEvent::ToolStarted { .. }
            | EngineEvent::ToolCompleted
            | EngineEvent::StreamStarted => {
                self.pending_approval = None;
                self.pending_truncated = None;
            }
            _ => {}
        }
    }

    /// Build the ordered list of events to replay to a newly connected client.
    pub fn initial_events(&self) -> Vec<WireEvent> {
        let mut events = Vec::with_capacity(12);
        events.push(WireEvent::ModelConfigUpdated {
            model: self.model.clone(),
            num_ctx: self.num_ctx,
            max_tool_output_size: self.max_tool_output_size,
        });
        events.push(self.memory.clone());
        events.push(self.skills.clone());
        events.push(self.session_tools.clone());
        if let Some(ref ev) = self.chat {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.plan {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.pinned_pages {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.attachments {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.token_usage {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.sessions {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.pending_approval {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.pending_truncated {
            events.push(ev.clone());
        }
        if let Some(ref ev) = self.background_tasks {
            events.push(ev.clone());
        }
        events
    }

    /// Convert a `WireCommand` into an `EngineCommand`, filling in missing (`0`)
    /// model limits from the active `Config` so clients don't clobber configured
    /// context windows or tool-output caps.
    pub fn resolve_command(&self, mut cmd: WireCommand) -> EngineCommand {
        match &mut cmd {
            WireCommand::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                if *num_ctx == 0 {
                    *num_ctx = self.config.context_for_model(model);
                }
                if *max_tool_output_size == 0 {
                    *max_tool_output_size = self.config.max_tool_output_for_model(model);
                }
            }
            WireCommand::SendPrompt { turn, .. }
            | WireCommand::ResolveTool { turn, .. }
            | WireCommand::ResolveTruncatedTool { turn, .. }
            | WireCommand::SetTurnConfig { config: turn }
                if turn.num_ctx == 0 =>
            {
                turn.num_ctx = self.num_ctx;
            }
            _ => {}
        }
        cmd.to_engine_command()
    }
}

/// Shared state for the web server handlers.
#[derive(Clone)]
pub struct WebState {
    /// Send commands to the engine.
    pub cmd_tx: UnboundedSender<EngineCommand>,
    /// Broadcast events to all connected WebSocket clients.
    pub event_broadcast: broadcast::Sender<WireEvent>,
    /// Synchronized state snapshot replayed to new/reconnecting clients.
    pub snapshot: Arc<RwLock<WebStateSnapshot>>,
    /// Per-boot secret token required for `/` and `/ws`.
    pub auth_token: Arc<str>,
    /// Shutdown signal watched by all WebSocket tasks so Ctrl+C / SIGTERM
    /// closes connections and drops `WebState` without deadlocking.
    pub shutdown: watch::Receiver<bool>,
}

/// Generate a cryptographically random 256-bit (64 hex chars) auth token.
pub fn generate_auth_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    #[cfg(unix)]
    {
        use std::io::Read as _;
        let mut f = std::fs::File::open("/dev/urandom")
            .context("Failed to open /dev/urandom for auth token generation")?;
        f.read_exact(&mut bytes)
            .context("Failed to read random bytes from /dev/urandom")?;
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher as _, Hasher as _};
        for chunk in bytes.chunks_exact_mut(8) {
            let s = RandomState::new();
            let mut h = s.build_hasher();
            h.write_u64(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64),
            );
            chunk.copy_from_slice(&h.finish().to_le_bytes());
        }
    }

    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

/// Validate that a caller-supplied auth token is safe to place in a cookie
/// header and non-empty.
pub fn validate_auth_token(token: &str) -> Result<()> {
    if token.is_empty() {
        bail!("Auth token cannot be empty");
    }
    if !token
        .bytes()
        .all(|b| b.is_ascii_graphic() && !matches!(b, b';' | b',' | b'"' | b'\\'))
    {
        bail!(
            "Auth token contains invalid characters (use printable ASCII without whitespace, ';', ',', '\"', or '\\')"
        );
    }
    Ok(())
}

/// Constant-time byte-slice equality to avoid timing side-channels on token checks.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn verify_token(provided: Option<&str>, expected: &str) -> bool {
    provided.is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected.as_bytes()))
}

fn extract_cookie_token(headers: &HeaderMap) -> Option<&str> {
    for raw in headers.get_all(header::COOKIE) {
        let Ok(cookie_str) = raw.to_str() else {
            continue;
        };
        for part in cookie_str.split(';') {
            let trimmed = part.trim();
            if let Some(val) = trimmed.strip_prefix(AUTH_COOKIE_NAME)
                && let Some(val) = val.strip_prefix('=')
            {
                return Some(val.trim());
            }
        }
    }
    None
}

/// Validate the `Origin` header on WebSocket upgrades to prevent Cross-Site
/// WebSocket Hijacking (CSWSH).
///
/// - If `Origin` is absent (non-browser clients), allow (the auth token check
///   still gates access).
/// - If `Origin` is present, it must be `http://<authority>` or
///   `https://<authority>` (no path, query, fragment, userinfo, or whitespace)
///   and `<authority>` must match the request's `Host` header case-insensitively.
fn is_origin_allowed(headers: &HeaderMap) -> bool {
    let Some(origin_raw) = headers.get(header::ORIGIN) else {
        return true;
    };
    let Ok(origin) = origin_raw.to_str() else {
        return false;
    };
    let Some(authority) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    if authority.is_empty()
        || authority.contains('/')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('@')
        || authority.bytes().any(|b| b.is_ascii_whitespace())
    {
        return false;
    }
    let Some(host_raw) = headers.get(header::HOST) else {
        return false;
    };
    let Ok(host) = host_raw.to_str() else {
        return false;
    };
    authority.eq_ignore_ascii_case(host.trim())
}

#[derive(Debug, Default, Deserialize)]
struct TokenQuery {
    token: Option<String>,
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

const UNAUTHORIZED_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Archon Web — Authentication Required</title>
<style>
  body { font-family: monospace; background: #1e1e2e; color: #cdd6f4; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }
  .card { background: #181825; border: 1px solid #45475a; border-radius: 10px; padding: 24px; max-width: 440px; width: 90%; }
  h1 { font-size: 18px; color: #b4befe; margin: 0 0 12px; }
  p { font-size: 13px; color: #a6adc8; line-height: 1.5; margin: 0 0 16px; }
  form { display: flex; gap: 8px; }
  input { flex: 1; padding: 8px 10px; background: #313244; border: 1px solid #45475a; border-radius: 6px; color: #cdd6f4; font-family: inherit; }
  button { padding: 8px 14px; background: #89b4fa; color: #11111b; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; font-family: inherit; }
</style>
</head>
<body>
  <div class="card">
    <h1>Archon Web — Token Required</h1>
    <p>Open the tokenized URL printed in your terminal, or paste the access token below.</p>
    <form method="GET" action="/">
      <input type="password" name="token" placeholder="Access token" autocomplete="off" required autofocus>
      <button type="submit">Unlock</button>
    </form>
  </div>
</body>
</html>
"#;

/// Serve the embedded single-page application once authenticated via the
/// per-boot token (either `?token=<tok>`, which sets an `HttpOnly; SameSite=Strict`
/// cookie and redirects to `/`, or an existing valid cookie).
async fn index_handler(
    Query(query): Query<TokenQuery>,
    headers: HeaderMap,
    State(state): State<WebState>,
) -> Response {
    if verify_token(query.token.as_deref(), &state.auth_token) {
        let is_https = headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("https"));
        let secure_attr = if is_https { "; Secure" } else { "" };
        let cookie = format!(
            "{AUTH_COOKIE_NAME}={}; HttpOnly; SameSite=Strict; Path=/{secure_attr}",
            state.auth_token
        );
        let mut resp = (StatusCode::SEE_OTHER, "").into_response();
        resp.headers_mut()
            .insert(header::LOCATION, HeaderValue::from_static("/"));
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Ok(cookie_val) = HeaderValue::from_str(&cookie) {
            resp.headers_mut().insert(header::SET_COOKIE, cookie_val);
        }
        return resp;
    }

    if verify_token(extract_cookie_token(&headers), &state.auth_token) {
        return (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "text/html; charset=utf-8"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            include_str!("../../web/index.html"),
        )
            .into_response();
    }

    (
        StatusCode::UNAUTHORIZED,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        UNAUTHORIZED_HTML,
    )
        .into_response()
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

/// Upgrade an HTTP connection to WebSocket after validating same-origin and
/// authentication token (via cookie or `?token=`).
async fn ws_upgrade(
    ws: WebSocketUpgrade,
    Query(query): Query<TokenQuery>,
    headers: HeaderMap,
    State(state): State<WebState>,
) -> Response {
    if !is_origin_allowed(&headers) {
        tracing::warn!("Rejected WebSocket upgrade with disallowed Origin header");
        return (StatusCode::FORBIDDEN, "Disallowed Origin").into_response();
    }

    let authed = verify_token(query.token.as_deref(), &state.auth_token)
        || verify_token(extract_cookie_token(&headers), &state.auth_token);
    if !authed {
        tracing::warn!("Rejected unauthenticated WebSocket upgrade");
        return (StatusCode::FORBIDDEN, "Invalid or missing auth token").into_response();
    }

    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

/// Handle a single WebSocket connection: replay the initial state snapshot,
/// read commands from the client, and forward broadcast events back.
async fn handle_ws(socket: WebSocket, state: WebState) {
    let mut shutdown_rx = state.shutdown.clone();
    if *shutdown_rx.borrow() {
        return;
    }

    // Subscribe to live events BEFORE reading the snapshot so no events can be
    // missed in the window between snapshotting and streaming.
    let mut event_sub = state.event_broadcast.subscribe();
    let initial_events = {
        let snap = state.snapshot.read().await;
        snap.initial_events()
    };

    let (mut ws_tx, mut ws_rx) = socket.split();

    // Channel for ad-hoc outgoing messages (e.g. error responses from the reader).
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<String>(16);
    // Fires when the writer task exits so the reader also terminates promptly.
    let (writer_done_tx, mut writer_done_rx) = oneshot::channel::<()>();

    let mut writer_shutdown = shutdown_rx.clone();
    let writer = tokio::spawn(async move {
        let _done_guard = writer_done_tx;

        for event in initial_events {
            let Ok(json) = serde_json::to_string(&event) else {
                continue;
            };
            if ws_tx.send(Message::Text(json.into())).await.is_err() {
                return;
            }
        }

        loop {
            tokio::select! {
                _ = writer_shutdown.changed() => {
                    let _ = ws_tx.send(Message::Close(None)).await;
                    break;
                }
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
                        None => break, // reader dropped `out_tx`
                    }
                }
            }
        }
    });

    // Reader loop: receive WireCommands from the client and forward to engine.
    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => break,
            _ = &mut writer_done_rx => break,
            maybe_msg = ws_rx.next() => {
                let Some(Ok(msg)) = maybe_msg else {
                    break;
                };
                match msg {
                    Message::Text(text) => {
                        match serde_json::from_str::<WireCommand>(&text) {
                            Ok(cmd) => {
                                let engine_cmd = {
                                    let snap = state.snapshot.read().await;
                                    snap.resolve_command(cmd)
                                };
                                if state.cmd_tx.send(engine_cmd).is_err() {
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
        }
    }

    // Drop `out_tx` BEFORE awaiting `writer` so `out_rx.recv()` immediately
    // yields `None`, guaranteeing the writer exits and drops its broadcast
    // receiver even when the engine is idle.
    drop(out_tx);
    let _ = writer.await;
    tracing::debug!("WebSocket client disconnected");
}

// ─────────────────────────────────────────────────────────────────────────────
// Event broadcaster
// ─────────────────────────────────────────────────────────────────────────────

/// Spawn a task that reads engine events, updates the shared state snapshot,
/// and broadcasts them as `WireEvent` to all connected WebSocket clients.
pub fn spawn_event_broadcaster(
    mut ev_rx: tokio::sync::mpsc::UnboundedReceiver<EngineEvent>,
    broadcast_tx: broadcast::Sender<WireEvent>,
    snapshot: Arc<RwLock<WebStateSnapshot>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = ev_rx.recv().await {
            let wire_event = WireEvent::from(event.clone());
            {
                let mut snap = snapshot.write().await;
                snap.apply_engine_event(&event, &wire_event);
            }
            // `send` returns Err if there are no active receivers — that's fine,
            // new clients will receive the updated snapshot upon connecting.
            let _ = broadcast_tx.send(wire_event);
        }
        tracing::info!("Event broadcaster exiting (engine channel closed)");
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{Memory, ModelPreset};
    use std::net::SocketAddr;
    use std::time::Duration;
    use tokio::sync::mpsc;
    use tokio_tungstenite::{
        connect_async,
        tungstenite::{ClientRequestBuilder, Message as TungMessage},
    };

    struct TestServer {
        addr: SocketAddr,
        token: String,
        cmd_rx: mpsc::UnboundedReceiver<EngineCommand>,
        ev_tx: mpsc::UnboundedSender<EngineEvent>,
        event_broadcast: broadcast::Sender<WireEvent>,
        shutdown_tx: watch::Sender<bool>,
        server_handle: tokio::task::JoinHandle<()>,
        broadcaster_handle: tokio::task::JoinHandle<()>,
    }

    async fn spawn_test_server(config: Config, model: &str) -> TestServer {
        let token = generate_auth_token().unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        let (event_broadcast, _) = broadcast::channel::<WireEvent>(64);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let snapshot = Arc::new(RwLock::new(WebStateSnapshot::new(config, model.into())));
        let broadcaster_handle =
            spawn_event_broadcaster(ev_rx, event_broadcast.clone(), Arc::clone(&snapshot));

        let state = WebState {
            cmd_tx,
            event_broadcast: event_broadcast.clone(),
            snapshot,
            auth_token: Arc::from(token.as_str()),
            shutdown: shutdown_rx.clone(),
        };
        let app = build_router(state);

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();

        let mut graceful_rx = shutdown_rx;
        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = graceful_rx.changed().await;
                })
                .await;
        });

        TestServer {
            addr,
            token,
            cmd_rx,
            ev_tx,
            event_broadcast,
            shutdown_tx,
            server_handle,
            broadcaster_handle,
        }
    }

    #[test]
    fn generate_and_validate_auth_token_works() {
        let t1 = generate_auth_token().unwrap();
        let t2 = generate_auth_token().unwrap();
        assert_eq!(t1.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
        assert!(validate_auth_token(&t1).is_ok());
        assert!(validate_auth_token("").is_err());
        assert!(validate_auth_token("bad;token").is_err());
        assert!(validate_auth_token("bad token").is_err());
    }

    #[test]
    fn origin_validation_rules() {
        // Absent Origin is allowed (non-browser clients still gated by token).
        let empty = HeaderMap::new();
        assert!(is_origin_allowed(&empty));

        let make_headers = |origin: &str, host: &str| {
            let mut h = HeaderMap::new();
            h.insert(header::ORIGIN, HeaderValue::from_str(origin).unwrap());
            h.insert(header::HOST, HeaderValue::from_str(host).unwrap());
            h
        };

        assert!(is_origin_allowed(&make_headers(
            "http://127.0.0.1:3000",
            "127.0.0.1:3000"
        )));
        assert!(is_origin_allowed(&make_headers(
            "https://[::1]:3000",
            "[::1]:3000"
        )));
        assert!(is_origin_allowed(&make_headers(
            "https://LocalHost:3000",
            "localhost:3000"
        )));

        assert!(!is_origin_allowed(&make_headers(
            "https://evil.example",
            "127.0.0.1:3000"
        )));
        assert!(!is_origin_allowed(&make_headers("null", "127.0.0.1:3000")));
        assert!(!is_origin_allowed(&make_headers(
            "http://127.0.0.1:3000@evil.example",
            "127.0.0.1:3000"
        )));
        assert!(!is_origin_allowed(&make_headers(
            "http://127.0.0.1:3000/path",
            "127.0.0.1:3000"
        )));
    }

    #[tokio::test]
    async fn http_auth_flow_and_health() {
        let srv = spawn_test_server(Config::default(), "test-model").await;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();

        let base = format!("http://{}", srv.addr);

        // Unauthenticated GET / -> 401
        let resp = client.get(&base).send().await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Wrong token -> 401
        let resp = client
            .get(format!("{base}/?token=wrong"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Valid token -> 303 redirect to / with HttpOnly SameSite=Strict cookie
        let resp = client
            .get(format!("{base}/?token={}", srv.token))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::SEE_OTHER);
        assert_eq!(resp.headers().get(header::LOCATION).unwrap(), "/");
        let set_cookie = resp
            .headers()
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(set_cookie.contains(AUTH_COOKIE_NAME));
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));

        // Follow up GET / with cookie -> 200 HTML
        let resp = client
            .get(&base)
            .header(header::COOKIE, format!("{AUTH_COOKIE_NAME}={}", srv.token))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body = resp.text().await.unwrap();
        assert!(body.contains("Archon Web"));

        // Health endpoint
        let health: serde_json::Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["connected_clients"], 0);

        let _ = srv.shutdown_tx.send(true);
        let _ = srv.server_handle.await;
        drop(srv.ev_tx);
        let _ = srv.broadcaster_handle.await;
    }

    #[tokio::test]
    async fn ws_rejects_unauthenticated_and_cross_origin() {
        let srv = spawn_test_server(Config::default(), "test-model").await;

        // Missing token -> rejected
        let res = connect_async(format!("ws://{}/ws", srv.addr)).await;
        assert!(res.is_err());

        // Wrong token -> rejected
        let res = connect_async(format!("ws://{}/ws?token=wrong", srv.addr)).await;
        assert!(res.is_err());

        // Cross-origin with valid token -> rejected
        let req = ClientRequestBuilder::new(
            format!("ws://{}/ws?token={}", srv.addr, srv.token)
                .parse()
                .unwrap(),
        )
        .with_header("Origin", "https://evil.example");
        assert!(connect_async(req).await.is_err());

        // Null origin with valid token -> rejected
        let req = ClientRequestBuilder::new(
            format!("ws://{}/ws?token={}", srv.addr, srv.token)
                .parse()
                .unwrap(),
        )
        .with_header("Origin", "null");
        assert!(connect_async(req).await.is_err());

        let _ = srv.shutdown_tx.send(true);
        let _ = srv.server_handle.await;
        drop(srv.ev_tx);
        let _ = srv.broadcaster_handle.await;
    }

    #[tokio::test]
    async fn ws_replays_snapshot_relays_commands_and_cleans_up_on_disconnect() {
        let mut config = Config {
            global_memory: Memory {
                enabled: true,
                items: vec!["Prefers Rust".into()],
            },
            ..Config::default()
        };
        config.models.push(ModelPreset {
            name: "test-model".into(),
            context: 32768,
            max_tool_output_size: 4096,
            base_url: None,
            api_model: None,
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        });

        let mut srv = spawn_test_server(config, "test-model").await;

        // Connect using cookie + same-origin Origin header (mirroring browser)
        let req = ClientRequestBuilder::new(format!("ws://{}/ws", srv.addr).parse().unwrap())
            .with_header("Origin", format!("http://{}", srv.addr))
            .with_header("Cookie", format!("{AUTH_COOKIE_NAME}={}", srv.token));
        let (mut ws, _) = connect_async(req).await.unwrap();

        // Read the 4 initial snapshot events: model_config, memory, skills, session_tools
        let mut initial_types = Vec::new();
        let mut saw_model_ctx = 0u64;
        let mut saw_memory_item = false;
        for _ in 0..4 {
            let msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let TungMessage::Text(text) = msg else {
                panic!("expected text message");
            };
            let val: serde_json::Value = serde_json::from_str(&text).unwrap();
            let ty = val["type"].as_str().unwrap().to_string();
            if ty == "model_config_updated" {
                saw_model_ctx = val["num_ctx"].as_u64().unwrap();
            } else if ty == "memory_updated" {
                saw_memory_item = val["global_memory"]["items"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == "Prefers Rust");
            }
            initial_types.push(ty);
        }
        assert_eq!(
            initial_types,
            vec![
                "model_config_updated",
                "memory_updated",
                "skills_updated",
                "session_tools_updated"
            ]
        );
        assert_eq!(saw_model_ctx, 32768);
        assert!(saw_memory_item);
        assert_eq!(srv.event_broadcast.receiver_count(), 1);

        // Invalid JSON -> error response
        ws.send(TungMessage::Text("not valid json".into()))
            .await
            .unwrap();
        let err_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let TungMessage::Text(err_text) = err_msg else {
            panic!("expected error text");
        };
        assert!(err_text.contains("\"type\":\"error\""));
        assert!(err_text.contains("Invalid command"));

        // SwitchModel with 0 limits -> server fills in preset limits (32768 / 4096)
        ws.send(TungMessage::Text(
            r#"{"type":"switch_model","model":"test-model","num_ctx":0,"max_tool_output_size":0}"#
                .into(),
        ))
        .await
        .unwrap();
        let cmd = tokio::time::timeout(Duration::from_secs(2), srv.cmd_rx.recv())
            .await
            .unwrap()
            .unwrap();
        match cmd {
            EngineCommand::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                assert_eq!(model, "test-model");
                assert_eq!(num_ctx, 32768);
                assert_eq!(max_tool_output_size, 4096);
            }
            other => panic!("expected SwitchModel, got {other:?}"),
        }

        // EngineEvent broadcast reaches connected client
        srv.ev_tx
            .send(EngineEvent::StreamChunk("hello world".into()))
            .unwrap();
        let ev_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let TungMessage::Text(ev_text) = ev_msg else {
            panic!("expected stream chunk");
        };
        assert!(ev_text.contains("\"type\":\"stream_chunk\""));
        assert!(ev_text.contains("hello world"));

        // Disconnect client while engine is idle -> writer must exit & receiver_count must drop to 0
        ws.close(None).await.unwrap();
        drop(ws);

        let cleaned = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if srv.event_broadcast.receiver_count() == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(
            cleaned.is_ok(),
            "WebSocket disconnect leaked broadcast receiver (count={})",
            srv.event_broadcast.receiver_count()
        );

        let _ = srv.shutdown_tx.send(true);
        let _ = srv.server_handle.await;
        drop(srv.ev_tx);
        let _ = srv.broadcaster_handle.await;
    }

    #[tokio::test]
    async fn shutdown_signal_unblocks_active_ws_and_closes_cmd_channel() {
        let mut srv = spawn_test_server(Config::default(), "test-model").await;

        // Open a WebSocket client and keep it connected (simulating an open browser tab).
        let (_ws, _) = connect_async(format!("ws://{}/ws?token={}", srv.addr, srv.token))
            .await
            .unwrap();
        // Wait until the server registers the WS receiver.
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if srv.event_broadcast.receiver_count() == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        // Trigger server shutdown (equivalent to Ctrl+C).
        let _ = srv.shutdown_tx.send(true);

        // Both server and engine command channel must close promptly without deadlocking.
        tokio::time::timeout(Duration::from_secs(2), srv.server_handle)
            .await
            .expect("server hung on shutdown with active WS client")
            .unwrap();

        let next_cmd = tokio::time::timeout(Duration::from_secs(2), srv.cmd_rx.recv())
            .await
            .expect("cmd_rx did not close after shutdown — circular deadlock!");
        assert!(next_cmd.is_none());

        drop(srv.ev_tx);
        tokio::time::timeout(Duration::from_secs(2), srv.broadcaster_handle)
            .await
            .expect("broadcaster hung on shutdown")
            .unwrap();
    }

    /*
    #[test]
    fn web_state_snapshot_caches_and_replays_background_tasks() {
        use crate::engine::BackgroundTaskSnapshot;

        let mut snap = WebStateSnapshot::new(Config::default(), "test-model".into());
        assert!(
            !snap
                .initial_events()
                .iter()
                .any(|e| matches!(e, WireEvent::BackgroundTasksUpdated { .. }))
        );

        let ev = EngineEvent::BackgroundTasksUpdated(vec![BackgroundTaskSnapshot {
            id: "bg-1".into(),
            session_id: "sess-1".into(),
            tool_name: "image_gen:txt2img".into(),
            label: "txt2img [a cabin]".into(),
            status: "sampling... 10s elapsed".into(),
            elapsed_secs: 10,
        }]);
        let wire = WireEvent::from(ev.clone());
        snap.apply_engine_event(&ev, &wire);

        let replayed = snap.initial_events();
        let bg = replayed.iter().find_map(|e| match e {
            WireEvent::BackgroundTasksUpdated { tasks } => Some(tasks),
            _ => None,
        });
        let tasks = bg.expect("expected cached BackgroundTasksUpdated in initial_events");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].id, "bg-1");
        assert_eq!(tasks[0].status, "sampling... 10s elapsed");

        // Clearing tasks updates the cached snapshot to empty.
        let empty_ev = EngineEvent::BackgroundTasksUpdated(Vec::new());
        let empty_wire = WireEvent::from(empty_ev.clone());
        snap.apply_engine_event(&empty_ev, &empty_wire);
        let replayed2 = snap.initial_events();
        let tasks2 = replayed2
            .iter()
            .find_map(|e| match e {
                WireEvent::BackgroundTasksUpdated { tasks } => Some(tasks),
                _ => None,
            })
            .expect("expected empty BackgroundTasksUpdated");
        assert!(tasks2.is_empty());
    }
    */
}
