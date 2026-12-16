//! Local inter-process communication for injecting text into a running Archon
//! instance.
//!
//! When enabled (via `ipc.enabled = true` in config or the `--listen` flag),
//! the TUI binds a **loopback-only TCP listener** (`127.0.0.1:47810` by
//! default) and accepts short-lived connections from external tools. Each
//! connection sends a single newline-delimited JSON message of the form:
//!
//! ```json
//! { "text": "hello world", "submit": false }
//! ```
//!
//! The server replies with a single status line (`ok` or `error: ...`).
//!
//! Typical producers:
//! - `archon send [--submit] [text...]` (or piped stdin) — see [`send_to_archon`].
//! - A voice-to-text bridge that transcribes an utterance and forwards it.
//! - A window-manager hotkey / shell function.
//!
//! Security model: the listener enforces loopback-only addresses (`127.0.0.1`,
//! `::1`, `localhost`), so only processes on the local host (or a network
//! namespace that shares loopback) can connect. Because injected text goes
//! through the normal prompt pipeline, an enabled listener trusts local input —
//! keep it opt-in. There is exactly one listening instance at a time: the port
//! is bound atomically before the TUI starts, and a second instance is refused
//! (using [`probe_running`] to identify the running PID).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc};

/// Default loopback host the IPC listener binds to and clients connect to.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default port for the IPC listener. Kept in the high range to reduce the
/// chance of colliding with well-known services; override via `ipc.port`.
pub const DEFAULT_PORT: u16 = 47810;

/// Handshake token a starting instance sends to detect an already-running
/// listener and learn its PID (see [`probe_running`]).
const PING_TOKEN: &str = "__ARCHON_PING__";

/// Maximum accepted line length on the IPC listener (1 MiB) so a misbehaving
/// local client cannot trigger unbounded memory growth.
const MAX_IPC_LINE_BYTES: u64 = 1024 * 1024;

/// Maximum status reply length read by clients or health probes.
const MAX_REPLY_BYTES: u64 = 1024;

/// Maximum concurrent in-flight IPC client handlers.
const MAX_CONCURRENT_CONNECTIONS: usize = 16;

/// Per-operation I/O timeout for server handlers and `archon send`.
const IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Bounded timeout for [`probe_running`] connect/write/read steps.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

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
pub fn format_host_port(host: &str, port: u16) -> String {
    let host = normalize_host(host);
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// A message injected from an external client into the prompt box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectMessage {
    /// The text to insert into (or submit as) the prompt box.
    pub text: String,
    /// When `true`, submit immediately if the TUI is idle; otherwise stage the
    /// text in the prompt box for review.
    #[serde(default)]
    pub submit: bool,
}

impl InjectMessage {
    /// Parses a raw wire payload. Prefers JSON with a `text` field; falls back
    /// to treating the whole body as plain text (with `submit = false`) so that
    /// simple tools like `echo "hi" | archon send` work without JSON.
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(text) = value.get("text").and_then(serde_json::Value::as_str)
        {
            let submit = value
                .get("submit")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            return Self {
                text: text.to_string(),
                submit,
            };
        }
        Self {
            text: trimmed.to_string(),
            submit: false,
        }
    }
}

/// Binds the loopback-only TCP listener on `host:port`.
///
/// Rejects empty or non-loopback hosts so an unauthenticated prompt-injection
/// listener can never be accidentally exposed on the network. Returns the bound
/// [`TcpListener`] and its concrete local address.
pub async fn bind_listener(host: &str, port: u16) -> Result<(TcpListener, SocketAddr)> {
    let host = normalize_host(host);
    if host.is_empty() {
        bail!("IPC host cannot be empty (use 127.0.0.1, ::1, or localhost).");
    }

    let display_addr = format_host_port(host, port);
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .with_context(|| format!("Failed to resolve IPC host '{display_addr}'"))?
        .collect();
    if addrs.is_empty() {
        bail!("IPC host '{host}' did not resolve to any address.");
    }
    if !addrs.iter().all(|a| a.ip().is_loopback()) {
        bail!(
            "Refusing to bind unauthenticated IPC listener on non-loopback host '{host}'. \
             Use 127.0.0.1, ::1, or localhost."
        );
    }

    // Pick a single deterministic loopback address (preferring IPv4 when a
    // hostname like `localhost` resolves to both IPv4 and IPv6) so a second
    // instance cannot silently fall back to the other address family.
    let target = addrs
        .iter()
        .find(|a| a.is_ipv4())
        .copied()
        .unwrap_or(addrs[0]);

    let listener = TcpListener::bind(target).await.with_context(|| {
        format!(
            "Failed to bind IPC listener on '{target}' (is another Archon or program \
             already using this port?)"
        )
    })?;
    let addr = listener
        .local_addr()
        .context("Failed to read the bound IPC address")?;
    Ok((listener, addr))
}

/// Accepts connections and forwards parsed messages to `tx` until `tx`'s
/// receiver is dropped (i.e. the TUI has exited). Each connection is handled
/// concurrently up to [`MAX_CONCURRENT_CONNECTIONS`] so a stalled client cannot
/// block `archon send` or [`probe_running`].
pub async fn serve(listener: TcpListener, tx: mpsc::UnboundedSender<InjectMessage>) {
    let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_CONNECTIONS));
    loop {
        tokio::select! {
            biased;
            () = tx.closed() => break,
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::debug!("IPC: accept error: {e}");
                        continue;
                    }
                };
                tracing::debug!("IPC: connection from {peer}");

                let Ok(permit) = Arc::clone(&sem).try_acquire_owned() else {
                    tracing::debug!("IPC: concurrent connection cap reached; dropping {peer}");
                    continue;
                };
                let tx = tx.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    handle_connection(stream, &tx).await;
                });
            }
        }
    }
}

async fn write_reply(write_half: &mut tokio::net::tcp::WriteHalf<'_>, bytes: &[u8]) {
    let _ = tokio::time::timeout(IO_TIMEOUT, write_half.write_all(bytes)).await;
}

async fn handle_connection(mut stream: TcpStream, tx: &mpsc::UnboundedSender<InjectMessage>) {
    let (read_half, mut write_half) = stream.split();
    // Read one newline-delimited payload with both a size cap and a timeout.
    let mut reader = BufReader::new(read_half.take(MAX_IPC_LINE_BYTES + 1));
    let mut line = String::new();
    match tokio::time::timeout(IO_TIMEOUT, reader.read_line(&mut line)).await {
        Ok(Ok(0)) => return,
        Ok(Ok(n)) if (n as u64) > MAX_IPC_LINE_BYTES => {
            write_reply(&mut write_half, b"error: payload too large\n").await;
            return;
        }
        Ok(Ok(_)) => {}
        Ok(Err(e)) => {
            tracing::debug!("IPC: read error: {e}");
            return;
        }
        Err(_) => {
            tracing::debug!("IPC: read timeout");
            return;
        }
    }

    // Single-listener health probe: a starting instance sends the PING token to
    // discover that we are already holding the port and learn our PID.
    if line.trim() == PING_TOKEN {
        let reply = format!("archon {}\n", std::process::id());
        write_reply(&mut write_half, reply.as_bytes()).await;
        return;
    }

    let msg = InjectMessage::parse(&line);
    if msg.text.is_empty() {
        write_reply(&mut write_half, b"error: empty text\n").await;
        return;
    }

    match tx.send(msg) {
        Ok(()) => {
            write_reply(&mut write_half, b"ok\n").await;
        }
        Err(_) => {
            write_reply(
                &mut write_half,
                b"error: archon is not running or has exited\n",
            )
            .await;
        }
    }
}

/// Parses a listener's PING reply (`archon <pid>`) into the PID, if present.
pub fn parse_ping_reply(line: &str) -> Option<u32> {
    let rest = line.trim().strip_prefix("archon ")?;
    rest.trim().parse::<u32>().ok()
}

/// Probes `host:port` for an already-running Archon listener.
///
/// Returns `Some(pid)` if a running Archon responds to the PING handshake, or
/// `None` if nothing (or a non-Archon service) is reachable within
/// [`PROBE_TIMEOUT`].
pub async fn probe_running(host: &str, port: u16) -> Option<u32> {
    let host = normalize_host(host);
    if host.is_empty() {
        return None;
    }

    let mut stream = tokio::time::timeout(PROBE_TIMEOUT, TcpStream::connect((host, port)))
        .await
        .ok()?
        .ok()?;
    let (read_half, mut write_half) = stream.split();

    tokio::time::timeout(
        PROBE_TIMEOUT,
        write_half.write_all(format!("{PING_TOKEN}\n").as_bytes()),
    )
    .await
    .ok()?
    .ok()?;

    let mut reader = BufReader::new(read_half.take(MAX_REPLY_BYTES));
    let mut line = String::new();
    let n = tokio::time::timeout(PROBE_TIMEOUT, reader.read_line(&mut line))
        .await
        .ok()?
        .ok()?;
    if n == 0 {
        return None;
    }

    parse_ping_reply(&line)
}

/// Client side: connect to a running Archon instance and inject a message.
///
/// `host`/`port` target the listener (defaults to `ipc.host`:`ipc.port`).
/// Returns the status line reported by the server.
pub async fn send_to_archon(text: &str, submit: bool, host: &str, port: u16) -> Result<String> {
    let host = normalize_host(host);
    if host.is_empty() {
        bail!("IPC host cannot be empty.");
    }
    let display_addr = format_host_port(host, port);

    let mut stream = tokio::time::timeout(IO_TIMEOUT, TcpStream::connect((host, port)))
        .await
        .map_err(|_| anyhow::anyhow!("Timed out connecting to Archon at '{display_addr}'."))?
        .with_context(|| {
            format!(
                "No running Archon instance found at '{display_addr}'.\n\
                 Start Archon with `--listen` (or set `ipc.enabled = true`) first."
            )
        })?;

    let (read_half, mut write_half) = stream.split();

    // Send the payload (newline-terminated) and read the status reply.
    let payload = serde_json::json!({ "text": text, "submit": submit });
    let mut wire = payload.to_string();
    wire.push('\n');
    tokio::time::timeout(IO_TIMEOUT, write_half.write_all(wire.as_bytes()))
        .await
        .map_err(|_| anyhow::anyhow!("Timed out writing to Archon at '{display_addr}'."))?
        .context("Failed to write to Archon")?;

    let mut reader = BufReader::new(read_half.take(MAX_REPLY_BYTES));
    let mut reply = String::new();
    let n = tokio::time::timeout(IO_TIMEOUT, reader.read_line(&mut reply))
        .await
        .map_err(|_| {
            anyhow::anyhow!("Timed out waiting for reply from Archon at '{display_addr}'.")
        })?
        .context("Failed to read reply from Archon")?;
    if n == 0 {
        bail!("Archon at '{display_addr}' closed the connection without replying.");
    }

    let reply = reply.trim().to_string();
    if reply.starts_with("error:") {
        bail!("{reply}");
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn parse_json_with_text_and_submit() {
        let msg = InjectMessage::parse(r#"{"text":"hello world","submit":true}"#);
        assert_eq!(msg.text, "hello world");
        assert!(msg.submit);
    }

    #[test]
    fn parse_json_defaults_submit_false() {
        let msg = InjectMessage::parse(r#"{"text":"hi"}"#);
        assert_eq!(msg.text, "hi");
        assert!(!msg.submit);
    }

    #[test]
    fn parse_escapes_newlines_in_text() {
        // Multi-line text arrives JSON-escaped; the parsed value keeps real newlines.
        let msg = InjectMessage::parse(r#"{"text":"line1\nline2","submit":false}"#);
        assert_eq!(msg.text, "line1\nline2");
    }

    #[test]
    fn parse_plain_text_fallback() {
        // Non-JSON payloads are treated as plain text with submit = false.
        let msg = InjectMessage::parse("just some spoken words");
        assert_eq!(msg.text, "just some spoken words");
        assert!(!msg.submit);
    }

    #[test]
    fn parse_trims_surrounding_whitespace() {
        let msg = InjectMessage::parse("   hello   ");
        assert_eq!(msg.text, "hello");
    }

    #[test]
    fn parse_empty_yields_empty_text() {
        let msg = InjectMessage::parse("   ");
        assert!(msg.text.is_empty());
    }

    #[test]
    fn defaults_are_loopback() {
        assert_eq!(DEFAULT_HOST, "127.0.0.1");
        assert_eq!(DEFAULT_PORT, 47810);
    }

    #[test]
    fn format_host_port_handles_ipv4_and_ipv6() {
        assert_eq!(format_host_port("127.0.0.1", 47810), "127.0.0.1:47810");
        assert_eq!(format_host_port("localhost", 47810), "localhost:47810");
        assert_eq!(format_host_port("::1", 47810), "[::1]:47810");
        assert_eq!(format_host_port(" [::1] ", 47810), "[::1]:47810");
    }

    #[test]
    fn parse_ping_reply_extracts_pid() {
        assert_eq!(parse_ping_reply("archon 12345"), Some(12345));
        assert_eq!(parse_ping_reply("  archon 999  \n"), Some(999));
        // Non-Archon, missing separator, or malformed replies yield None.
        assert_eq!(parse_ping_reply("archon12345"), None);
        assert_eq!(parse_ping_reply("archon 123 extra"), None);
        assert_eq!(parse_ping_reply("ok"), None);
        assert_eq!(parse_ping_reply(""), None);
        assert_eq!(parse_ping_reply("archon notapid"), None);
    }

    #[tokio::test]
    async fn bind_listener_rejects_non_loopback_and_empty_hosts() {
        for bad in ["0.0.0.0", "::", "192.0.2.1", "", "   "] {
            let err = bind_listener(bad, 0).await.unwrap_err();
            assert!(
                err.to_string().contains("non-loopback") || err.to_string().contains("empty"),
                "unexpected error for '{bad}': {err}"
            );
        }
    }

    #[tokio::test]
    async fn bind_serve_send_probe_and_clean_shutdown() {
        let (listener, addr) = bind_listener("127.0.0.1", 0).await.unwrap();
        assert!(addr.ip().is_loopback());

        // Second bind on the exact same port must fail (single-listener enforcement).
        assert!(bind_listener("127.0.0.1", addr.port()).await.is_err());

        let (tx, mut rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(serve(listener, tx));

        // probe_running detects the live listener and returns our PID.
        assert_eq!(
            probe_running("127.0.0.1", addr.port()).await,
            Some(std::process::id())
        );

        // send_to_archon round-trips both staged and auto-submit messages.
        let r1 = send_to_archon("hello world", false, "127.0.0.1", addr.port())
            .await
            .unwrap();
        assert_eq!(r1, "ok");
        assert_eq!(
            rx.recv().await,
            Some(InjectMessage {
                text: "hello world".into(),
                submit: false,
            })
        );

        let r2 = send_to_archon("run tests", true, "127.0.0.1", addr.port())
            .await
            .unwrap();
        assert_eq!(r2, "ok");
        assert_eq!(
            rx.recv().await,
            Some(InjectMessage {
                text: "run tests".into(),
                submit: true,
            })
        );

        // Dropping the receiver terminates `serve` promptly and releases the port.
        drop(rx);
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .expect("serve task did not exit after receiver drop")
            .unwrap();

        assert_eq!(probe_running("127.0.0.1", addr.port()).await, None);
    }

    #[tokio::test]
    async fn probe_running_returns_none_for_unused_port_and_non_archon_service() {
        // Reserve and immediately release an ephemeral port so it is unused.
        let tmp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let unused_port = tmp.local_addr().unwrap().port();
        drop(tmp);
        assert_eq!(probe_running("127.0.0.1", unused_port).await, None);

        // Bind a mock non-Archon TCP service that replies with HTTP instead of `archon <pid>`.
        let mock = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_port = mock.local_addr().unwrap().port();
        let mock_task = tokio::spawn(async move {
            if let Ok((mut stream, _)) = mock.accept().await {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\n").await;
            }
        });
        assert_eq!(probe_running("127.0.0.1", mock_port).await, None);
        mock_task.await.unwrap();
    }

    #[tokio::test]
    async fn stalled_client_does_not_block_probe_or_send() {
        let (listener, addr) = bind_listener("127.0.0.1", 0).await.unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(serve(listener, tx));

        // Open a client connection that sends nothing (stalls).
        let _stalled = TcpStream::connect(addr).await.unwrap();

        // Both probe_running and send_to_archon must still succeed promptly.
        assert_eq!(
            probe_running("127.0.0.1", addr.port()).await,
            Some(std::process::id())
        );
        let reply = send_to_archon("not blocked", false, "127.0.0.1", addr.port())
            .await
            .unwrap();
        assert_eq!(reply, "ok");
        assert_eq!(
            rx.recv().await,
            Some(InjectMessage {
                text: "not blocked".into(),
                submit: false,
            })
        );

        drop(rx);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn oversized_payload_is_rejected() {
        let (listener, addr) = bind_listener("127.0.0.1", 0).await.unwrap();
        let (tx, _rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(serve(listener, tx));

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let huge = vec![b'a'; (MAX_IPC_LINE_BYTES as usize) + 64];
        let _ = stream.write_all(&huge).await;
        let _ = stream.write_all(b"\n").await;

        let mut reader = BufReader::new(stream);
        let mut reply = String::new();
        reader.read_line(&mut reply).await.unwrap();
        assert!(
            reply.contains("error: payload too large"),
            "expected payload too large error, got: {reply:?}"
        );

        drop(_rx);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn ipv6_loopback_roundtrip_when_available() {
        let Ok((listener, addr)) = bind_listener("::1", 0).await else {
            // Skip cleanly on IPv4-only environments without ::1.
            return;
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let server = tokio::spawn(serve(listener, tx));

        assert_eq!(
            probe_running("::1", addr.port()).await,
            Some(std::process::id())
        );
        let reply = send_to_archon("ipv6 hello", true, "::1", addr.port())
            .await
            .unwrap();
        assert_eq!(reply, "ok");
        assert_eq!(
            rx.recv().await,
            Some(InjectMessage {
                text: "ipv6 hello".into(),
                submit: true,
            })
        );

        drop(rx);
        server.await.unwrap();
    }
}
