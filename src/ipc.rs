//! Local inter-process communication for injecting text into a running Archon
//! instance.
//!
//! When enabled (via `ipc.enabled = true` in config or the `--listen` flag),
//! the TUI binds a **local-only Unix domain socket** and accepts short-lived
//! connections from external tools. Each connection sends a single
//! newline-delimited JSON message of the form:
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
//! Security model: the socket lives under `$XDG_RUNTIME_DIR/archon` (or the
//! system temp dir) with `0600` permissions, so only the owning user can
//! connect. Because injected text goes through the normal prompt pipeline, an
//! enabled listener trusts local input — keep it opt-in.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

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

/// Base directory for Archon's IPC sockets.
///
/// Prefers `$XDG_RUNTIME_DIR/archon` (a per-user, session-scoped, private
/// location); falls back to the system temp dir when unset.
pub fn runtime_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("archon");
    }
    std::env::temp_dir().join("archon")
}

/// Per-instance socket path, named by PID so multiple Archon instances can run
/// side by side without clobbering each other's socket.
pub fn instance_socket_path(pid: u32) -> PathBuf {
    runtime_dir().join(format!("archon-{pid}.sock"))
}

/// The "latest running instance" pointer — a symlink to the most recently
/// started per-PID socket. `archon send` connects here by default.
pub fn latest_socket_path() -> PathBuf {
    runtime_dir().join("latest.sock")
}

/// Binds the per-instance Unix socket, restricts it to the owning user, and
/// updates the `latest.sock` pointer so clients can find this instance.
///
/// Returns the bound [`UnixListener`] and the concrete socket path.
pub async fn bind_listener() -> Result<(UnixListener, PathBuf)> {
    let dir = runtime_dir();
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("Failed to create IPC directory '{}'", dir.display()))?;

    let sock_path = instance_socket_path(std::process::id());
    // Remove a stale socket left behind by a crashed/killed instance.
    if sock_path.exists() {
        std::fs::remove_file(&sock_path)
            .with_context(|| format!("Failed to remove stale socket '{}'", sock_path.display()))?;
    }

    let listener = UnixListener::bind(&sock_path).with_context(|| {
        format!(
            "Failed to bind IPC socket '{}' (is another instance using it?)",
            sock_path.display()
        )
    })?;

    // Restrict the socket to the owning user (best-effort; ignored on failure).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
    }

    // Point `latest.sock` at this instance so `archon send` finds it by default.
    #[cfg(unix)]
    {
        let latest = latest_socket_path();
        let _ = std::fs::remove_file(&latest);
        let _ = std::os::unix::fs::symlink(&sock_path, &latest);
    }

    Ok((listener, sock_path))
}

/// Accepts connections and forwards parsed messages to `tx` until the channel
/// closes (i.e. the TUI has exited). Each connection is handled inline: read one
/// newline-delimited payload, enqueue it, and reply with a status line.
pub async fn serve(listener: UnixListener, tx: mpsc::UnboundedSender<InjectMessage>) {
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(s) => s,
            Err(_) => continue,
        };

        let reply = handle_connection(stream, &tx).await;
        if reply.is_channel_closed() {
            // The receiver was dropped — the TUI is gone. Stop serving.
            break;
        }
    }
}

/// Outcome of a single connection: whether the message channel had closed.
#[derive(Debug, Clone, Copy)]
enum ConnectionOutcome {
    Ok,
    ChannelClosed,
}

impl ConnectionOutcome {
    fn is_channel_closed(self) -> bool {
        matches!(self, Self::ChannelClosed)
    }
}

async fn handle_connection(
    stream: UnixStream,
    tx: &mpsc::UnboundedSender<InjectMessage>,
) -> ConnectionOutcome {
    // Read a single newline-delimited payload (with timeout to prevent stalled clients).
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let read_result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        reader.read_line(&mut line),
    )
    .await;
    if let Err(e) = read_result {
        tracing::debug!("IPC: read timeout or error: {e}");
        return ConnectionOutcome::Ok;
    }

    let msg = InjectMessage::parse(&line);
    let mut stream = reader.into_inner();

    if msg.text.is_empty() {
        let _ = stream.write_all(b"error: empty text\n").await;
        return ConnectionOutcome::Ok;
    }

    match tx.send(msg) {
        Ok(()) => {
            let _ = stream.write_all(b"ok\n").await;
            ConnectionOutcome::Ok
        }
        Err(_) => {
            let _ = stream
                .write_all(b"error: archon is not running or has exited\n")
                .await;
            ConnectionOutcome::ChannelClosed
        }
    }
}

/// Client side: connect to a running Archon instance and inject a message.
///
/// `socket` overrides the default [`latest_socket_path`] (use it to target a
/// specific instance). Returns the status line reported by the server.
pub async fn send_to_archon(text: &str, submit: bool, socket: Option<&Path>) -> Result<String> {
    let sock_path = match socket {
        Some(p) => p.to_path_buf(),
        None => latest_socket_path(),
    };

    if !sock_path.exists() {
        bail!(
            "No running Archon instance found at '{}'.\n\
             Start Archon with `--listen` (or set `ipc.enabled = true`) first.",
            sock_path.display()
        );
    }

    let payload = serde_json::json!({ "text": text, "submit": submit });
    let mut stream = UnixStream::connect(&sock_path)
        .await
        .with_context(|| format!("Failed to connect to '{}'", sock_path.display()))?;

    // Send the payload (newline-terminated) and read the status reply.
    stream
        .write_all(payload.to_string().as_bytes())
        .await
        .context("Failed to write to Archon")?;
    stream
        .write_all(b"\n")
        .await
        .context("Failed to write to Archon")?;

    let mut reader = BufReader::new(stream);
    let mut reply = String::new();
    if let Err(e) = reader.read_line(&mut reply).await {
        // The server accepted the message but closed before replying — treat as ok.
        tracing::debug!("IPC: no status reply from server: {e}");
        return Ok("ok".to_string());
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
    fn socket_paths_are_under_runtime_dir_and_unique_per_pid() {
        let a = instance_socket_path(1234);
        let b = instance_socket_path(5678);
        assert!(a.starts_with(runtime_dir()), "{a:?}");
        assert!(a.ends_with("archon-1234.sock"), "{a:?}");
        assert_ne!(a, b);
        assert_eq!(latest_socket_path().file_name().unwrap(), "latest.sock");
    }
}
