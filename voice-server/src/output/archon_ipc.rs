//! Async client for injecting transcribed text into a running Archon instance
//! via its loopback TCP IPC listener.
//!
//! Wire protocol:
//! - Client sends one newline-terminated JSON object: `{"text":"...","submit":true|false}\n`
//! - Archon replies with one line: `"ok"` or `"error: <reason>"`.

use anyhow::{Context, Result, bail};
use serde_json::json;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REPLY_BYTES: u64 = 1024;

/// Normalizes a configured host string by trimming whitespace and stripping
/// optional IPv6 brackets (e.g. `"[::1]"` -> `"::1"`).
pub fn normalize_host(host: &str) -> &str {
    let trimmed = host.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
}

/// Formats `host` and `port` for display and TCP connect, bracketing IPv6 literals.
pub fn format_host_port(host: &str, port: u16) -> String {
    let host = normalize_host(host);
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Quick TCP connect probe verifying that an Archon IPC listener is reachable
/// before paying for model load, mic capture, or inference.
pub async fn check_archon_reachable(host: &str, port: u16) -> Result<()> {
    let addr = format_host_port(host, port);
    match tokio::time::timeout(PROBE_TIMEOUT, TcpStream::connect(&addr)).await {
        Ok(Ok(_stream)) => Ok(()),
        Ok(Err(e)) => bail!(
            "No running Archon instance found at '{addr}' ({e}).\n\
             Start Archon with `--listen` (or set `ipc.enabled = true`) first."
        ),
        Err(_) => bail!(
            "Timed out connecting to Archon IPC at '{addr}'.\n\
             Start Archon with `--listen` (or set `ipc.enabled = true`) first."
        ),
    }
}

/// Connects to Archon's IPC listener and injects `text`.
///
/// Returns Archon's trimmed reply (e.g. `"ok"`) on success.
pub async fn send_to_archon(host: &str, port: u16, text: &str, submit: bool) -> Result<String> {
    let addr = format_host_port(host, port);

    let mut stream = tokio::time::timeout(IO_TIMEOUT, TcpStream::connect(&addr))
        .await
        .with_context(|| format!("Timed out connecting to Archon IPC at '{addr}'"))?
        .with_context(|| {
            format!(
                "No running Archon instance found at '{addr}'. \
                 Start Archon with `--listen` (or set `ipc.enabled = true`) first."
            )
        })?;

    let mut wire = json!({ "text": text, "submit": submit }).to_string();
    wire.push('\n');

    tokio::time::timeout(IO_TIMEOUT, stream.write_all(wire.as_bytes()))
        .await
        .with_context(|| format!("Timed out writing to Archon IPC at '{addr}'"))?
        .with_context(|| format!("Failed to write to Archon IPC at '{addr}'"))?;

    let mut reader = BufReader::new(stream.take(MAX_REPLY_BYTES));
    let mut reply = String::new();
    let n = tokio::time::timeout(IO_TIMEOUT, reader.read_line(&mut reply))
        .await
        .with_context(|| format!("Timed out reading reply from Archon IPC at '{addr}'"))?
        .with_context(|| format!("Failed to read reply from Archon IPC at '{addr}'"))?;

    if n == 0 {
        bail!("Archon at '{addr}' closed the connection without replying.");
    }

    let reply = reply.trim().to_string();
    if reply.starts_with("error:") {
        bail!("{reply}");
    }

    tracing::debug!("Archon IPC reply: {reply}");
    Ok(reply)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn format_host_port_handles_ipv4_ipv6_and_whitespace() {
        assert_eq!(format_host_port(" 127.0.0.1 ", 47810), "127.0.0.1:47810");
        assert_eq!(format_host_port("::1", 47810), "[::1]:47810");
        assert_eq!(format_host_port(" [::1] ", 47810), "[::1]:47810");
    }

    #[tokio::test]
    async fn check_archon_reachable_succeeds_when_listening() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept = tokio::spawn(async move {
            let _ = listener.accept().await;
        });

        assert!(check_archon_reachable("127.0.0.1", port).await.is_ok());
        accept.await.unwrap();
    }

    #[tokio::test]
    async fn send_to_archon_round_trips_ok_and_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            // Connection 1: ok
            let (sock, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(sock);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            assert!(line.contains(r#""text":"@feature hello""#), "got: {line}");
            assert!(line.contains(r#""submit":true"#), "got: {line}");
            let mut sock = reader.into_inner();
            sock.write_all(b"ok\n").await.unwrap();

            // Connection 2: error
            let (sock, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(sock);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let mut sock = reader.into_inner();
            sock.write_all(b"error: busy\n").await.unwrap();
        });

        let ok = send_to_archon("127.0.0.1", port, "@feature hello", true)
            .await
            .unwrap();
        assert_eq!(ok, "ok");

        let err = send_to_archon("127.0.0.1", port, "next", false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("busy"), "got: {err}");

        server.await.unwrap();
    }
}
