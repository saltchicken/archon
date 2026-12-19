/// Inject transcribed text into Archon via its TCP IPC listener.
///
/// Protocol: connect to `host:port`, send a single-line JSON:
///   {"text":"...","submit":true|false}
/// Archon replies with `"ok"` or `"error: <reason>"`.

use anyhow::{Context, Result};
use serde_json::json;
use tokio::net::TcpStream;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Send a transcript to Archon's IPC listener.
pub async fn send_to_archon(
    host: &str,
    port: u16,
    text: &str,
    submit: bool,
) -> Result<()> {
    let addr = format!("{}:{}", host, port);
    let mut stream = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("Failed to connect to Archon at {}", addr))?;

    let payload = json!({ "text": text, "submit": submit }).to_string() + "\n";
    stream
        .write_all(payload.as_bytes())
        .await
        .context("Failed to write to Archon IPC")?;

    // Read response (up to 256 bytes)
    let mut buf = [0u8; 256];
    let n = stream.read(&mut buf).await.context("Failed to read Archon response")?;
    let response = String::from_utf8_lossy(&buf[..n]).trim().to_string();

    if response.starts_with("ok") {
        tracing::debug!("Archon accepted injection");
        Ok(())
    } else {
        anyhow::bail!("Archon rejected: {}", response)
    }
}
