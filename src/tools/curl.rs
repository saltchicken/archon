use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::http::{SsrfPolicy, build_pinned_client, validate_public_url},
};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{Client, Method, Url};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write;
use std::time::{Duration, Instant};

const DEFAULT_TIMEOUT_SECS: u64 = 20;
const MAX_REDIRECTS: usize = 5;
const BINARY_SNIFF_LEN: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpMethod {
    Get,
    Post,
    Put,
    Patch,
    Delete,
    Head,
    Options,
}

impl HttpMethod {
    const ALL: &'static [(&'static str, Self)] = &[
        ("get", Self::Get),
        ("post", Self::Post),
        ("put", Self::Put),
        ("patch", Self::Patch),
        ("delete", Self::Delete),
        ("head", Self::Head),
        ("options", Self::Options),
    ];

    /// Parse a method name case-insensitively (accepts a few common aliases).
    fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        let norm = if norm == "del" {
            "delete"
        } else {
            norm.as_str()
        };
        Self::ALL
            .iter()
            .find(|(name, _)| *name == norm)
            .map(|(_, m)| *m)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CurlArgs {
    /// The full HTTP or HTTPS URL to request, including any query string (e.g. `https://api.example.com/v1/items?limit=10`).
    url: String,
    /// HTTP method. One of: `get`, `post`, `put`, `patch`, `delete`, `head`, `options` (case-insensitive).
    /// Defaults to `get`, or `post` when a `body`/`json` payload is provided.
    #[serde(default)]
    method: Option<String>,
    /// Request headers as `Name: value` strings (e.g. `["Content-Type: application/json", "Authorization: Bearer <token>"]`).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_string_list"
    )]
    headers: Vec<String>,
    /// Raw request body string. Pair it with an appropriate `Content-Type` header. Mutually exclusive with `json`.
    #[serde(default)]
    body: Option<String>,
    /// JSON object/array to send as the request body (auto-sets `Content-Type: application/json`). Mutually exclusive with `body`.
    #[serde(default)]
    json: Option<Value>,
    /// Request only the response headers (like `curl -I`); forces the `HEAD` method and omits the body.
    #[serde(default)]
    head: bool,
    /// Include the response headers in the output (default: true).
    #[serde(default = "default_show_headers")]
    show_headers: bool,
    /// Maximum seconds to wait for the whole request (default: 20).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    timeout_secs: Option<u64>,
}

fn default_show_headers() -> bool {
    true
}

pub struct Tool;

fn resolve_method(args: &CurlArgs) -> Result<HttpMethod> {
    if args.head {
        return Ok(HttpMethod::Head);
    }
    if let Some(raw) = args
        .method
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return HttpMethod::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid `method` '{raw}'. Expected one of: get, post, put, patch, delete, head, options."
            )
        });
    }
    Ok(if args.body.is_some() || args.json.is_some() {
        HttpMethod::Post
    } else {
        HttpMethod::Get
    })
}

fn build_request(
    client: &Client,
    url: &Url,
    method: HttpMethod,
    args: &CurlArgs,
) -> reqwest::RequestBuilder {
    let mut req = match method {
        HttpMethod::Get => client.get(url.clone()),
        HttpMethod::Post => client.post(url.clone()),
        HttpMethod::Put => client.put(url.clone()),
        HttpMethod::Patch => client.patch(url.clone()),
        HttpMethod::Delete => client.delete(url.clone()),
        HttpMethod::Head => client.head(url.clone()),
        HttpMethod::Options => client.request(Method::OPTIONS, url.clone()),
    };

    let mut content_type_set = false;
    for h in &args.headers {
        if let Some((name, value)) = h.split_once(':') {
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            if name.eq_ignore_ascii_case("content-type") {
                content_type_set = true;
            }
            req = req.header(name, value.trim());
        }
    }

    // A HEAD request must not carry a body (see the `head` field: "omits the
    // body"), so only attach a payload for non-HEAD methods. This also keeps
    // `head=true` from contradicting any `body`/`json` the caller passed in.
    if !matches!(method, HttpMethod::Head) {
        if let Some(json) = &args.json {
            if !content_type_set {
                req = req.header(reqwest::header::CONTENT_TYPE, "application/json");
            }
            req = req.body(serde_json::to_string(json).unwrap_or_else(|_| "{}".into()));
        } else if let Some(body) = &args.body {
            req = req.body(body.clone());
        }
    }

    req
}

fn mime_essence(content_type: &str) -> &str {
    content_type
        .split(';')
        .next()
        .unwrap_or(content_type)
        .trim()
}

/// Returns `true` when `content_type` declares a known binary media type whose
/// raw bytes would pollute chat context with garbled UTF-8 replacement chars.
fn is_binary_content_type(content_type: &str) -> bool {
    let mime = mime_essence(content_type).to_ascii_lowercase();
    if mime.is_empty() || mime == "unknown" {
        return false;
    }
    if mime == "image/svg+xml" {
        return false;
    }
    if ["image/", "audio/", "video/", "font/"]
        .iter()
        .any(|prefix| mime.starts_with(prefix))
    {
        return true;
    }
    matches!(
        mime.as_str(),
        "application/octet-stream"
            | "application/pdf"
            | "application/zip"
            | "application/gzip"
            | "application/x-gzip"
            | "application/x-tar"
            | "application/x-bzip2"
            | "application/x-xz"
            | "application/zstd"
            | "application/x-7z-compressed"
            | "application/vnd.rar"
            | "application/wasm"
            | "application/protobuf"
            | "application/x-protobuf"
            | "application/grpc"
            | "application/msgpack"
            | "application/cbor"
    )
}

/// Content-based fallback binary detector for responses with missing or
/// misleading `Content-Type` headers (e.g. a PNG served as `text/plain`).
fn looks_like_binary(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let sample = &bytes[..bytes.len().min(BINARY_SNIFF_LEN)];
    if sample.contains(&0) {
        return true;
    }

    let mut invalid_utf8_bytes = 0usize;
    let mut control_bytes = 0usize;
    for chunk in sample.utf8_chunks() {
        for &b in chunk.valid().as_bytes() {
            if matches!(b, 0x00..=0x07 | 0x0E..=0x1A | 0x1C..=0x1F | 0x7F) {
                control_bytes += 1;
            }
        }
        let inv = chunk.invalid();
        if !inv.is_empty() {
            // Ignore up to 3 trailing bytes of a multi-byte UTF-8 character
            // split at the BINARY_SNIFF_LEN boundary.
            let at_sample_end = sample.len() < bytes.len()
                && inv.as_ptr() as usize + inv.len() == sample.as_ptr() as usize + sample.len();
            if !(at_sample_end && inv.len() <= 3) {
                invalid_utf8_bytes += inv.len();
            }
        }
    }

    (invalid_utf8_bytes + control_bytes).saturating_mul(10) > sample.len()
}

fn format_binary_notice(
    content_type: &str,
    content_length: Option<u64>,
    observed_bytes: Option<(usize, bool)>,
    sniffed: bool,
) -> String {
    let mime = mime_essence(content_type);
    let size_part = if let Some(len) = content_length {
        format!("{len} bytes")
    } else if let Some((n, truncated)) = observed_bytes {
        if truncated {
            format!("at least {n} bytes")
        } else {
            format!("{n} bytes")
        }
    } else {
        "unknown size".to_string()
    };

    if sniffed {
        format!("[binary body omitted: detected binary payload ({mime}), {size_part}]")
    } else {
        format!("[binary body omitted: {mime}, {size_part}]")
    }
}

async fn read_capped_body(resp: reqwest::Response, cap: usize) -> Result<(Vec<u8>, bool)> {
    let mut body_bytes = Vec::new();
    let mut truncated = false;
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.context("Error reading HTTP response stream")?;
        if chunk.is_empty() {
            continue;
        }
        let remaining = cap.saturating_sub(body_bytes.len());
        if remaining == 0 {
            truncated = true;
            break;
        }
        let take = chunk.len().min(remaining);
        body_bytes.extend_from_slice(&chunk[..take]);
        if take < chunk.len() {
            truncated = true;
            break;
        }
    }
    Ok((body_bytes, truncated))
}

fn maybe_pretty_json(content_type: &str, body: &str) -> String {
    let looks_json =
        content_type.contains("json") || body.starts_with('{') || body.starts_with('[');
    if !looks_json {
        return body.to_string();
    }
    serde_json::from_str::<Value>(body)
        .and_then(|v| serde_json::to_string_pretty(&v))
        .unwrap_or_else(|_| body.to_string())
}

impl ToolMeta for Tool {
    const NAME: &'static str = "curl";
    const DESCRIPTION: &'static str = "General-purpose HTTP/HTTPS client (like `curl`): send a request with a custom method, headers, and a body (raw string or JSON) and return the status line, headers, and body. Only public URLs are allowed (same SSRF protections as `fetch_url`). Prefer `fetch_url` when you want an HTML page converted to readable text.";
    const PARAM_HINT: &'static str = "<url> [method] [body] [headers={...}]";
    const SHORT_SUMMARY: &'static str = "Send custom HTTP/HTTPS requests (method, headers, raw/JSON body) and inspect status, headers, and body.";
    type Args = CurlArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["url", "method", "body", "json"]
    }

    fn header_label(args: &Value) -> Option<String> {
        let url = args.get("url").and_then(Value::as_str).unwrap_or("").trim();
        if url.is_empty() {
            return None;
        }
        let method = args
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let method = if method.is_empty() {
            "GET"
        } else {
            method.as_str()
        };
        Some(format!("{method} {url}"))
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if args.body.is_some() && args.json.is_some() {
            bail!("Provide either `body` or `json`, not both.");
        }

        let url_arg = args.url.trim().to_string();
        if url_arg.is_empty() {
            bail!("A non-empty `url` is required.");
        }

        let method = resolve_method(&args)?;
        let has_body_payload =
            !matches!(method, HttpMethod::Head) && (args.body.is_some() || args.json.is_some());
        // Only follow redirects for requests that won't replay a body (curl-like:
        // don't replay a POST/PUT/PATCH body). HEAD never carries a body here.
        let follow_redirects = !has_body_payload;
        let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS).max(1);

        let mut target_url =
            Url::parse(&url_arg).with_context(|| format!("Invalid URL: '{url_arg}'"))?;

        let start = Instant::now();
        let mut resp = None;
        for hop in 0..=MAX_REDIRECTS {
            let policy = SsrfPolicy::from_config(
                ctx.config.app.http_allow_private,
                &ctx.config.app.http_allowed_cidrs,
            );
            let addrs = validate_public_url(&target_url, &policy).await?;
            let client = build_pinned_client(&target_url, &addrs)?;

            let req = build_request(&client, &target_url, method, &args)
                .timeout(Duration::from_secs(timeout_secs));
            let r = req
                .send()
                .await
                .with_context(|| format!("HTTP request failed for '{target_url}'"))?;

            if r.status().is_redirection() && follow_redirects {
                if hop == MAX_REDIRECTS {
                    bail!("Exceeded maximum redirect limit ({MAX_REDIRECTS})");
                }
                let loc = r
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .context("Redirect response missing Location header")?
                    .to_str()
                    .context("Invalid non-ASCII Location redirect header")?;
                target_url = target_url
                    .join(loc)
                    .with_context(|| format!("Failed to resolve redirect URL '{loc}'"))?;
                continue;
            }

            resp = Some(r);
            break;
        }

        let resp = resp.context("Failed to obtain HTTP response")?;
        let elapsed = start.elapsed();

        let status = resp.status();
        let content_length = resp.content_length();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("unknown")
            .to_string();

        let mut out = String::new();
        let _ = writeln!(
            out,
            "> {} {}  ({:.2}s)",
            method.as_str(),
            target_url,
            elapsed.as_secs_f64()
        );
        let _ = writeln!(out, "HTTP {status}");
        out.push('\n');

        if args.show_headers {
            out.push_str("Headers:\n");
            for (name, value) in resp.headers() {
                let _ = writeln!(
                    out,
                    "  {}: {}",
                    name.as_str(),
                    value.to_str().unwrap_or("<binary>")
                );
            }
            out.push('\n');
        }

        if !matches!(method, HttpMethod::Head) {
            out.push_str("Body:\n");
            if is_binary_content_type(&content_type) {
                let notice = format_binary_notice(&content_type, content_length, None, false);
                let _ = writeln!(out, "  {notice}");
            } else {
                let (body_bytes, stream_truncated) =
                    read_capped_body(resp, ctx.max_output_size.max(1)).await?;
                if looks_like_binary(&body_bytes) {
                    let notice = format_binary_notice(
                        &content_type,
                        content_length,
                        Some((body_bytes.len(), stream_truncated)),
                        true,
                    );
                    let _ = writeln!(out, "  {notice}");
                } else {
                    let body = String::from_utf8_lossy(&body_bytes);
                    let trimmed = body.trim();
                    if trimmed.is_empty() {
                        out.push_str("  (empty)\n");
                    } else {
                        let formatted = maybe_pretty_json(&content_type, trimmed);
                        for line in formatted.lines() {
                            let _ = writeln!(out, "  {line}");
                        }
                    }
                }
            }
        }

        Ok(out.trim_end().to_string())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::SessionToolState;
    use axum::{Router, http::header, routing::get};

    #[test]
    fn binary_content_type_detection_covers_media_and_allows_text_and_svg() {
        assert!(is_binary_content_type("image/png"));
        assert!(is_binary_content_type("IMAGE/JPEG; charset=binary"));
        assert!(is_binary_content_type("audio/mpeg"));
        assert!(is_binary_content_type("video/mp4"));
        assert!(is_binary_content_type("font/woff2"));
        assert!(is_binary_content_type("application/octet-stream"));
        assert!(is_binary_content_type("application/pdf"));
        assert!(is_binary_content_type("application/zip"));

        assert!(!is_binary_content_type("image/svg+xml"));
        assert!(!is_binary_content_type("text/plain; charset=utf-8"));
        assert!(!is_binary_content_type("application/json"));
        assert!(!is_binary_content_type("text/html"));
        assert!(!is_binary_content_type("unknown"));
    }

    #[test]
    fn binary_payload_sniffer_flags_png_and_allows_multibyte_utf8() {
        // Real PNG header + null bytes.
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x04\x00";
        assert!(looks_like_binary(png));

        // High-bit garbage without NUL bytes.
        let garbage = vec![0xFFu8; 64];
        assert!(looks_like_binary(&garbage));

        // Normal UTF-8 with CJK, emoji, and ANSI escapes.
        let utf8 = "Hello 世界 🚀 \x1b[32mgreen\x1b[0m\n\tindented\r\n";
        assert!(!looks_like_binary(utf8.as_bytes()));

        // Multi-byte UTF-8 character split across the BINARY_SNIFF_LEN boundary.
        let mut long_utf8 = "a".repeat(BINARY_SNIFF_LEN - 1);
        long_utf8.push('🦀');
        long_utf8.push_str("tail");
        assert!(!looks_like_binary(long_utf8.as_bytes()));
    }

    fn make_private_ctx(max_output_size: usize) -> ToolContext {
        let mut config = Config::default();
        config.app.http_allow_private = true;
        ToolContext {
            root: std::env::temp_dir(),
            max_output_size,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config,
            attachments: None,
            bg_tasks: None,
        }
    }

    async fn spawn_test_server(app: Router) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        addr
    }

    #[tokio::test]
    async fn curl_omits_binary_image_png_body_and_preserves_headers() {
        let png_bytes: Vec<u8> = [
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".as_slice(),
            &vec![0xABu8; 4096],
        ]
        .concat();
        let expected_len = png_bytes.len();
        let app = Router::new().route(
            "/img.png",
            get(move || {
                let body = png_bytes.clone();
                async move { ([(header::CONTENT_TYPE, "image/png")], body) }
            }),
        );
        let addr = spawn_test_server(app).await;

        let args: CurlArgs = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}/img.png")
        }))
        .unwrap();
        let out = Tool::execute(args, &make_private_ctx(131_072))
            .await
            .unwrap();

        assert!(out.contains("HTTP 200 OK"), "output: {out}");
        assert!(out.contains("content-type: image/png"), "output: {out}");
        assert!(
            out.contains(&format!(
                "[binary body omitted: image/png, {expected_len} bytes]"
            )),
            "output: {out}"
        );
        assert!(!out.contains("IHDR"), "must not inline PNG bytes");
    }

    #[tokio::test]
    async fn curl_omits_mislabeled_binary_served_as_text_plain() {
        let png_bytes: Vec<u8> = [
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".as_slice(),
            &vec![0xCDu8; 1024],
        ]
        .concat();
        let expected_len = png_bytes.len();
        let app = Router::new().route(
            "/sneaky",
            get(move || {
                let body = png_bytes.clone();
                async move { ([(header::CONTENT_TYPE, "text/plain")], body) }
            }),
        );
        let addr = spawn_test_server(app).await;

        let args: CurlArgs = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}/sneaky")
        }))
        .unwrap();
        let out = Tool::execute(args, &make_private_ctx(131_072))
            .await
            .unwrap();

        assert!(
            out.contains(&format!(
                "[binary body omitted: detected binary payload (text/plain), {expected_len} bytes]"
            )),
            "output: {out}"
        );
        assert!(!out.contains("IHDR"), "must not inline PNG bytes");
    }

    #[tokio::test]
    async fn curl_preserves_svg_and_json_text_responses() {
        let app = Router::new()
            .route(
                "/icon.svg",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "image/svg+xml")],
                        "<svg><circle r=\"5\"/></svg>",
                    )
                }),
            )
            .route(
                "/api.json",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/json")],
                        r#"{"ok":true}"#,
                    )
                }),
            );
        let addr = spawn_test_server(app).await;

        let svg_args: CurlArgs = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}/icon.svg")
        }))
        .unwrap();
        let svg_out = Tool::execute(svg_args, &make_private_ctx(131_072))
            .await
            .unwrap();
        assert!(svg_out.contains("<svg><circle r=\"5\"/></svg>"));

        let json_args: CurlArgs = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}/api.json")
        }))
        .unwrap();
        let json_out = Tool::execute(json_args, &make_private_ctx(131_072))
            .await
            .unwrap();
        assert!(json_out.contains("\"ok\": true"));
    }
}
