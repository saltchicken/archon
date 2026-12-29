//! SSRF-checked, IP-pinned HTTP client for the ZONOS3 `/v2/*` TTS API.

use super::controls::normalize_name;
use crate::config::TtsSettings;
use crate::tools::ToolContext;
use crate::tools::executor::utils::http::{SsrfPolicy, validate_public_url};
use anyhow::{Context, Result, bail};
use reqwest::{Client, Response, StatusCode, Url, redirect::Policy};
use serde_json::{Value, json};
use std::{net::IpAddr, time::Duration};

/// Fallback audio format when the server omits format headers.
pub(super) const DEFAULT_SAMPLE_RATE: u32 = 44_100;
pub(super) const DEFAULT_CHANNELS: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SpeakerInfo {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ClonedSpeaker {
    pub id: String,
    pub label: Option<String>,
    pub raw: Value,
}

pub(super) struct GenerateStream {
    pub response: Response,
    pub sample_rate: u32,
    pub channels: u16,
    pub seed: Option<String>,
    /// Populated when a requested voice label was resolved via `GET /v2/speakers`.
    pub resolved_voice: Option<(String, String)>,
}

pub(super) struct ZonosClient {
    http: Client,
    base: Url,
    request_timeout: Duration,
}

pub(super) fn normalize_server_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn parse_base_url(raw: &str) -> Result<Url> {
    let normalized = normalize_server_url(raw);
    let mut url =
        Url::parse(&normalized).with_context(|| format!("Invalid ZONOS3 server URL: '{raw}'"))?;
    if !url.path().ends_with('/') {
        let with_slash = format!("{}/", url.path().trim_end_matches('/'));
        url.set_path(&with_slash);
    }
    Ok(url)
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

fn resolve_server_raw<'a>(override_url: &'a str, settings: &'a TtsSettings) -> &'a str {
    let trimmed = override_url.trim();
    if trimmed.is_empty() {
        settings.resolved_server_url()
    } else {
        trimmed
    }
}

/// Scope `tts.allow_private = true` strictly to the configured `[tts].server_url`
/// origin so a per-call `server_url` override cannot reach arbitrary private hosts.
fn tts_ssrf_policy(ctx: &ToolContext, is_configured_origin: bool) -> SsrfPolicy {
    if ctx.config.tts.allow_private && is_configured_origin {
        SsrfPolicy::from_config(true, &[])
    } else {
        SsrfPolicy::from_config(
            ctx.config.app.http_allow_private,
            &ctx.config.app.http_allowed_cidrs,
        )
    }
}

impl ZonosClient {
    /// Validate the target URL against Archon's SSRF policy and construct an
    /// IP-pinned HTTP client suitable for both metadata requests and long-lived
    /// streaming PCM responses.
    pub(super) async fn connect(server_url: &str, ctx: &ToolContext) -> Result<Self> {
        let settings = &ctx.config.tts;
        let raw = resolve_server_raw(server_url, settings);
        let base = parse_base_url(raw)?;

        let is_configured_origin = server_url.trim().is_empty()
            || parse_base_url(settings.resolved_server_url())
                .ok()
                .is_some_and(|configured| same_origin(&base, &configured));
        let policy = tts_ssrf_policy(ctx, is_configured_origin);

        let addrs = validate_public_url(&base, &policy).await.map_err(|e| {
            anyhow::anyhow!(
                "TTS server '{base}' is not reachable: {e}. For a local or private-network \
                 ZONOS3 server, configure `server_url` and `allow_private = true` under `[tts]` \
                 (or add its CIDR to `app.http_allowed_cidrs`) in your config."
            )
        })?;

        let connect_timeout = Duration::from_secs(settings.resolved_connect_timeout_secs());
        let request_timeout = Duration::from_secs(settings.resolved_request_timeout_secs());

        // Use `connect_timeout` + `read_timeout` (not a hard total `.timeout()`)
        // so long multi-paragraph streaming PCM responses aren't cut off mid-speech.
        let mut builder = Client::builder()
            .connect_timeout(connect_timeout)
            .read_timeout(request_timeout)
            .redirect(Policy::none())
            .user_agent("archon/1.0 (+https://github.com/archon)");

        if let Some(host) = base
            .host_str()
            .filter(|h| h.trim_matches(['[', ']']).parse::<IpAddr>().is_err())
        {
            builder = builder.resolve_to_addrs(host, &addrs);
        }

        let http = builder
            .build()
            .context("Failed to build ZONOS3 HTTP client")?;
        Ok(Self {
            http,
            base,
            request_timeout,
        })
    }

    pub(super) fn base_url_display(&self) -> &str {
        self.base.as_str().trim_end_matches('/')
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        let trimmed = path.trim_start_matches('/');
        self.base
            .join(trimmed)
            .with_context(|| format!("Failed to build ZONOS3 URL for `/{trimmed}`"))
    }

    pub(super) async fn fetch_speakers(
        &self,
        session_id: Option<&str>,
    ) -> Result<Vec<SpeakerInfo>> {
        let url = self.endpoint("v2/speakers")?;
        let mut req = self.http.get(url.clone()).timeout(self.request_timeout);
        if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
            req = req.header("X-TTS-Session-ID", sid);
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("GET {url} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("GET {url} returned {status}: {text}");
        }
        let payload: Value = resp
            .json()
            .await
            .with_context(|| format!("Invalid JSON from GET {url}"))?;
        Ok(parse_speakers(&payload))
    }

    pub(super) async fn clone_speaker(
        &self,
        audio_base64: &str,
        session_id: &str,
    ) -> Result<ClonedSpeaker> {
        let sid = session_id.trim();
        if sid.is_empty() {
            bail!(
                "`tts clone` requires a non-empty `session_id` (or an active Archon session / \
                 `[tts].session_id`) for `X-TTS-Session-ID`."
            );
        }
        let url = self.endpoint("v2/speakers")?;
        let body = json!({ "speaker_audio_base64": audio_base64 });
        let resp = self
            .http
            .post(url.clone())
            .header("X-TTS-Session-ID", sid)
            .timeout(self.request_timeout)
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("POST {url} returned {status}: {text}");
        }
        let payload: Value = resp
            .json()
            .await
            .with_context(|| format!("Invalid JSON from POST {url}"))?;
        let id = payload
            .get("id")
            .or_else(|| payload.get("speaker_id"))
            .or_else(|| payload.get("speaker_embedding_id"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "POST {url} succeeded but response did not include a speaker `id`: {payload}"
                )
            })?;
        let label = payload
            .get("label")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        Ok(ClonedSpeaker {
            id,
            label,
            raw: payload,
        })
    }

    async fn send_generate(&self, body: &Value, session_id: Option<&str>) -> Result<Response> {
        let url = self.endpoint("v2/generate")?;
        let mut req = self.http.post(url.clone()).json(body);
        if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
            req = req.header("X-TTS-Session-ID", sid);
        }
        req.send()
            .await
            .with_context(|| format!("POST {url} failed"))
    }

    /// Initiate a streaming `POST /v2/generate` request, resolving voice labels
    /// via `GET /v2/speakers` if the server rejects the requested speaker ID.
    pub(super) async fn open_generate_stream(
        &self,
        body: &mut Value,
        session_id: Option<&str>,
        used_default_voice: bool,
    ) -> Result<GenerateStream> {
        let mut resp = self.send_generate(body, session_id).await?;
        let mut resolved_voice = None;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();

            // /v2/generate checks default speaker IDs first, then falls through to
            // session-cached lookup — so an unknown ID or human label (like "glow"
            // or "AmericanFemale") surfaces as a 400 mentioning X-TTS-Session-ID or
            // unknown speaker.
            if is_missing_speaker_error(status, &err_text)
                && let Some(requested) = body
                    .get("speaker_embedding_id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            {
                if let Ok(speakers) = self.fetch_speakers(session_id).await {
                    if let Some(resolved) = resolve_speaker_id(&speakers, &requested)
                        && resolved != requested
                    {
                        let resolved_owned = resolved.to_string();
                        body["speaker_embedding_id"] = Value::String(resolved_owned.clone());
                        resolved_voice = Some((requested, resolved_owned));
                        resp = self.send_generate(body, session_id).await?;
                    } else {
                        let base_display = self.base_url_display();
                        let hint = if used_default_voice {
                            format!(
                                "Default voice {requested:?} was not found on {base_display}. \
                                 Pass `voice`, `voice_clip`, or `voice_embedding` (or configure \
                                 `[tts].default_voice`)."
                            )
                        } else {
                            format!("Voice {requested:?} was not found on {base_display}.")
                        };
                        let session_note = if session_id.filter(|s| !s.is_empty()).is_none() {
                            "\n(If it is a session-cached speaker, pass `session_id`.)"
                        } else {
                            ""
                        };
                        bail!(
                            "{hint}{session_note}\nAvailable voices:\n{}\n(server returned {status}: {err_text})",
                            format_speaker_list(&speakers)
                        );
                    }
                } else {
                    bail!("ZONOS3 server returned {status}: {err_text}");
                }
            } else {
                bail!("ZONOS3 server returned {status}: {err_text}");
            }
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            bail!("ZONOS3 server returned {status}: {err_text}");
        }

        let header_u32 = |name: &str, default: u32| {
            resp.headers()
                .get(name)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let sample_rate = header_u32("x-audio-sample-rate", DEFAULT_SAMPLE_RATE);
        let channels = header_u32("x-audio-channels", u32::from(DEFAULT_CHANNELS))
            .clamp(1, u32::from(u16::MAX)) as u16;
        let seed = resp
            .headers()
            .get("x-seed")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        Ok(GenerateStream {
            response: resp,
            sample_rate,
            channels,
            seed,
            resolved_voice,
        })
    }
}

pub(super) fn parse_speakers(json: &Value) -> Vec<SpeakerInfo> {
    json.get("speakers")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.to_string();
                    let label = item
                        .get("label")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    Some(SpeakerInfo { id, label })
                })
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn resolve_speaker_id<'a>(speakers: &'a [SpeakerInfo], query: &str) -> Option<&'a str> {
    if let Some(s) = speakers.iter().find(|s| s.id == query) {
        return Some(&s.id);
    }
    let needle = normalize_name(query);
    speakers
        .iter()
        .find(|s| normalize_name(&s.label) == needle)
        .map(|s| s.id.as_str())
}

pub(super) fn is_missing_speaker_error(status: StatusCode, body: &str) -> bool {
    status == StatusCode::BAD_REQUEST
        && (body.contains("X-TTS-Session-ID")
            || body.contains("Unknown cached speaker id")
            || body.contains("unknown voice"))
}

pub(super) fn format_speaker_list(speakers: &[SpeakerInfo]) -> String {
    if speakers.is_empty() {
        return "  (none reported by GET /v2/speakers)".to_string();
    }
    speakers
        .iter()
        .map(|s| {
            if s.label.is_empty() {
                format!("  {}", s.id)
            } else {
                format!("  {}  ({})", s.id, s.label)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use axum::{
        Json, Router,
        extract::State,
        http::{HeaderMap, HeaderValue},
        response::IntoResponse,
        routing::{get, post},
    };
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    fn test_ctx(server_url: &str, allow_private: bool) -> ToolContext {
        let mut cfg = Config::default();
        cfg.tts.server_url = server_url.to_string();
        cfg.tts.allow_private = allow_private;
        ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 64 * 1024,
            active_skill: None,
            session_id: Some("test-session".into()),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn normalize_server_url_preserves_scheme_and_strips_trailing_slash() {
        assert_eq!(
            normalize_server_url("https://tts.example.com/"),
            "https://tts.example.com"
        );
        assert_eq!(
            normalize_server_url("10.0.0.15:1919/"),
            "http://10.0.0.15:1919"
        );
    }

    #[test]
    fn resolves_speaker_by_id_or_case_insensitive_label() {
        let payload = json!({
            "speakers": [
                {"id": "default_853b30a7338f306e", "label": "AmericanFemale"},
                {"id": "default_abc123", "label": "glow"},
            ]
        });
        let speakers = parse_speakers(&payload);
        assert_eq!(
            resolve_speaker_id(&speakers, "default_853b30a7338f306e"),
            Some("default_853b30a7338f306e")
        );
        assert_eq!(
            resolve_speaker_id(&speakers, "americanfemale"),
            Some("default_853b30a7338f306e")
        );
        assert_eq!(
            resolve_speaker_id(&speakers, "GLOW"),
            Some("default_abc123")
        );
        assert_eq!(resolve_speaker_id(&speakers, "missing"), None);
    }

    #[test]
    fn detects_missing_speaker_errors() {
        assert!(is_missing_speaker_error(
            StatusCode::BAD_REQUEST,
            r#"{"detail":"Cached speaker operations require the X-TTS-Session-ID header."}"#
        ));
        assert!(is_missing_speaker_error(
            StatusCode::BAD_REQUEST,
            r#"{"detail":"Unknown cached speaker id 'glow'."}"#
        ));
        assert!(!is_missing_speaker_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            r#"{"detail":"X-TTS-Session-ID"}"#
        ));
        assert!(!is_missing_speaker_error(
            StatusCode::BAD_REQUEST,
            r#"{"detail":"steer_hold below 1 needs a steering bundle"}"#
        ));
    }

    #[tokio::test]
    async fn ssrf_blocks_loopback_unless_allow_private_on_configured_origin() {
        let blocked_ctx = test_ctx("http://127.0.0.1:1919", false);
        let err = ZonosClient::connect("", &blocked_ctx)
            .await
            .err()
            .expect("should block loopback");
        assert!(err.to_string().contains("allow_private = true"));

        let allowed_ctx = test_ctx("http://127.0.0.1:1919", true);
        assert!(ZonosClient::connect("", &allowed_ctx).await.is_ok());

        // Different private origin passed per call must still be blocked.
        let override_err = ZonosClient::connect("http://127.0.0.1:1920", &allowed_ctx)
            .await
            .err()
            .expect("should block non-configured private override");
        assert!(override_err.to_string().contains("private"));
    }

    #[tokio::test]
    async fn mock_server_speakers_clone_and_generate_label_fallback() {
        #[derive(Clone, Default)]
        struct MockState {
            generate_voices: Arc<Mutex<Vec<String>>>,
            last_session_header: Arc<Mutex<Option<String>>>,
        }

        async fn get_speakers(State(st): State<MockState>, headers: HeaderMap) -> Json<Value> {
            *st.last_session_header.lock().unwrap() = headers
                .get("x-tts-session-id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            Json(json!({
                "speakers": [
                    { "id": "default_abc123", "label": "glow" },
                    { "id": "default_xyz789", "label": "AmericanFemale" }
                ]
            }))
        }

        async fn post_speakers(headers: HeaderMap, Json(body): Json<Value>) -> impl IntoResponse {
            let Some(sid) = headers
                .get("x-tts-session-id")
                .and_then(|v| v.to_str().ok())
            else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"detail": "missing X-TTS-Session-ID"})),
                );
            };
            assert!(
                body.get("speaker_audio_base64")
                    .and_then(Value::as_str)
                    .is_some()
            );
            (
                StatusCode::OK,
                Json(json!({ "id": format!("cached_{sid}"), "label": "cloned" })),
            )
        }

        async fn post_generate(
            State(st): State<MockState>,
            Json(body): Json<Value>,
        ) -> impl IntoResponse {
            let voice = body
                .get("speaker_embedding_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            st.generate_voices.lock().unwrap().push(voice.clone());

            if voice == "default_abc123" {
                let mut hdrs = HeaderMap::new();
                hdrs.insert("x-audio-sample-rate", HeaderValue::from_static("48000"));
                hdrs.insert("x-audio-channels", HeaderValue::from_static("1"));
                hdrs.insert("x-seed", HeaderValue::from_static("42"));
                let pcm: Vec<u8> = [0.25_f32, -0.5_f32]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                (StatusCode::OK, hdrs, pcm).into_response()
            } else {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "detail": "Cached speaker operations require the X-TTS-Session-ID header."
                    })),
                )
                    .into_response()
            }
        }

        let state = MockState::default();
        let app = Router::new()
            .route("/v2/speakers", get(get_speakers).post(post_speakers))
            .route("/v2/generate", post(post_generate))
            .with_state(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url = format!("http://{addr}");
        let ctx = test_ctx(&url, true);
        let client = ZonosClient::connect("", &ctx).await.unwrap();

        // 1. GET /v2/speakers forwards session header.
        let speakers = client.fetch_speakers(Some("sess-1")).await.unwrap();
        assert_eq!(speakers.len(), 2);
        assert_eq!(
            state.last_session_header.lock().unwrap().as_deref(),
            Some("sess-1")
        );

        // 2. POST /v2/speakers caches voice clip.
        let cloned = client.clone_speaker("AAAA", "sess-1").await.unwrap();
        assert_eq!(cloned.id, "cached_sess-1");
        assert_eq!(cloned.label.as_deref(), Some("cloned"));

        // 3. POST /v2/generate resolves label "glow" -> "default_abc123".
        let mut body = json!({
            "text": "hello",
            "stream": true,
            "format": "pcm",
            "speaker_embedding_id": "glow",
        });
        let stream = client
            .open_generate_stream(&mut body, None, true)
            .await
            .unwrap();
        assert_eq!(stream.sample_rate, 48_000);
        assert_eq!(stream.channels, 1);
        assert_eq!(stream.seed.as_deref(), Some("42"));
        assert_eq!(
            stream.resolved_voice,
            Some(("glow".into(), "default_abc123".into()))
        );
        let bytes = stream.response.bytes().await.unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(
            *state.generate_voices.lock().unwrap(),
            vec!["glow".to_string(), "default_abc123".to_string()]
        );

        // 4. Unknown voice surfaces available voices list.
        let mut bad_body = json!({
            "text": "hello",
            "stream": true,
            "format": "pcm",
            "speaker_embedding_id": "nonexistent",
        });
        let err = client
            .open_generate_stream(&mut bad_body, None, false)
            .await
            .err()
            .expect("should fail for missing voice");
        let msg = err.to_string();
        assert!(msg.contains("Available voices"));
        assert!(msg.contains("AmericanFemale"));

        server_task.abort();
    }
}
