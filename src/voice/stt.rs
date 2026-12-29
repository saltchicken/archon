//! HTTP client for `speaches` (formerly `faster-whisper-server`) OpenAI-compatible
//! speech-to-text endpoints (`GET /health`, `GET /v1/models`,
//! `POST /v1/audio/transcriptions`).

use crate::config::{Config, VoiceSettings};
use crate::tools::executor::utils::http::{SsrfPolicy, validate_public_url};
use crate::voice::resample::TARGET_SAMPLE_RATE;
use crate::voice::wav::encode_pcm16_wav;
use anyhow::{Context, Result, bail};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use reqwest::multipart::{Form, Part};
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use serde::Deserialize;
use std::net::IpAddr;
use std::path::Path;
use std::time::Duration;

/// Maximum error response body bytes included in diagnostics.
const MAX_ERROR_BODY_BYTES: usize = 512;

/// Async client for a `speaches` (OpenAI-compatible Whisper) STT server.
#[derive(Debug, Clone)]
pub struct SpeachesClient {
    http: Client,
    base: Url,
    model: String,
    language: Option<String>,
    api_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Debug, Deserialize)]
struct ModelsListResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

/// Normalizes a configured server URL by trimming whitespace/trailing slashes
/// and prepending `http://` when no scheme is provided.
pub fn normalize_server_url(raw: &str) -> String {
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
        Url::parse(&normalized).with_context(|| format!("Invalid speaches server URL: '{raw}'"))?;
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

fn normalize_language(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(str::to_string)
}

fn mime_for_audio_path(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("opus") => "audio/opus",
        Some("flac") => "audio/flac",
        Some("m4a" | "mp4") => "audio/mp4",
        Some("webm") => "audio/webm",
        _ => "application/octet-stream",
    }
}

fn truncate_error_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.len() <= MAX_ERROR_BODY_BYTES {
        return trimmed.to_string();
    }
    let mut end = MAX_ERROR_BODY_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &trimmed[..end])
}

impl SpeachesClient {
    /// Connects using a standalone [`VoiceSettings`] struct (e.g. CLI or tests).
    pub async fn connect(settings: &VoiceSettings) -> Result<Self> {
        let policy = SsrfPolicy::from_config(settings.allow_private, &[]);
        Self::connect_with_policy(
            settings.resolved_server_url(),
            settings,
            None,
            None,
            &policy,
        )
        .await
    }

    /// Connects using the full Archon [`Config`], applying origin-scoped private
    /// IP rules (matching `[tts]`) when an explicit `url_override` is supplied.
    pub async fn from_config(
        config: &Config,
        url_override: Option<&str>,
        model_override: Option<&str>,
        language_override: Option<&str>,
    ) -> Result<Self> {
        let settings = &config.voice;
        let raw_url = url_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| settings.resolved_server_url());
        let target = parse_base_url(raw_url)?;
        let is_configured_origin = url_override.map(str::trim).unwrap_or("").is_empty()
            || parse_base_url(settings.resolved_server_url())
                .ok()
                .is_some_and(|configured| same_origin(&target, &configured));

        let policy = if settings.allow_private && is_configured_origin {
            SsrfPolicy::from_config(true, &[])
        } else {
            SsrfPolicy::from_config(
                config.app.http_allow_private,
                &config.app.http_allowed_cidrs,
            )
        };

        Self::connect_with_policy(
            raw_url,
            settings,
            model_override,
            language_override,
            &policy,
        )
        .await
    }

    async fn connect_with_policy(
        raw_url: &str,
        settings: &VoiceSettings,
        model_override: Option<&str>,
        language_override: Option<&str>,
        policy: &SsrfPolicy,
    ) -> Result<Self> {
        let base = parse_base_url(raw_url)?;

        let addrs = validate_public_url(&base, policy).await.map_err(|e| {
            anyhow::anyhow!(
                "Voice STT server '{base}' is not allowed or unreachable: {e}. \
                 For a local or LAN speaches server, configure `server_url` and \
                 `allow_private = true` under `[voice]` in your config."
            )
        })?;

        let connect_timeout = Duration::from_secs(settings.resolved_connect_timeout_secs());
        let request_timeout = Duration::from_secs(settings.resolved_request_timeout_secs());

        let mut builder = Client::builder()
            .connect_timeout(connect_timeout)
            .timeout(request_timeout)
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
            .context("Failed to build speaches HTTP client")?;

        let model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| settings.resolved_model())
            .to_string();

        let language = match language_override {
            Some(lang) => normalize_language(Some(lang)),
            None => settings.resolved_language().map(str::to_string),
        };

        Ok(Self {
            http,
            base,
            model,
            language,
            api_key: settings.resolved_api_key().map(str::to_string),
        })
    }

    /// Configured base URL without trailing slash (for logs/status displays).
    pub fn base_url(&self) -> &str {
        self.base.as_str().trim_end_matches('/')
    }

    /// Configured Whisper/STT model identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Configured default BCP-47 language (`None` = auto-detect).
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        let trimmed = path.trim_start_matches('/');
        self.base
            .join(trimmed)
            .with_context(|| format!("Failed to construct speaches URL for '{path}'"))
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> Result<reqwest::RequestBuilder> {
        if let Some(ref key) = self.api_key {
            let value = HeaderValue::from_str(&format!("Bearer {key}"))
                .context("Invalid characters in `[voice].api_key`")?;
            Ok(req.header(AUTHORIZATION, value))
        } else {
            Ok(req)
        }
    }

    /// Probes `GET /health` to verify the `speaches` server is reachable and ready.
    pub async fn health_check(&self) -> Result<()> {
        let url = self.endpoint("health")?;
        let req = self.apply_auth(self.http.get(url.clone()))?;
        let resp = req.send().await.with_context(|| {
            format!(
                "Cannot reach speaches server at '{}' — is it running?",
                self.base_url()
            )
        })?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "Speaches health check failed ({status}) at '{}': {}",
                url,
                truncate_error_body(&body)
            );
        }
        Ok(())
    }

    /// Queries `GET /v1/models` and returns the available model IDs.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = self.endpoint("v1/models")?;
        let req = self.apply_auth(self.http.get(url.clone()))?;
        let resp = req
            .send()
            .await
            .with_context(|| format!("Failed to query models from '{}'", self.base_url()))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "Speaches GET /v1/models failed ({status}): {}",
                truncate_error_body(&body)
            );
        }

        let parsed: ModelsListResponse = resp
            .json()
            .await
            .context("Failed to parse /v1/models response from speaches")?;
        Ok(parsed.data.into_iter().map(|m| m.id).collect())
    }

    /// Encodes 16 kHz mono `f32` samples as a 16-bit PCM WAV and posts them to
    /// `POST /v1/audio/transcriptions`.
    ///
    /// Local Earshot VAD has already segmented this utterance, so `vad_filter=false`
    /// is sent to avoid double-VAD clipping short phrases.
    pub async fn transcribe_pcm(
        &self,
        samples: &[f32],
        language_override: Option<&str>,
    ) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let wav_bytes = encode_pcm16_wav(samples, TARGET_SAMPLE_RATE)?;
        self.post_audio_bytes(
            wav_bytes,
            "utterance.wav",
            "audio/wav",
            language_override,
            true,
        )
        .await
    }

    /// Reads an audio file from disk and posts it directly to
    /// `POST /v1/audio/transcriptions` (supporting WAV, MP3, OGG, Opus, FLAC,
    /// M4A, WebM, etc. via speaches' decoder).
    pub async fn transcribe_file(
        &self,
        path: &Path,
        language_override: Option<&str>,
    ) -> Result<String> {
        let bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("Failed to read audio file '{}'", path.display()))?;
        if bytes.is_empty() {
            bail!("Audio file '{}' is empty", path.display());
        }

        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audio.wav")
            .to_string();
        let mime = mime_for_audio_path(path);

        self.post_audio_bytes(bytes, &filename, mime, language_override, false)
            .await
    }

    async fn post_audio_bytes(
        &self,
        bytes: Vec<u8>,
        filename: &str,
        mime: &str,
        language_override: Option<&str>,
        disable_server_vad: bool,
    ) -> Result<String> {
        let url = self.endpoint("v1/audio/transcriptions")?;

        let file_part = Part::bytes(bytes)
            .file_name(filename.to_string())
            .mime_str(mime)
            .with_context(|| format!("Invalid MIME type '{mime}'"))?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.model.clone())
            .text("response_format", "json");

        if disable_server_vad {
            form = form.text("vad_filter", "false");
        }

        let effective_lang = match language_override {
            Some(lang) => normalize_language(Some(lang)),
            None => self.language.clone(),
        };
        if let Some(lang) = effective_lang {
            form = form.text("language", lang);
        }

        let req = self.apply_auth(self.http.post(url.clone()).multipart(form))?;
        let resp = req.send().await.with_context(|| {
            format!(
                "Failed to send transcription request to '{}'",
                self.base_url()
            )
        })?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .context("Failed to read transcription response body from speaches")?;

        if !status.is_success() {
            bail!(
                "Speaches transcription failed ({status}) for model '{}': {}",
                self.model,
                truncate_error_body(&body)
            );
        }

        if let Ok(parsed) = serde_json::from_str::<TranscriptionResponse>(&body) {
            return Ok(parsed.text.trim().to_string());
        }

        // Fallback if a compatible server returns plain text despite response_format=json.
        Ok(body.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::{get, post};
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[derive(Default)]
    struct CapturedRequest {
        auth: Option<String>,
        content_type: Option<String>,
        body: Vec<u8>,
    }

    async fn spawn_mock_server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    fn settings_for(url: &str) -> VoiceSettings {
        VoiceSettings {
            server_url: url.to_string(),
            allow_private: true,
            ..VoiceSettings::default()
        }
    }

    #[test]
    fn normalize_server_url_handles_missing_scheme_and_trailing_slash() {
        assert_eq!(
            normalize_server_url("10.0.0.15:8000/"),
            "http://10.0.0.15:8000"
        );
        assert_eq!(
            normalize_server_url(" https://stt.example.com/v1/ "),
            "https://stt.example.com/v1"
        );
    }

    #[tokio::test]
    async fn health_check_and_list_models_succeed() {
        let app = Router::new()
            .route("/health", get(|| async { (StatusCode::OK, "OK") }))
            .route(
                "/v1/models",
                get(|| async {
                    (
                        StatusCode::OK,
                        r#"{"object":"list","data":[{"id":"Systran/faster-whisper-large-v3-turbo"},{"id":"Systran/faster-whisper-small"}]}"#,
                    )
                }),
            );
        let (url, _srv) = spawn_mock_server(app).await;
        let client = SpeachesClient::connect(&settings_for(&url)).await.unwrap();

        client.health_check().await.unwrap();
        let models = client.list_models().await.unwrap();
        assert_eq!(
            models,
            vec![
                "Systran/faster-whisper-large-v3-turbo",
                "Systran/faster-whisper-small"
            ]
        );
    }

    #[tokio::test]
    async fn health_check_surfaces_non_200_status() {
        let app = Router::new().route(
            "/health",
            get(|| async { (StatusCode::SERVICE_UNAVAILABLE, "loading model") }),
        );
        let (url, _srv) = spawn_mock_server(app).await;
        let client = SpeachesClient::connect(&settings_for(&url)).await.unwrap();

        let err = client.health_check().await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("503"), "got: {msg}");
        assert!(msg.contains("loading model"), "got: {msg}");
    }

    #[tokio::test]
    async fn transcribe_pcm_sends_wav_multipart_fields_and_auth() {
        let captured = Arc::new(Mutex::new(CapturedRequest::default()));
        let cap_clone = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |headers: HeaderMap, body: Bytes| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    let mut guard = cap.lock().unwrap();
                    guard.auth = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    guard.content_type = headers
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    guard.body = body.to_vec();
                    (StatusCode::OK, r#"{"text": "  hello archon  "}"#)
                }
            }),
        );

        let (url, _srv) = spawn_mock_server(app).await;
        let mut settings = settings_for(&url);
        settings.api_key = "test-token".into();
        settings.model = "Systran/faster-whisper-large-v3-turbo".into();
        settings.language = "en".into();

        let client = SpeachesClient::connect(&settings).await.unwrap();
        let text = client
            .transcribe_pcm(&[0.0, 0.25, -0.25, 0.5], None)
            .await
            .unwrap();
        assert_eq!(text, "hello archon");

        let req = captured.lock().unwrap();
        assert_eq!(req.auth.as_deref(), Some("Bearer test-token"));
        assert!(
            req.content_type
                .as_deref()
                .unwrap_or("")
                .starts_with("multipart/form-data; boundary=")
        );
        let body_lossy = String::from_utf8_lossy(&req.body);
        assert!(body_lossy.contains(r#"name="file"; filename="utterance.wav""#));
        assert!(body_lossy.contains("RIFF"));
        assert!(body_lossy.contains(r#"name="model""#));
        assert!(body_lossy.contains("Systran/faster-whisper-large-v3-turbo"));
        assert!(body_lossy.contains(r#"name="response_format""#));
        assert!(body_lossy.contains(r#"name="vad_filter""#));
        assert!(body_lossy.contains("false"));
        assert!(body_lossy.contains(r#"name="language""#));
    }

    #[tokio::test]
    async fn transcribe_pcm_omits_language_when_auto_and_skips_empty() {
        let captured = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let cap_clone = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |body: Bytes| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    cap.lock().unwrap().push(body.to_vec());
                    (StatusCode::OK, r#"{"text":"bonjour"}"#)
                }
            }),
        );

        let (url, _srv) = spawn_mock_server(app).await;
        let mut settings = settings_for(&url);
        settings.language = "auto".into();

        let client = SpeachesClient::connect(&settings).await.unwrap();

        // Empty slice returns empty without hitting server.
        assert_eq!(client.transcribe_pcm(&[], None).await.unwrap(), "");
        assert!(captured.lock().unwrap().is_empty());

        let text = client.transcribe_pcm(&[0.1, -0.1], None).await.unwrap();
        assert_eq!(text, "bonjour");

        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 1);
        let body_lossy = String::from_utf8_lossy(&bodies[0]);
        assert!(
            !body_lossy.contains(r#"name="language""#),
            "language field should be omitted for 'auto': {body_lossy}"
        );
    }

    #[tokio::test]
    async fn transcribe_file_uploads_audio_without_forcing_vad_false() {
        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let cap_clone = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |body: Bytes| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    *cap.lock().unwrap() = body.to_vec();
                    (StatusCode::OK, r#"{"text":"file ok"}"#)
                }
            }),
        );

        let (url, _srv) = spawn_mock_server(app).await;
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("clip.wav");
        let wav_bytes = encode_pcm16_wav(&[0.1, -0.1, 0.2], TARGET_SAMPLE_RATE).unwrap();
        std::fs::write(&wav_path, wav_bytes).unwrap();

        let client = SpeachesClient::connect(&settings_for(&url)).await.unwrap();
        let text = client.transcribe_file(&wav_path, Some("de")).await.unwrap();
        assert_eq!(text, "file ok");

        let raw_body = captured.lock().unwrap();
        let body_lossy = String::from_utf8_lossy(&raw_body);
        assert!(body_lossy.contains(r#"name="file"; filename="clip.wav""#));
        assert!(!body_lossy.contains(r#"name="vad_filter""#));
        assert!(body_lossy.contains(r#"name="language""#));
    }

    #[tokio::test]
    async fn transcribe_surfaces_server_errors() {
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async { (StatusCode::NOT_FOUND, r#"{"detail":"model not found"}"#) }),
        );
        let (url, _srv) = spawn_mock_server(app).await;
        let client = SpeachesClient::connect(&settings_for(&url)).await.unwrap();

        let err = client.transcribe_pcm(&[0.1, 0.2], None).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("404"), "got: {msg}");
        assert!(msg.contains("model not found"), "got: {msg}");
    }

    #[tokio::test]
    async fn connect_rejects_private_ip_when_allow_private_is_false() {
        let settings = VoiceSettings {
            server_url: "http://10.0.0.15:8000".into(),
            allow_private: false,
            ..VoiceSettings::default()
        };
        let err = SpeachesClient::connect(&settings).await.unwrap_err();
        assert!(
            err.to_string().contains("allow_private"),
            "expected allow_private hint, got: {err}"
        );
    }
}
