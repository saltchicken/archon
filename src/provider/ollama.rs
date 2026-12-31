use crate::{
    config::{Config, ModelPreset, ThinkValue},
    engine::EngineEvent,
    provider::{Provider, StreamDiagnostics, StreamErrorDetails, open_line_stream},
    session::{ChatMessage, ThoughtPart},
    tools::ToolCall,
};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use tracing::{error, info, warn};

/// Maximum automatic retries when Ollama's streaming parser (notably `PARSER qwen4`)
/// aborts a stream with a transient XML syntax error or mid-stream `EOF`.
const MAX_PARSER_ERROR_RETRIES: usize = 2;

#[derive(Deserialize)]
struct StreamResponseChunk {
    error: Option<String>,
    message: Option<StreamMessageChunk>,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    prompt_eval_count: Option<i64>,
    eval_count: Option<i64>,
    /// Prompt-evaluation time in nanoseconds. Ollama reports no explicit cache-hit
    /// count; a warm KV cache shows up as a large `prompt_eval_count` with a small
    /// duration (high tokens/sec).
    prompt_eval_duration: Option<i64>,
}

#[derive(Deserialize)]
struct StreamMessageChunk {
    content: Option<String>,
    thinking: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

struct ThinkTagSplitter {
    in_think: bool,
    buf: String,
}

impl ThinkTagSplitter {
    fn new() -> Self {
        Self {
            in_think: false,
            buf: String::new(),
        }
    }

    fn feed(&mut self, chunk: &str) -> Vec<(bool, String)> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            let tag = if self.in_think { "</think>" } else { "<think>" };
            if let Some(pos) = self.buf.find(tag) {
                let before = self.buf[..pos].to_string();
                if !before.is_empty() {
                    out.push((self.in_think, before));
                }
                self.buf.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                if !self.in_think
                    && let Some(stripped) = self
                        .buf
                        .strip_prefix("\r\n")
                        .or_else(|| self.buf.strip_prefix('\n'))
                {
                    self.buf = stripped.to_string();
                }
            } else {
                let hold = (1..tag.len())
                    .rev()
                    .find(|&n| self.buf.ends_with(&tag[..n]))
                    .unwrap_or(0);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    let piece = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    out.push((self.in_think, piece));
                }
                break;
            }
        }
        out
    }

    fn flush(&mut self) -> Option<(bool, String)> {
        if self.buf.is_empty() {
            None
        } else {
            Some((self.in_think, std::mem::take(&mut self.buf)))
        }
    }
}

pub async fn run_preflight(model: &str, config: &Config) -> Result<()> {
    let base = config.ollama_base_url(model).trim_end_matches('/');
    let api_model = config.effective_api_model(model);
    let resp: Value = Client::builder()
        .timeout(Duration::from_secs(config.ollama.status_timeout))
        .build()?
        .get(format!("{base}/api/tags"))
        .send()
        .await
        .with_context(|| format!("Ollama server is not reachable at {base}"))?
        .error_for_status()
        .with_context(|| format!("Ollama server returned an error at {base}"))?
        .json()
        .await
        .context("Invalid JSON from Ollama server")?;

    let target = if api_model.contains(':') {
        api_model.clone()
    } else {
        format!("{api_model}:latest")
    };
    let installed = resp["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["name"].as_str())
        .any(|name| name == target || name == api_model);

    if !installed {
        bail!("Model '{api_model}' is not installed. Run: ollama pull {api_model}");
    }
    Ok(())
}

const OLLAMA_STRIP_KEYS: &[&str] = &["$schema", "$defs", "definitions", "$ref"];

fn flatten_schema_for_ollama(val: &mut Value) {
    super::flatten_tool_schema(val, OLLAMA_STRIP_KEYS, false);
}

pub fn build_payload(
    model: &str,
    messages: &[ChatMessage],
    system_prompt: &str,
    num_ctx: u32,
    preset: Option<&ModelPreset>,
    tools: Option<Vec<Value>>,
) -> Value {
    let mut api_msgs = Vec::new();
    if !system_prompt.trim().is_empty() {
        api_msgs.push(json!({ "role": "system", "content": system_prompt }));
    }

    for m in messages {
        let content = if let Some(imgs) = m.images.as_ref().filter(|i| !i.is_empty())
            && let Some(labels) = m.image_labels.as_ref().filter(|l| !l.is_empty())
        {
            let manifest = if labels.len() == 1 {
                format!("[Attached image: {}]", labels[0])
            } else {
                let mut out = String::from("[Attached images (in order):");
                for (i, label) in labels.iter().take(imgs.len()).enumerate() {
                    let _ = write!(out, "\n  {}. {label}", i + 1);
                }
                out.push_str("\n]");
                out
            };
            if m.content.trim().is_empty() {
                manifest
            } else {
                format!("{}\n\n{manifest}", m.content)
            }
        } else {
            m.content.clone()
        };
        let mut msg_obj = json!({ "role": m.role, "content": content });
        if let Some(thoughts) = m.thoughts.as_ref() {
            let thinking_text: String = thoughts
                .iter()
                .filter_map(|t| t.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n\n");
            if !thinking_text.trim().is_empty() {
                msg_obj["thinking"] = json!(thinking_text);
            }
        }
        if let Some(name) = m.tool_name.as_ref().filter(|n| !n.is_empty()) {
            msg_obj["tool_name"] = json!(name);
        }
        if let Some(imgs) = m.images.as_ref().filter(|i| !i.is_empty()) {
            msg_obj["images"] = json!(imgs);
        }
        if let Some(tc) = m.tool_calls.as_ref().filter(|t| !t.is_empty()) {
            msg_obj["tool_calls"] = json!(tc);
        }
        api_msgs.push(msg_obj);
    }

    let num_predict = preset.and_then(|p| p.num_predict).unwrap_or(16_384);
    let temperature = preset
        .and_then(|p| p.temperature)
        .unwrap_or(0.2)
        .clamp(0.0, 2.0);
    let repeat_penalty = preset
        .and_then(|p| p.repeat_penalty)
        .unwrap_or(1.05)
        .max(0.1);
    let num_batch = preset.and_then(|p| p.num_batch).unwrap_or(256);

    let mut payload = json!({
        "model": preset.and_then(|p| p.api_model.as_deref()).unwrap_or(model),
        "messages": api_msgs,
        "stream": true,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "num_batch": num_batch,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty
        }
    });
    if let Some(think) = preset.and_then(|p| p.think.as_ref()) {
        payload["think"] = match think {
            ThinkValue::Bool(b) => json!(b),
            ThinkValue::Level(s) => json!(s),
        };
    }
    if let Some(raw_tools) = tools {
        let flattened: Vec<Value> = raw_tools
            .into_iter()
            .map(|mut t| {
                if let Some(params) = t.get_mut("function").and_then(|f| f.get_mut("parameters")) {
                    flatten_schema_for_ollama(params);
                }
                t
            })
            .collect();
        payload["tools"] = json!(flattened);
    }
    payload
}

/// Returns `true` when an Ollama stream `error` chunk is a recoverable
/// server-side parser failure (e.g. `PARSER qwen4`'s Go `encoding/xml` decoder
/// aborting on malformed/unescaped tool-call XML or `<tool_call>`/`</think>`
/// tags echoed inside a thinking block).
fn is_retryable_parser_error(err: &str, done: bool) -> bool {
    let lower = err.trim().to_ascii_lowercase();
    lower.contains("xml syntax error")
        || (!done && matches!(lower.as_str(), "eof" | "unexpected eof"))
}

/// Builds a retry payload that preserves the exact prompt/tools prefix (keeping
/// Ollama's KV cache warm) while nudging low `options.temperature` values upward
/// so greedy/low-temp presets do not deterministically replay the same broken
/// XML token sequence.
fn retry_payload_for_attempt(base_payload: &Value, retry_index: usize) -> Value {
    let mut next = base_payload.clone();
    if let Some(opts) = next.get_mut("options").and_then(Value::as_object_mut) {
        let base_temp = opts
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.2);
        if base_temp < 0.7 {
            let step = 0.2 * retry_index as f64;
            let floor = 0.2 + step;
            let bumped = (base_temp + step).max(floor).min(1.0);
            let rounded = (bumped * 100.0).round() / 100.0;
            opts.insert("temperature".into(), json!(rounded));
        }
    }
    next
}

enum StreamAttemptOutcome {
    Finished,
    RetryableParserError(String),
}

pub async fn stream_chat(
    client: Client,
    base_url: String,
    payload: Value,
    debug_history_dir: Option<String>,
    tx: UnboundedSender<EngineEvent>,
) {
    let url = format!("{}/api/chat", base_url.trim_end_matches('/'));
    let model_name = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>")
        .to_string();

    for attempt in 0..=MAX_PARSER_ERROR_RETRIES {
        let attempt_payload = if attempt == 0 {
            payload.clone()
        } else {
            let _ = tx.send(EngineEvent::StreamStarted);
            retry_payload_for_attempt(&payload, attempt)
        };
        let can_retry = attempt < MAX_PARSER_ERROR_RETRIES;

        match stream_chat_once(
            &client,
            &url,
            &model_name,
            &attempt_payload,
            debug_history_dir.clone(),
            &tx,
            can_retry,
            attempt,
        )
        .await
        {
            StreamAttemptOutcome::Finished => return,
            StreamAttemptOutcome::RetryableParserError(err) => {
                let next_temp = retry_payload_for_attempt(&payload, attempt + 1)
                    .pointer("/options/temperature")
                    .and_then(Value::as_f64);
                warn!(
                    "Ollama parser error on attempt {}/{} for model '{model_name}': {err:?}; \
                     retrying with preserved prompt prefix (next temperature={next_temp:?})",
                    attempt + 1,
                    MAX_PARSER_ERROR_RETRIES + 1
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn stream_chat_once(
    client: &Client,
    url: &str,
    model_name: &str,
    payload: &Value,
    debug_history_dir: Option<String>,
    tx: &UnboundedSender<EngineEvent>,
    can_retry: bool,
    attempt: usize,
) -> StreamAttemptOutcome {
    let mut diag = StreamDiagnostics::new(Provider::Ollama, model_name, url, debug_history_dir);
    if attempt == 0 {
        info!("Initiating stream request to {url}");
    } else {
        info!(
            "Retrying stream request to {url} (attempt {}/{})",
            attempt + 1,
            MAX_PARSER_ERROR_RETRIES + 1
        );
    }

    let mut lines = match open_line_stream(client.post(url).json(payload)).await {
        Ok(s) => s,
        Err(err) => {
            diag.emit_error(
                tx,
                &StreamErrorDetails {
                    err: &err,
                    raw_line: None,
                    tools: 0,
                    done: None,
                    done_reason: None,
                    thinking_text: "",
                },
                payload,
            );
            return StreamAttemptOutcome::Finished;
        }
    };

    let mut collected_tools = Vec::new();
    let mut collected_thinking = String::new();
    let mut splitter = ThinkTagSplitter::new();
    let mut prompt_tokens = 0u64;
    let mut eval_tokens = 0u64;
    let mut prompt_eval_ns = 0i64;
    let mut done_reason = None;

    let mut emit = |is_thought: bool, piece: String, diag: &mut StreamDiagnostics| {
        if is_thought {
            diag.record_thinking(&piece);
            collected_thinking.push_str(&piece);
            let _ = tx.send(EngineEvent::StreamThoughtChunk(piece));
        } else {
            diag.record_content(&piece);
            let _ = tx.send(EngineEvent::StreamChunk(piece));
        }
    };

    while let Some(line_res) = lines.next().await {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                let err = format!("Stream interrupted: {e}");
                diag.emit_error(
                    tx,
                    &StreamErrorDetails {
                        err: &err,
                        raw_line: None,
                        tools: collected_tools.len(),
                        done: None,
                        done_reason: done_reason.as_deref(),
                        thinking_text: &collected_thinking,
                    },
                    payload,
                );
                return StreamAttemptOutcome::Finished;
            }
        };

        if line.trim().is_empty() {
            continue;
        }
        diag.record_line(&line);

        let Ok(chunk) = serde_json::from_str::<StreamResponseChunk>(&line) else {
            error!("Failed to parse stream chunk | Line: {line}");
            continue;
        };

        if let Some(err) = chunk.error {
            if can_retry && is_retryable_parser_error(&err, chunk.done) {
                return StreamAttemptOutcome::RetryableParserError(err);
            }
            diag.emit_error(
                tx,
                &StreamErrorDetails {
                    err: &err,
                    raw_line: Some(&line),
                    tools: collected_tools.len(),
                    done: Some(chunk.done),
                    done_reason: chunk.done_reason.as_deref().or(done_reason.as_deref()),
                    thinking_text: &collected_thinking,
                },
                payload,
            );
            return StreamAttemptOutcome::Finished;
        }

        if let Some(msg) = chunk.message {
            if let Some(thinking) = msg.thinking.filter(|t| !t.is_empty()) {
                emit(true, thinking, &mut diag);
            }
            if let Some(content) = msg.content.filter(|c| !c.is_empty()) {
                for (is_thought, piece) in splitter.feed(&content) {
                    emit(is_thought, piece, &mut diag);
                }
            }
            if let Some(mut tc) = msg.tool_calls.filter(|t| !t.is_empty()) {
                collected_tools.append(&mut tc);
            }
        }

        if chunk.done {
            prompt_tokens = chunk.prompt_eval_count.unwrap_or(0).max(0) as u64;
            eval_tokens = chunk.eval_count.unwrap_or(0).max(0) as u64;
            prompt_eval_ns = chunk.prompt_eval_duration.unwrap_or(0).max(0);
            done_reason = chunk.done_reason;
        }
    }

    if let Some((is_thought, piece)) = splitter.flush() {
        emit(is_thought, piece, &mut diag);
    }

    let thoughts = if collected_thinking.trim().is_empty() {
        Vec::new()
    } else {
        vec![ThoughtPart {
            text: Some(collected_thinking),
            thought_signature: None,
        }]
    };

    // Ollama reports no explicit cache-hit count; prompt-eval throughput is the
    // proxy — a warm KV cache evaluates the prompt far faster (higher tok/s).
    let prompt_tps = if prompt_eval_ns > 0 && prompt_tokens > 0 {
        prompt_tokens as f64 / (prompt_eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    info!(
        "Stream completed. Prompt: {prompt_tokens}, Eval: {eval_tokens}, PromptEval: {prompt_tps:.0} tok/s (cache proxy), Reason: {done_reason:?}, Tools: {}, Thoughts: {}",
        collected_tools.len(),
        thoughts.len()
    );

    let _ = tx.send(EngineEvent::StreamDone {
        prompt_tokens,
        eval_tokens,
        tool_calls: collected_tools,
        thoughts,
    });
    StreamAttemptOutcome::Finished
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn flatten_schema_inlines_defs_and_optional_enum_for_ollama() {
        let mut schema = json!({
            "type": "object",
            "$defs": {
                "TaskStatus": {
                    "oneOf": [
                        { "type": "string", "const": "pending", "description": "Queued." },
                        { "type": "string", "const": "in_progress", "description": "Active." },
                        { "type": "string", "const": "blocked", "description": "Waiting." }
                    ]
                }
            },
            "properties": {
                "id": {
                    "type": ["integer", "null"],
                    "format": "int64",
                    "default": null
                },
                "status": {
                    "anyOf": [
                        { "$ref": "#/$defs/TaskStatus" },
                        { "type": "null" }
                    ],
                    "default": null,
                    "description": "Task status"
                }
            }
        });

        flatten_schema_for_ollama(&mut schema);

        assert!(schema.get("$defs").is_none());
        assert_eq!(schema["properties"]["id"]["type"], json!("integer"));
        assert_eq!(schema["properties"]["id"]["format"], json!("int64"));
        assert!(schema["properties"]["id"].get("default").is_none());

        let status = &schema["properties"]["status"];
        assert_eq!(status["type"], json!("string"));
        assert_eq!(status["enum"], json!(["pending", "in_progress", "blocked"]));
        assert!(status.get("oneOf").is_none());
        assert!(status.get("anyOf").is_none());
        assert!(status.get("nullable").is_none());
        assert!(status.get("default").is_none());
    }

    fn assert_close(actual: &Value, expected: f64) {
        let a = actual.as_f64().unwrap();
        assert!((a - expected).abs() < 1e-6, "expected {expected}, got {a}");
    }

    #[test]
    fn build_payload_uses_defaults_when_preset_is_none() {
        let payload = build_payload("m", &[], "", 4096, None, None);
        let opts = &payload["options"];
        assert_eq!(opts["num_predict"], 16_384);
        assert_close(&opts["temperature"], 0.2);
        assert_close(&opts["repeat_penalty"], 1.05);
        assert_eq!(opts["num_batch"], 256);
    }

    #[test]
    fn build_payload_respects_preset_overrides() {
        let preset = ModelPreset {
            name: "test".into(),
            context: 4096,
            max_tool_output_size: 1024,
            base_url: None,
            api_model: None,
            num_predict: Some(512),
            temperature: Some(0.7),
            repeat_penalty: Some(1.3),
            num_batch: Some(128),
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        let opts = &payload["options"];
        assert_eq!(opts["num_predict"], 512);
        assert_close(&opts["temperature"], 0.7);
        assert_close(&opts["repeat_penalty"], 1.3);
        assert_eq!(opts["num_batch"], 128);
    }

    #[test]
    fn build_payload_clamps_out_of_range_values() {
        let preset = ModelPreset {
            name: "test".into(),
            context: 4096,
            max_tool_output_size: 1024,
            base_url: None,
            api_model: None,
            num_predict: Some(1),
            temperature: Some(99.0),
            repeat_penalty: Some(0.0),
            num_batch: Some(1),
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        let opts = &payload["options"];
        // temperature clamped to [0.0, 2.0]
        assert_close(&opts["temperature"], 2.0);
        // repeat_penalty clamped to min 0.1
        assert_close(&opts["repeat_penalty"], 0.1);
        // num_predict and num_batch pass through (u32 can't be negative)
        assert_eq!(opts["num_predict"], 1);
        assert_eq!(opts["num_batch"], 1);
    }

    #[test]
    fn build_payload_partial_preset_falls_back_per_field() {
        let preset = ModelPreset {
            name: "test".into(),
            context: 4096,
            max_tool_output_size: 1024,
            base_url: None,
            api_model: None,
            num_predict: Some(2048),
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        let opts = &payload["options"];
        assert_eq!(opts["num_predict"], 2048);
        // Unset fields fall back to defaults
        assert_close(&opts["temperature"], 0.2);
        assert_close(&opts["repeat_penalty"], 1.05);
        assert_eq!(opts["num_batch"], 256);
    }

    #[test]
    fn build_payload_emits_think_field() {
        let base = ModelPreset {
            name: "test".into(),
            context: 4096,
            max_tool_output_size: 1024,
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
        };

        // Omitted -> no `think` field in the payload.
        let payload = build_payload("m", &[], "", 4096, Some(&base), None);
        assert!(payload.get("think").is_none());

        // Bool on/off.
        let preset = ModelPreset {
            think: Some(ThinkValue::Bool(true)),
            ..base.clone()
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        assert_eq!(payload["think"], true);

        let preset = ModelPreset {
            think: Some(ThinkValue::Bool(false)),
            ..base.clone()
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        assert_eq!(payload["think"], false);

        // Named level string.
        let preset = ModelPreset {
            think: Some(ThinkValue::Level("high".into())),
            ..base
        };
        let payload = build_payload("m", &[], "", 4096, Some(&preset), None);
        assert_eq!(payload["think"], "high");
    }

    #[test]
    fn build_payload_appends_image_manifest_when_image_labels_present() {
        let single = vec![ChatMessage {
            images: Some(vec!["b64_a".into()]),
            image_labels: Some(vec!["i#1 · paste · paste_0001.png (640x480)".into()]),
            ..ChatMessage::new("user", "inspect this")
        }];
        let p_single = build_payload("m", &single, "", 4096, None, None);
        let content_single = p_single["messages"][0]["content"].as_str().unwrap();
        assert!(content_single.contains("inspect this"), "{content_single}");
        assert!(
            content_single.contains("[Attached image: i#1 · paste · paste_0001.png (640x480)]"),
            "{content_single}"
        );
        assert_eq!(p_single["messages"][0]["images"], json!(["b64_a"]));

        let multi = vec![ChatMessage {
            images: Some(vec!["b64_a".into(), "b64_b".into()]),
            image_labels: Some(vec![
                "i#1 · paste · paste_0001.png (640x480)".into(),
                "i#2 · import · file_0002.png (800x600)".into(),
            ]),
            ..ChatMessage::new("user", "compare")
        }];
        let p_multi = build_payload("m", &multi, "", 4096, None, None);
        let content_multi = p_multi["messages"][0]["content"].as_str().unwrap();
        assert!(
            content_multi.contains("[Attached images (in order):\n  1. i#1 · paste · paste_0001.png (640x480)\n  2. i#2 · import · file_0002.png (800x600)\n]"),
            "{content_multi}"
        );
    }

    #[test]
    fn retryable_parser_error_classifier_is_strict() {
        assert!(is_retryable_parser_error(
            "XML syntax error on line 11: unexpected EOF",
            false
        ));
        assert!(is_retryable_parser_error(
            "XML syntax error on line 14: unexpected EOF",
            true
        ));
        assert!(is_retryable_parser_error("EOF", false));
        assert!(is_retryable_parser_error("unexpected EOF", false));

        // Non-parser or post-done EOF errors must not retry.
        assert!(!is_retryable_parser_error("EOF", true));
        assert!(!is_retryable_parser_error("model 'qwen4' not found", false));
        assert!(!is_retryable_parser_error(
            "llama runner process has terminated: out of memory",
            false
        ));
    }

    #[test]
    fn retry_payload_bumps_low_temperature_without_mutating_prompt() {
        let base = json!({
            "model": "fabricaai/swift-qwen4-gsq:iq3_xxs-bf16",
            "messages": [{"role": "user", "content": "hello"}],
            "options": {"temperature": 0.2, "num_ctx": 32768}
        });

        let r1 = retry_payload_for_attempt(&base, 1);
        assert_eq!(r1["options"]["temperature"], 0.4);
        assert_eq!(r1["messages"], base["messages"]);

        let r2 = retry_payload_for_attempt(&base, 2);
        assert_eq!(r2["options"]["temperature"], 0.6);

        // Zero temperature also climbs cleanly.
        let zero = json!({
            "model": "m",
            "messages": [],
            "options": {"temperature": 0.0}
        });
        assert_eq!(
            retry_payload_for_attempt(&zero, 1)["options"]["temperature"],
            0.4
        );
        assert_eq!(
            retry_payload_for_attempt(&zero, 2)["options"]["temperature"],
            0.6
        );

        // High temperatures (>= 0.7) stay untouched.
        let high = json!({
            "model": "m",
            "messages": [],
            "options": {"temperature": 1.0}
        });
        assert_eq!(
            retry_payload_for_attempt(&high, 1)["options"]["temperature"],
            1.0
        );
    }

    #[tokio::test]
    async fn stream_chat_retries_qwen4_xml_and_eof_errors_and_succeeds() {
        use axum::{Router, extract::State, routing::post};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        type MockState = (Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<f64>>>);

        let calls = Arc::new(AtomicUsize::new(0));
        let seen_temps = Arc::new(std::sync::Mutex::new(Vec::<f64>::new()));

        let app = Router::new()
            .route(
                "/api/chat",
                post(
                    |State((calls, temps)): State<MockState>,
                     axum::Json(body): axum::Json<Value>| async move {
                        let n = calls.fetch_add(1, Ordering::SeqCst);
                        if let Some(t) = body.pointer("/options/temperature").and_then(Value::as_f64)
                        {
                            temps.lock().unwrap().push(t);
                        }
                        match n {
                            0 => concat!(
                                r#"{"message":{"role":"assistant","content":"","thinking":"step 1"},"done":false}"#,
                                "\n",
                                r#"{"error":"XML syntax error on line 11: unexpected EOF","done":false}"#,
                                "\n"
                            )
                            .to_string(),
                            1 => concat!(
                                r#"{"message":{"role":"assistant","content":"","thinking":"step 2"},"done":false}"#,
                                "\n",
                                r#"{"error":"EOF","done":false}"#,
                                "\n"
                            )
                            .to_string(),
                            _ => concat!(
                                r#"{"message":{"role":"assistant","content":"Recovered cleanly"},"done":false}"#,
                                "\n",
                                r#"{"done":true,"done_reason":"stop","prompt_eval_count":100,"eval_count":10}"#,
                                "\n"
                            )
                            .to_string(),
                        }
                    },
                ),
            )
            .with_state((calls.clone(), seen_temps.clone()));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let payload = json!({
            "model": "fabricaai/swift-qwen4-gsq:iq3_xxs-bf16",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "options": {"temperature": 0.2, "num_ctx": 32768}
        });
        stream_chat(Client::new(), format!("http://{addr}"), payload, None, tx).await;
        server.abort();

        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(*seen_temps.lock().unwrap(), vec![0.2, 0.4, 0.6]);

        let mut started_count = 0usize;
        let mut final_text = String::new();
        let mut saw_done = false;
        let mut saw_error = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::StreamStarted => {
                    started_count += 1;
                    final_text.clear();
                }
                EngineEvent::StreamChunk(c) => final_text.push_str(&c),
                EngineEvent::StreamDone { .. } => saw_done = true,
                EngineEvent::StreamError(_) => saw_error = true,
                _ => {}
            }
        }
        assert_eq!(started_count, 2, "each retry should emit StreamStarted");
        assert!(saw_done, "expected StreamDone after retry succeeded");
        assert!(!saw_error, "expected no StreamError after successful retry");
        assert_eq!(final_text, "Recovered cleanly");
    }

    #[tokio::test]
    async fn stream_chat_does_not_retry_non_parser_errors_and_stops_after_budget() {
        use axum::{Router, extract::State, routing::post};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        // Case 1: non-retryable error -> 1 attempt only.
        let calls1 = Arc::new(AtomicUsize::new(0));
        let app1 = Router::new()
            .route(
                "/api/chat",
                post(|State(calls): State<Arc<AtomicUsize>>| async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    r#"{"error":"model 'missing' not found","done":false}"#.to_string() + "\n"
                }),
            )
            .with_state(calls1.clone());
        let l1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a1 = l1.local_addr().unwrap();
        let s1 = tokio::spawn(async move {
            let _ = axum::serve(l1, app1).await;
        });
        let (tx1, mut rx1) = tokio::sync::mpsc::unbounded_channel();
        stream_chat(
            Client::new(),
            format!("http://{a1}"),
            json!({"model": "missing", "messages": [], "options": {"temperature": 0.2}}),
            None,
            tx1,
        )
        .await;
        s1.abort();
        assert_eq!(calls1.load(Ordering::SeqCst), 1);
        let mut saw_err1 = false;
        while let Ok(ev) = rx1.try_recv() {
            if matches!(ev, EngineEvent::StreamError(ref m) if m.contains("not found")) {
                saw_err1 = true;
            }
        }
        assert!(saw_err1);

        // Case 2: persistent XML error -> exhausts retries (1 + MAX_PARSER_ERROR_RETRIES) and emits StreamError.
        let calls2 = Arc::new(AtomicUsize::new(0));
        let app2 = Router::new()
            .route(
                "/api/chat",
                post(|State(calls): State<Arc<AtomicUsize>>| async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    r#"{"error":"XML syntax error on line 11: unexpected EOF","done":false}"#
                        .to_string()
                        + "\n"
                }),
            )
            .with_state(calls2.clone());
        let l2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a2 = l2.local_addr().unwrap();
        let s2 = tokio::spawn(async move {
            let _ = axum::serve(l2, app2).await;
        });
        let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel();
        stream_chat(
            Client::new(),
            format!("http://{a2}"),
            json!({"model": "qwen4", "messages": [], "options": {"temperature": 0.2}}),
            None,
            tx2,
        )
        .await;
        s2.abort();
        assert_eq!(calls2.load(Ordering::SeqCst), MAX_PARSER_ERROR_RETRIES + 1);
        let mut saw_err2 = false;
        while let Ok(ev) = rx2.try_recv() {
            if matches!(ev, EngineEvent::StreamError(ref m) if m.contains("XML syntax error")) {
                saw_err2 = true;
            }
        }
        assert!(saw_err2);
    }
}
