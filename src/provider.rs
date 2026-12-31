pub mod gemini;
pub mod ollama;

use crate::{
    config::{Config, EndpointSettings, dotenv_locations_hint},
    engine::{EngineEvent, TurnConfig},
    schema_utils,
    session::{ChatMessage, PinnedPage},
    tools,
};
use anyhow::Result;
use futures_util::{Stream, TryStreamExt};
use reqwest::{Client, RequestBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::VecDeque, fmt::Write as _, io, time::Duration};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::{
    codec::{FramedRead, LinesCodec, LinesCodecError},
    io::StreamReader,
};
use tracing::{error, info};

const RECENT_LINES_CAP: usize = 10;
const RECENT_LINE_MAX_CHARS: usize = 500;
const THINKING_TAIL_MAX_CHARS: usize = 300;

pub(crate) fn debug_dump_enabled(config: &Config) -> bool {
    config.app.debug || tracing::enabled!(tracing::Level::DEBUG)
}

pub(crate) fn write_debug_json_dump(
    history_dir: String,
    filename: &'static str,
    snapshot: Value,
) -> tokio::task::JoinHandle<()> {
    let bytes = serde_json::to_vec_pretty(&snapshot).unwrap_or_default();
    tokio::task::spawn_blocking(move || {
        let log_dir = crate::config::expand_tilde(&history_dir).join("logs");
        if let Err(e) = std::fs::create_dir_all(&log_dir) {
            tracing::warn!("Failed to create logs directory for {filename}: {e}");
            return;
        }
        let target = log_dir.join(filename);
        if let Err(e) = crate::tools::executor::utils::fs::atomic_write_file(&target, bytes) {
            tracing::warn!("Failed to write {filename}: {e}");
        }
    })
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        None => s.to_string(),
        Some((idx, _)) => format!("{}…", &s[..idx]),
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.is_empty() {
        return String::new();
    }
    match s.char_indices().rev().nth(max_chars - 1) {
        None | Some((0, _)) => s.to_string(),
        Some((idx, _)) => format!("…{}", &s[idx..]),
    }
}

/// Error-site metadata passed to [`StreamDiagnostics::emit_error`].
pub(crate) struct StreamErrorDetails<'a> {
    pub(crate) err: &'a str,
    pub(crate) raw_line: Option<&'a str>,
    pub(crate) tools: usize,
    pub(crate) done: Option<bool>,
    pub(crate) done_reason: Option<&'a str>,
    pub(crate) thinking_text: &'a str,
}

/// Tracks lightweight per-stream progress so provider errors emit consistent,
/// actionable diagnostics to both `archon.log` and the UI, and optionally
/// preserve the failing request under `<history_dir>/logs/last_error_payload.json`.
pub(crate) struct StreamDiagnostics {
    provider: Provider,
    model: String,
    url: String,
    chunks: usize,
    thinking_bytes: usize,
    content_bytes: usize,
    recent_lines: VecDeque<String>,
    debug_history_dir: Option<String>,
}

impl StreamDiagnostics {
    pub(crate) fn new(
        provider: Provider,
        model: impl Into<String>,
        url: impl Into<String>,
        debug_history_dir: Option<String>,
    ) -> Self {
        Self {
            provider,
            model: model.into(),
            url: url.into(),
            chunks: 0,
            thinking_bytes: 0,
            content_bytes: 0,
            recent_lines: VecDeque::with_capacity(RECENT_LINES_CAP),
            debug_history_dir,
        }
    }

    pub(crate) fn record_line(&mut self, line: &str) {
        self.chunks += 1;
        if self.recent_lines.len() == RECENT_LINES_CAP {
            self.recent_lines.pop_front();
        }
        self.recent_lines
            .push_back(truncate_chars(line, RECENT_LINE_MAX_CHARS));
    }

    pub(crate) fn record_thinking(&mut self, text: &str) {
        self.thinking_bytes += text.len();
    }

    pub(crate) fn record_content(&mut self, text: &str) {
        self.content_bytes += text.len();
    }

    pub(crate) fn format_ui_error(
        &self,
        err: &str,
        tools: usize,
        done: Option<bool>,
        done_reason: Option<&str>,
    ) -> String {
        let mut meta = format!(
            "model={}, chunks={}, thinking={}B, content={}B, tools={tools}",
            self.model, self.chunks, self.thinking_bytes, self.content_bytes
        );
        if let Some(d) = done {
            let _ = write!(meta, ", done={d}");
        }
        if let Some(reason) = done_reason {
            let _ = write!(meta, ", done_reason={reason}");
        }
        format!("{err}\n[{meta}]")
    }

    pub(crate) fn build_error_snapshot(
        &self,
        details: &StreamErrorDetails<'_>,
        payload: &Value,
    ) -> Value {
        let provider_name = match self.provider {
            Provider::Ollama => "ollama",
            Provider::Gemini => "gemini",
        };
        let thinking_tail = tail_chars(details.thinking_text, THINKING_TAIL_MAX_CHARS);
        let stripped_payload = strip_images_for_dump(self.provider, payload);
        json!({
            "provider": provider_name,
            "model": self.model,
            "url": self.url,
            "error": details.err,
            "raw_error_line": details.raw_line,
            "chunks": self.chunks,
            "thinking_bytes": self.thinking_bytes,
            "content_bytes": self.content_bytes,
            "tools": details.tools,
            "done": details.done,
            "done_reason": details.done_reason,
            "thinking_tail": thinking_tail,
            "recent_lines": self.recent_lines,
            "payload": stripped_payload,
        })
    }

    pub(crate) fn emit_error(
        &self,
        tx: &UnboundedSender<EngineEvent>,
        details: &StreamErrorDetails<'_>,
        payload: &Value,
    ) {
        let provider_name = match self.provider {
            Provider::Ollama => "ollama",
            Provider::Gemini => "gemini",
        };
        let thinking_tail = tail_chars(details.thinking_text, THINKING_TAIL_MAX_CHARS);
        let options = payload.get("options").unwrap_or(&Value::Null);
        let think_opt = payload.get("think").unwrap_or(&Value::Null);
        let raw_line_preview = details
            .raw_line
            .map(|l| truncate_chars(l, RECENT_LINE_MAX_CHARS));

        error!(
            "Provider stream error | provider={provider_name} model={} url={} error={:?} \
             chunks={} thinking_bytes={} content_bytes={} tools={} done={:?} \
             done_reason={:?} options={options} think={think_opt} \
             raw_line={raw_line_preview:?} thinking_tail={thinking_tail:?} recent_lines={:?}",
            self.model,
            self.url,
            details.err,
            self.chunks,
            self.thinking_bytes,
            self.content_bytes,
            details.tools,
            details.done,
            details.done_reason,
            self.recent_lines,
        );

        if let Some(ref history_dir) = self.debug_history_dir {
            let snapshot = self.build_error_snapshot(details, payload);
            write_debug_json_dump(history_dir.clone(), "last_error_payload.json", snapshot);
        }

        let ui_msg = self.format_ui_error(
            details.err,
            details.tools,
            details.done,
            details.done_reason,
        );
        let _ = tx.send(EngineEvent::StreamError(ui_msg));
    }
}

pub async fn open_line_stream(
    req: RequestBuilder,
) -> std::result::Result<
    impl Stream<Item = std::result::Result<String, LinesCodecError>> + Unpin,
    String,
> {
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            error!("HTTP Request failed: {e}");
            return Err(format!("Request failed: {e}"));
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        error!("API returned error status {status}: {text}");
        return Err(format!("HTTP {status}: {text}"));
    }

    info!("Stream connection established successfully.");
    let byte_stream = resp.bytes_stream().map_err(io::Error::other);
    Ok(FramedRead::new(
        StreamReader::new(byte_stream),
        LinesCodec::new_with_max_length(8 * 1024 * 1024),
    ))
}

fn inline_schema_refs(val: &mut Value, defs: &Map<String, Value>, depth: usize) {
    if depth > 16 {
        return;
    }
    match val {
        Value::Object(obj) => {
            if let Some(ref_str) = obj
                .remove("$ref")
                .and_then(|v| v.as_str().map(String::from))
                && let Some(name) = schema_utils::resolve_ref_name(&ref_str)
                && let Some(Value::Object(target_obj)) = defs.get(name).cloned()
            {
                for (k, v) in target_obj {
                    obj.entry(k).or_insert(v);
                }
            }
            for (k, v) in obj.iter_mut() {
                if (k == "properties" || k == "patternProperties") && v.is_object() {
                    if let Some(props) = v.as_object_mut() {
                        for prop_schema in props.values_mut() {
                            inline_schema_refs(prop_schema, defs, depth + 1);
                        }
                    }
                } else {
                    inline_schema_refs(v, defs, depth + 1);
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                inline_schema_refs(v, defs, depth + 1);
            }
        }
        _ => {}
    }
}

fn flatten_schema_node(val: &mut Value, strip_keys: &[&str], mark_nullable: bool) {
    match val {
        Value::Object(obj) => {
            for k in strip_keys {
                obj.remove(*k);
            }

            if let Some(s) = obj
                .remove("const")
                .and_then(|v| v.as_str().map(String::from))
            {
                obj.insert("type".into(), json!("string"));
                obj.insert("enum".into(), json!([s]));
            }

            if let Some(Value::Array(types)) = obj.get("type").cloned() {
                let orig_len = types.len();
                let mut non_null: Vec<Value> = types
                    .into_iter()
                    .filter(|t| t.as_str() != Some("null"))
                    .collect();
                let had_null = non_null.len() < orig_len;
                if non_null.len() == 1
                    && let Some(first) = non_null.pop()
                {
                    obj.insert("type".into(), first);
                    if had_null {
                        if mark_nullable {
                            obj.insert("nullable".into(), Value::Bool(true));
                        }
                        if obj.get("default") == Some(&Value::Null) {
                            obj.remove("default");
                        }
                    }
                }
            }

            // Loop so nested wrappers like `anyOf: [{ oneOf: [...] }, { type: "null" }]`
            // (emitted by schemars for `Option<Enum>` with variant doc comments)
            // unwrap `anyOf` and then immediately flatten the exposed `oneOf`.
            for _ in 0..4 {
                let mut changed = false;
                for key in ["anyOf", "oneOf"] {
                    let Some(Value::Array(variants)) = obj.get(key).cloned() else {
                        continue;
                    };
                    let orig_len = variants.len();
                    let non_null: Vec<Value> = variants
                        .into_iter()
                        .filter(|i| {
                            i.get("type").and_then(Value::as_str) != Some("null")
                                && i.get("const") != Some(&Value::Null)
                        })
                        .collect();
                    let had_null = non_null.len() < orig_len;

                    let replaced =
                        if let Some(enum_vals) = schema_utils::extract_enum_strings(&non_null) {
                            obj.insert("type".into(), json!("string"));
                            obj.insert(
                                "enum".into(),
                                Value::Array(enum_vals.into_iter().map(Value::String).collect()),
                            );
                            true
                        } else if non_null.len() == 1
                            && let Some(Value::Object(inner)) = non_null.into_iter().next()
                        {
                            for (k, v) in inner {
                                if !strip_keys.contains(&k.as_str()) {
                                    obj.entry(k).or_insert(v);
                                }
                            }
                            true
                        } else {
                            false
                        };

                    if replaced {
                        obj.remove(key);
                        if had_null {
                            if mark_nullable {
                                obj.insert("nullable".into(), Value::Bool(true));
                            }
                            if obj.get("default") == Some(&Value::Null) {
                                obj.remove("default");
                            }
                        }
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            for (k, v) in obj.iter_mut() {
                if (k == "properties" || k == "patternProperties") && v.is_object() {
                    // Keys here are property names, not schema keywords.
                    if let Some(props) = v.as_object_mut() {
                        for prop_schema in props.values_mut() {
                            flatten_schema_node(prop_schema, strip_keys, mark_nullable);
                        }
                    }
                } else {
                    flatten_schema_node(v, strip_keys, mark_nullable);
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                flatten_schema_node(v, strip_keys, mark_nullable);
            }
        }
        _ => {}
    }
}

pub(crate) fn flatten_tool_schema(val: &mut Value, strip_keys: &[&str], mark_nullable: bool) {
    let root_defs = schema_utils::take_root_defs(val);
    if !root_defs.is_empty() {
        inline_schema_refs(val, &root_defs, 0);
    }
    flatten_schema_node(val, strip_keys, mark_nullable);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    Ollama,
    Gemini,
}

impl Provider {
    pub fn from_model(model: &str) -> Self {
        let m = model.trim();
        if m.starts_with("gemini-") || m.starts_with("models/gemini-") {
            Self::Gemini
        } else {
            Self::Ollama
        }
    }

    pub fn endpoint<'a>(&self, config: &'a Config) -> &'a EndpointSettings {
        match self {
            Self::Ollama => &config.ollama,
            Self::Gemini => &config.gemini,
        }
    }

    pub fn build_client(&self, config: &Config) -> Result<Client> {
        let ep = self.endpoint(config);
        Ok(Client::builder()
            .connect_timeout(Duration::from_secs(ep.status_timeout.max(5)))
            .read_timeout(Duration::from_secs(ep.chat_timeout))
            .build()?)
    }

    pub fn fallback_ctx(&self) -> u32 {
        match self {
            Self::Ollama => 32_768,
            Self::Gemini => 1_048_576,
        }
    }

    pub fn fallback_max_tool_output(&self) -> usize {
        match self {
            Self::Ollama => 131_072,
            Self::Gemini => 524_288,
        }
    }

    pub async fn run_preflight(&self, model: &str, config: &Config) -> Result<()> {
        match self {
            Self::Ollama => ollama::run_preflight(model, config).await,
            Self::Gemini => gemini::run_preflight(model, config).await,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_turn_payload(
        &self,
        model: &str,
        config: &Config,
        messages: Vec<ChatMessage>,
        turn: &TurnConfig,
        session_id: Option<&str>,
        session_tools: &tools::SessionToolState,
        pinned_pages: &[PinnedPage],
    ) -> Value {
        let active_skill = turn.skill.name.as_deref();
        let skill_args = turn.skill.args.as_deref();
        let raw_skill_args = turn.skill.raw_args.as_deref();

        let tools_schema = turn
            .enable_tools
            .then(|| tools::TurnToolSet::new(config, session_tools, active_skill).schemas())
            .filter(|t| !t.is_empty());

        let effective_system_prompt = crate::skills::compose_system_prompt_for_session(
            &turn.system_prompt,
            active_skill,
            skill_args,
            raw_skill_args,
            &turn.skill.inputs,
            config,
            turn.enable_tools,
            session_tools,
            pinned_pages,
            session_id,
        );

        let mut sanitized_messages = sanitize_messages_for_turn(messages);
        if let Some(plan_block) =
            active_plan_block_for_turn(config, turn, session_id, session_tools)
        {
            append_ephemeral_tail_block(&mut sanitized_messages, plan_block);
        }
        for block in ephemeral_attachment_blocks_for_turn(turn, session_id) {
            append_ephemeral_tail_block(&mut sanitized_messages, block);
        }

        match self {
            Self::Ollama => ollama::build_payload(
                model,
                &sanitized_messages,
                &effective_system_prompt,
                turn.num_ctx,
                config.find_model(model),
                tools_schema,
            ),
            Self::Gemini => {
                gemini::build_payload(&sanitized_messages, &effective_system_prompt, tools_schema)
            }
        }
    }

    async fn stream_payload(
        &self,
        client: Client,
        model: String,
        config: Config,
        payload: Value,
        tx: UnboundedSender<EngineEvent>,
    ) {
        let debug_history_dir = debug_dump_enabled(&config).then(|| config.app.history_dir.clone());
        match self {
            Self::Ollama => {
                let base_url = config.ollama_base_url(&model).to_string();
                ollama::stream_chat(client, base_url, payload, debug_history_dir, tx).await;
            }
            Self::Gemini => {
                let Some(api_key) = config.gemini.resolve_api_key() else {
                    let _ = tx.send(EngineEvent::StreamError(
                        format!(
                            "Missing Gemini API key. Set GEMINI_API_KEY in one of these .env files: {}, or set `gemini.api_key` in config.toml.",
                            dotenv_locations_hint()
                        ),
                    ));
                    return;
                };
                let api_model = config.effective_api_model(&model);
                gemini::stream_chat(
                    client,
                    config.gemini.base_url,
                    api_key,
                    api_model,
                    payload,
                    debug_history_dir,
                    tx,
                )
                .await;
            }
        }
    }

    fn build_oneshot_payload(
        &self,
        model: &str,
        config: &Config,
        num_ctx: u32,
        system_prompt: &str,
        messages: &[ChatMessage],
    ) -> Value {
        match self {
            Self::Ollama => ollama::build_payload(
                model,
                messages,
                system_prompt,
                num_ctx,
                config.find_model(model),
                None,
            ),
            Self::Gemini => gemini::build_payload(messages, system_prompt, None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn complete_oneshot_messages(
        &self,
        client: Client,
        model: String,
        config: Config,
        num_ctx: u32,
        system_prompt: &str,
        messages: &[ChatMessage],
    ) -> std::result::Result<(String, u64, u64), String> {
        let payload = self.build_oneshot_payload(&model, &config, num_ctx, system_prompt, messages);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        self.stream_payload(client, model, config, payload, tx)
            .await;

        let mut text = String::new();
        let mut prompt_tokens = 0u64;
        let mut eval_tokens = 0u64;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::StreamStarted => text.clear(),
                EngineEvent::StreamChunk(c) => text.push_str(&c),
                EngineEvent::StreamError(e) => return Err(e),
                EngineEvent::StreamDone {
                    prompt_tokens: pt,
                    eval_tokens: et,
                    ..
                } => {
                    prompt_tokens = pt;
                    eval_tokens = et;
                    break;
                }
                _ => {}
            }
        }
        Ok((text, prompt_tokens, eval_tokens))
    }

    pub async fn complete_oneshot(
        &self,
        client: Client,
        model: String,
        config: Config,
        num_ctx: u32,
        system_prompt: &str,
        user_prompt: String,
    ) -> std::result::Result<(String, u64, u64), String> {
        let messages = [ChatMessage::new("user", user_prompt)];
        self.complete_oneshot_messages(client, model, config, num_ctx, system_prompt, &messages)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn complete_oneshot_with_image(
        &self,
        client: Client,
        model: String,
        config: Config,
        num_ctx: u32,
        system_prompt: &str,
        user_prompt: String,
        images_b64: Vec<String>,
    ) -> std::result::Result<(String, u64, u64), String> {
        let images: Vec<String> = images_b64
            .into_iter()
            .filter(|img| !img.is_empty())
            .collect();
        let messages = [ChatMessage {
            images: (!images.is_empty()).then_some(images),
            ..ChatMessage::new("user", user_prompt)
        }];
        self.complete_oneshot_messages(client, model, config, num_ctx, system_prompt, &messages)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn condense_tool_output(
        &self,
        client: Client,
        model: String,
        config: Config,
        num_ctx: u32,
        max_size: usize,
        tool_name: &str,
        tool_summary: &str,
        user_query: &str,
        guide_prompt: Option<&str>,
        truncated_output: &str,
    ) -> std::result::Result<String, String> {
        let system_prompt = "You are a precise technical output condenser. Summarize and extract the most relevant information, key findings, file paths, code signatures, error messages, and data from the following tool output so the assistant can continue its task without losing critical details. Be concise, well-structured, and omit repetitive noise.";
        let query_ctx = if user_query.trim().is_empty() {
            String::new()
        } else {
            format!("User's current goal/prompt:\n{user_query}\n\n")
        };
        let guide_ctx = match guide_prompt.map(str::trim).filter(|g| !g.is_empty()) {
            Some(g) => format!("Specific user instructions for condensing this output:\n{g}\n\n"),
            None => String::new(),
        };
        let prompt = format!(
            "{query_ctx}{guide_ctx}Tool executed: {tool_summary} (tool: {tool_name})\nOutput limit applied: {max_size} bytes.\n\nPlease condense the following output into a focused summary preserving all essential technical details:\n\n<truncated_tool_output>\n{truncated_output}\n</truncated_tool_output>"
        );

        let (condensed, _, _) = self
            .complete_oneshot(client, model, config, num_ctx, system_prompt, prompt)
            .await?;
        if condensed.trim().is_empty() {
            return Err("Model returned an empty summary while condensing tool output.".into());
        }
        Ok(condensed)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn compact_conversation(
        &self,
        client: Client,
        model: String,
        config: Config,
        num_ctx: u32,
        messages: &[ChatMessage],
        custom_instructions: Option<&str>,
        generate_state_anchor: bool,
    ) -> std::result::Result<(String, u64, u64), String> {
        let anchor_instruction = if generate_state_anchor {
            "\n\nBefore the summary, start with a `## State Anchor` section containing:\n- **Active task**: What the user is currently working on.\n- **Key files**: Exact file paths that have been read, modified, or are relevant.\n- **Decisions made**: Architectural choices, trade-offs accepted, approaches rejected (with brief rationale).\n- **Pending work**: Unfinished steps, open questions, immediate next actions."
        } else {
            ""
        };

        let system_prompt = format!(
            "You are a precise conversation context compactor for an AI coding assistant. \
             Summarize the conversation history into a dense, structured technical checkpoint \
             that replaces the prior messages without losing critical context.\
{anchor_instruction}\
\nIn the summary body, preserve:\n1. User goals, requirements, and explicit preferences.\
2. Key architectural decisions, findings, and root causes.\
3. Exact file paths, function/type signatures, and modifications made or planned.\
4. Tool call names and their key arguments (so the model knows what was queried).\
5. Error messages and their resolutions.\
6. Unresolved issues and immediate next steps.\
\nOmit or heavily condense:\n- The model's step-by-step reasoning process.\
- Redundant restatements of information.\
- Exploratory turns that were superseded by later results.\
\nBe concise, factual, and well-structured. Use markdown headings and bullet points."
        );

        let mut transcript = String::new();
        for (idx, m) in sanitize_messages_for_turn(messages.to_vec())
            .iter()
            .enumerate()
        {
            let _ = writeln!(transcript, "--- Message #{} ({}) ---", idx + 1, m.role);
            if !m.content.trim().is_empty() {
                let _ = writeln!(transcript, "{}", m.content);
            }
            if let Some(ref calls) = m.tool_calls {
                for c in calls {
                    let _ = writeln!(
                        transcript,
                        "Tool Call: {}({})",
                        c.function.name, c.function.arguments
                    );
                }
            }
            let _ = writeln!(transcript);
        }

        let guide_ctx = match custom_instructions.map(str::trim).filter(|g| !g.is_empty()) {
            Some(g) => format!("Additional user instructions for this compaction:\n{g}\n\n"),
            None => String::new(),
        };

        let prompt = format!(
            "{guide_ctx}Please compact the following conversation transcript into a dense context checkpoint:\n\n<conversation_transcript>\n{transcript}</conversation_transcript>"
        );

        let (summary, prompt_tokens, eval_tokens) = self
            .complete_oneshot(client, model, config, num_ctx, &system_prompt, prompt)
            .await?;
        if summary.trim().is_empty() {
            return Err("Model returned an empty summary while compacting conversation.".into());
        }
        Ok((summary, prompt_tokens, eval_tokens))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn stream_turn(
        &self,
        client: Client,
        model: String,
        config: Config,
        messages: Vec<ChatMessage>,
        turn: TurnConfig,
        session_id: Option<String>,
        session_tools: tools::SessionToolState,
        pinned_pages: Vec<PinnedPage>,
        tx: UnboundedSender<EngineEvent>,
    ) {
        let payload = self.build_turn_payload(
            &model,
            &config,
            messages,
            &turn,
            session_id.as_deref(),
            &session_tools,
            &pinned_pages,
        );

        // Snapshot the latest turn's wire payload to
        // `<history_dir>/logs/last_payload.json` (images stripped) so it can be
        // inspected without polluting `archon.log`. Gated on config debug flag or
        // `RUST_LOG=debug` so there is zero clone, serialization, or disk I/O
        // under default settings.
        if debug_dump_enabled(&config) {
            let snapshot = strip_images_for_dump(*self, &payload);
            write_debug_json_dump(
                config.app.history_dir.clone(),
                "last_payload.json",
                snapshot,
            );
        }

        self.stream_payload(client, model, config, payload, tx)
            .await;
    }
}

/// Returns a cloned copy of `payload` with all base64 image data removed so the
/// on-disk debug snapshot stays human-readable. The live wire payload is never
/// mutated — only the clone is stripped.
///
/// - Ollama: drops the `"images"` field from every object in `payload["messages"]`.
/// - Gemini: retains only parts without `"inlineData"` in every `parts` array
///   under `payload["contents"]`.
fn strip_images_for_dump(provider: Provider, payload: &Value) -> Value {
    let mut clone = payload.clone();
    match provider {
        Provider::Ollama => {
            if let Some(msgs) = clone.get_mut("messages").and_then(Value::as_array_mut) {
                for msg in msgs.iter_mut() {
                    if let Some(obj) = msg.as_object_mut() {
                        obj.remove("images");
                    }
                }
            }
        }
        Provider::Gemini => {
            if let Some(contents) = clone.get_mut("contents").and_then(Value::as_array_mut) {
                for content in contents.iter_mut() {
                    if let Some(parts) = content.get_mut("parts").and_then(Value::as_array_mut) {
                        parts.retain(|part| part.get("inlineData").is_none());
                    }
                }
            }
        }
    }
    clone
}

pub fn sanitize_messages_for_turn(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());

    for m in messages {
        match m.role.as_str() {
            "assistant" => {
                let has_content = !m.content.trim().is_empty();
                let has_tools = m.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
                let has_thoughts = m.thoughts.as_ref().is_some_and(|t| !t.is_empty());

                if has_content || has_tools || has_thoughts {
                    out.push(m);
                }
            }
            "local" if m.include_in_context => {
                let body = match m.tool_name {
                    Some(ref label) => {
                        format!(
                            "<tool_output tool=\"{label}\">\n{}\n</tool_output>",
                            m.content
                        )
                    }
                    None => format!(
                        "<shell_command_output>\n{}\n</shell_command_output>",
                        m.content
                    ),
                };
                out.push(ChatMessage::new("user", body));
            }
            "hook" if m.include_in_context => {
                let label = m.tool_name.as_deref().unwrap_or("hook");
                out.push(ChatMessage::new(
                    "user",
                    format!(
                        "<hook_output tool=\"{label}\">\n{}\n</hook_output>",
                        m.content
                    ),
                ));
            }
            "local" | "hook" | "error" => {}
            _ => out.push(m),
        }
    }

    out
}

pub(crate) fn active_plan_block_for_turn(
    config: &Config,
    turn: &TurnConfig,
    session_id: Option<&str>,
    session_tools: &tools::SessionToolState,
) -> Option<String> {
    let sid = session_id?;
    if !turn.enable_tools
        || !tools::is_tool_enabled_for_turn(
            "plan",
            config,
            session_tools,
            turn.skill.name.as_deref(),
        )
    {
        return None;
    }
    let ask_user_enabled = tools::is_tool_enabled_for_turn(
        tools::ASK_USER_NAME,
        config,
        session_tools,
        turn.skill.name.as_deref(),
    );
    tools::plan::format_active_plan_for_prompt(config, sid, ask_user_enabled)
}

/// Builds ephemeral session attachment catalog blocks (`<session_files>`,
/// `<session_videos>`, `<session_audio>`) appended to the tail of the message
/// list so mid-session attaches never invalidate the system-prompt KV cache.
/// Shared by `Provider::build_turn_payload` and `context_tokens` estimation.
pub(crate) fn ephemeral_attachment_blocks_for_turn(
    turn: &TurnConfig,
    session_id: Option<&str>,
) -> Vec<String> {
    let Some(sid) = session_id else {
        return Vec::new();
    };
    let mut blocks = Vec::new();
    if turn.enable_tools {
        if let Some(files_block) = crate::file_registry::format_session_files_for_prompt(sid) {
            blocks.push(files_block);
        }
        if let Some(videos_block) = crate::video_registry::format_session_videos_for_prompt(sid) {
            blocks.push(videos_block);
        }
        if let Some(audio_block) = crate::audio_registry::format_session_audio_for_prompt(sid) {
            blocks.push(audio_block);
        }
    } else {
        // When tools are off, inline-pinned files are already in `<pinned_files>`.
        // Still mention ref-only attached files/dirs so the model knows they exist.
        let ref_only: Vec<_> = crate::file_registry::list_session_files(sid)
            .into_iter()
            .filter(|e| {
                (e.is_dir && e.path.is_dir()) || (!e.is_dir && !e.inline_pinned && e.path.is_file())
            })
            .collect();
        if !ref_only.is_empty() {
            use std::fmt::Write as _;
            let mut out = String::from(
                "<session_files>\nAttached as ref-only (tools are currently disabled — enable tools or pin inline in State > Context to read their contents):\n",
            );
            for e in ref_only {
                let kind = if e.is_dir { "dir" } else { "ref" };
                let _ = writeln!(out, "- `{}` [{kind}] `{}`", e.handle(), e.name);
            }
            out.push_str("</session_files>");
            blocks.push(out);
        }
    }
    blocks
}

/// Appends an ephemeral block (such as `<plan>`) to the tail of the sanitized
/// message list without breaking provider role alternation:
/// - If the last message is `user` or `tool`, appends to its content.
/// - Otherwise (empty history or trailing `assistant`), pushes a `user` message.
fn append_ephemeral_tail_block(messages: &mut Vec<ChatMessage>, block: String) {
    if block.trim().is_empty() {
        return;
    }
    if let Some(last) = messages
        .last_mut()
        .filter(|m| matches!(m.role.as_str(), "user" | "tool"))
    {
        if last.content.trim().is_empty() {
            last.content = block;
        } else {
            last.content.push_str("\n\n");
            last.content.push_str(&block);
        }
    } else {
        messages.push(ChatMessage::new("user", block));
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn strip_images_for_dump_removes_ollama_image_fields() {
        let payload = json!({
            "model": "qwen",
            "messages": [
                { "role": "system", "content": "sys" },
                { "role": "user", "content": "hi", "images": ["aGVsbG8=", "d29ybGQ="] },
                { "role": "assistant", "content": "hello" }
            ]
        });

        let stripped = strip_images_for_dump(Provider::Ollama, &payload);

        // `images` removed from every message object.
        for msg in stripped["messages"].as_array().unwrap() {
            assert!(
                msg.get("images").is_none(),
                "expected images stripped: {msg:?}"
            );
        }
        // Other fields untouched.
        assert_eq!(stripped["model"], "qwen");
        assert_eq!(stripped["messages"][1]["content"], "hi");

        // The original wire payload is not mutated.
        assert_eq!(
            payload["messages"][1]["images"].as_array().unwrap().len(),
            2
        );
    }

    #[test]
    fn strip_images_for_dump_removes_gemini_inline_data_parts() {
        let payload = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        { "text": "describe this" },
                        { "inlineData": { "mimeType": "image/png", "data": "aGVsbG8=" } }
                    ]
                },
                { "role": "model", "parts": [{ "text": "ok" }] }
            ]
        });

        let stripped = strip_images_for_dump(Provider::Gemini, &payload);

        // inlineData parts removed; text parts retained.
        let user_parts = stripped["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(user_parts.len(), 1);
        assert_eq!(user_parts[0]["text"], "describe this");
        assert!(
            stripped["contents"][1]["parts"][0]
                .get("inlineData")
                .is_none()
        );

        // The original wire payload is not mutated.
        assert_eq!(payload["contents"][0]["parts"].as_array().unwrap().len(), 2);
    }

    fn assert_schema_is_flat(tool_name: &str, provider: &str, val: &Value, path: &str) {
        match val {
            Value::Object(obj) => {
                for forbidden in ["$defs", "definitions", "$ref", "oneOf", "anyOf", "const"] {
                    assert!(
                        !obj.contains_key(forbidden),
                        "{provider} schema for '{tool_name}' still contains '{forbidden}' at {path}: {obj:?}"
                    );
                }
                if let Some(ty) = obj.get("type") {
                    assert!(
                        !ty.is_array(),
                        "{provider} schema for '{tool_name}' still has array 'type' at {path}: {ty:?}"
                    );
                }
                for (k, v) in obj {
                    if (k == "properties" || k == "patternProperties") && v.is_object() {
                        if let Some(props) = v.as_object() {
                            for (prop_name, prop_schema) in props {
                                assert_schema_is_flat(
                                    tool_name,
                                    provider,
                                    prop_schema,
                                    &format!("{path}.{k}.{prop_name}"),
                                );
                            }
                        }
                    } else {
                        assert_schema_is_flat(tool_name, provider, v, &format!("{path}.{k}"));
                    }
                }
            }
            Value::Array(arr) => {
                for (idx, item) in arr.iter().enumerate() {
                    assert_schema_is_flat(tool_name, provider, item, &format!("{path}[{idx}]"));
                }
            }
            _ => {}
        }
    }

    #[test]
    fn all_registered_tools_flatten_cleanly_for_ollama_and_gemini() {
        let mut all_names: Vec<String> = tools::ALL_TOOL_NAMES
            .iter()
            .map(|&s| s.to_string())
            .collect();
        all_names.push(tools::LOAD_TOOLS_NAME.to_string());
        let expected_count = all_names.len();
        let raw_schemas = tools::schemas_for_tool_names(&all_names);
        assert_eq!(raw_schemas.len(), expected_count);

        let ollama_payload =
            ollama::build_payload("test-model", &[], "", 4096, None, Some(raw_schemas.clone()));
        let ollama_tools = ollama_payload["tools"].as_array().unwrap();
        assert_eq!(ollama_tools.len(), expected_count);

        for t in ollama_tools {
            let name = t["function"]["name"].as_str().unwrap();
            let params = &t["function"]["parameters"];
            assert_schema_is_flat(name, "ollama", params, "parameters");
        }

        let gemini_payload = gemini::build_payload(&[], "", Some(raw_schemas));
        let gemini_decls = gemini_payload["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap();
        assert_eq!(gemini_decls.len(), expected_count);

        for decl in gemini_decls {
            let name = decl["name"].as_str().unwrap();
            let params = &decl["parameters"];
            assert_schema_is_flat(name, "gemini", params, "parameters");
        }

        // Spot-check key tools for exact flattened shapes.
        let find_ollama = |name: &str| {
            ollama_tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .map(|t| &t["function"]["parameters"])
                .unwrap()
        };
        let find_gemini = |name: &str| {
            gemini_decls
                .iter()
                .find(|d| d["name"] == name)
                .map(|d| &d["parameters"])
                .unwrap()
        };

        for tool_name in ["plan", "todo"] {
            for (provider, params) in [
                ("ollama", find_ollama(tool_name)),
                ("gemini", find_gemini(tool_name)),
            ] {
                let props = &params["properties"];
                assert!(
                    props.get("title").is_some(),
                    "{provider} {tool_name} missing title"
                );
                assert_eq!(
                    props["action"]["enum"],
                    json!(["list", "add", "update", "remove", "clear"]),
                    "{provider} {tool_name} action enum"
                );

                // `plan` is a status-free ordered queue; only `todo` exposes a status field.
                if tool_name == "todo" {
                    let expected_statuses = json!(["pending", "in_progress", "blocked"]);
                    assert_eq!(
                        props["status"]["type"],
                        json!("string"),
                        "{provider} {tool_name} status type"
                    );
                    assert_eq!(
                        props["status"]["enum"], expected_statuses,
                        "{provider} {tool_name} status enum"
                    );
                    assert_eq!(
                        props["tasks"]["items"]["properties"]["status"]["enum"], expected_statuses,
                        "{provider} {tool_name} tasks[].status enum"
                    );
                    if provider == "gemini" {
                        assert_eq!(props["status"]["nullable"], json!(true));
                    }
                } else {
                    assert!(
                        props.get("status").is_none(),
                        "{provider} plan should not expose a status field"
                    );
                    assert!(
                        props["tasks"]["items"]["properties"]
                            .get("status")
                            .is_none(),
                        "{provider} plan tasks[] should not expose a status field"
                    );
                }
            }
        }

        for (provider, params) in [
            ("ollama", find_ollama("browser")),
            ("gemini", find_gemini("browser")),
        ] {
            assert_eq!(
                params["properties"]["source"]["type"],
                json!("string"),
                "{provider} browser.source type"
            );
            assert_eq!(
                params["properties"]["source"]["enum"],
                json!(["clipboard"]),
                "{provider} browser.source enum"
            );
        }

        for (provider, params) in [
            ("ollama", find_ollama("repo_map")),
            ("gemini", find_gemini("repo_map")),
        ] {
            assert_eq!(
                params["properties"]["action"]["type"],
                json!("string"),
                "{provider} repo_map.action type"
            );
            assert_eq!(
                params["properties"]["action"]["enum"],
                json!(["map", "tree", "definition", "references"]),
                "{provider} repo_map.action enum"
            );
        }

        for (provider, params) in [
            ("ollama", find_ollama("skill")),
            ("gemini", find_gemini("skill")),
        ] {
            let arg_props = &params["properties"]["args"]["items"]["properties"];
            assert!(
                arg_props.get("type").is_some(),
                "{provider} skill.args[].type missing"
            );
            assert!(
                arg_props.get("default").is_some(),
                "{provider} skill.args[].default missing"
            );
        }

        for (provider, params) in [
            ("ollama", find_ollama("edit_file")),
            ("gemini", find_gemini("edit_file")),
        ] {
            let hunk_props = &params["properties"]["edits"]["items"]["properties"];
            assert_eq!(
                hunk_props["search_string"]["type"],
                json!("string"),
                "{provider} edit_file search_string"
            );
            assert_eq!(
                hunk_props["replace_string"]["type"],
                json!("string"),
                "{provider} edit_file replace_string"
            );
        }
    }

    #[test]
    fn plan_is_appended_to_payload_tail_and_keeps_prefix_stable() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let session_id = "test_plan_kv_cache";

        let ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.into()),
            session_tools: tools::SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Step one".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        let turn = TurnConfig {
            system_prompt: "Base system prompt.".into(),
            num_ctx: 32_768,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        };
        let st = tools::SessionToolState::default();
        let history = vec![
            ChatMessage::new("user", "Initial question"),
            ChatMessage::new("assistant", "Initial answer"),
            ChatMessage::new("user", "Next step"),
        ];

        // 1. Ollama: system message and prior messages stay free of `<plan>`; tail carries it.
        let p1 = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            history.clone(),
            &turn,
            Some(session_id),
            &st,
            &[],
        );
        let msgs1 = p1["messages"].as_array().unwrap();
        assert!(!msgs1[0]["content"].as_str().unwrap().contains("<plan>"));
        assert!(!msgs1[1]["content"].as_str().unwrap().contains("<plan>"));
        let tail1 = msgs1.last().unwrap()["content"].as_str().unwrap();
        assert!(tail1.starts_with("Next step\n\n"));
        assert!(tail1.contains("<plan>") && tail1.contains("Step one"));

        // Mutate the plan and rebuild: prefix (system + prior messages) must be byte-identical.
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Step two".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        let p2 = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            history.clone(),
            &turn,
            Some(session_id),
            &st,
            &[],
        );
        let msgs2 = p2["messages"].as_array().unwrap();
        assert_eq!(&msgs1[..msgs1.len() - 1], &msgs2[..msgs2.len() - 1]);
        let tail2 = msgs2.last().unwrap()["content"].as_str().unwrap();
        // Only the current (first) task is rendered; "Step two" is queued behind it.
        assert!(
            tail2.contains("Step one"),
            "expected current task in tail: {tail2}"
        );
        assert!(
            !tail2.contains("Step two"),
            "should not show non-current tasks: {tail2}"
        );
        assert!(
            tail2.contains("task 1 of 2"),
            "expected remaining count hint: {tail2}"
        );

        // 2. Gemini mid-tool-loop: `<plan>` merges into the trailing `functionResponse` output,
        //    preserving role alternation (`model` -> `user` with `functionResponse`).
        let tool_history = vec![
            ChatMessage::new("user", "Inspect Cargo.toml"),
            ChatMessage {
                tool_calls: Some(vec![tools::ToolCall {
                    function: tools::ToolFunction {
                        name: "read_file".into(),
                        arguments: json!({ "file_path": "Cargo.toml" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool("read_file", "[package]\nname = \"archon\"", false, false),
        ];
        let g = Provider::Gemini.build_turn_payload(
            "gemini-4-hydrogen",
            &cfg,
            tool_history,
            &turn,
            Some(session_id),
            &st,
            &[],
        );
        assert!(
            !g["systemInstruction"]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains("<plan>")
        );
        let contents = g["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        let fn_out = contents[2]["parts"][0]["functionResponse"]["response"]["output"]
            .as_str()
            .unwrap();
        assert!(fn_out.contains("name = \"archon\""));
        assert!(fn_out.contains("<plan>") && fn_out.contains("Step one"));
    }

    // ---------------------------------------------------------------------------
    // KV-cache prefix-stability harness (Tier 1)
    //
    // Invariant under test: the tokenized prefix a provider caches — the system
    // prompt plus all history except the newest message — must be byte-identical
    // across consecutive turns. Any volatile state composed into that prefix (the
    // original `<plan>` bug) silently forces a full re-tokenize of the prompt.
    // Ephemeral, per-turn blocks are only allowed to live in the final message.
    // ---------------------------------------------------------------------------

    /// Extracts the KV-cache-relevant prefix from a built payload in a
    /// provider-agnostic shape so Ollama and Gemini results can be compared:
    /// - Ollama: `messages[0..len-1]` (index 0 is the `system` message).
    /// - Gemini: `systemInstruction` + `contents[0..len-1]`.
    ///
    /// The final message/content entry is deliberately excluded — that is where
    /// ephemeral per-turn blocks (e.g. `<plan>`) are allowed to live without
    /// invalidating the cached prefix.
    fn canonical_prefix(payload: &Value) -> Value {
        if let Some(messages) = payload.get("messages").and_then(Value::as_array) {
            let keep = messages.len().saturating_sub(1);
            let prefix: Vec<Value> = messages.iter().take(keep).cloned().collect();
            return json!({ "provider": "ollama", "prefix": prefix });
        }
        if payload.get("contents").is_some() || payload.get("systemInstruction").is_some() {
            let system = payload
                .get("systemInstruction")
                .cloned()
                .unwrap_or(Value::Null);
            let contents = payload
                .get("contents")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let keep = contents.len().saturating_sub(1);
            let prefix: Vec<Value> = contents.into_iter().take(keep).collect();
            return json!({ "provider": "gemini", "system": system, "prefix": prefix });
        }
        panic!(
            "canonical_prefix: unrecognized payload shape (expected `messages[]` or `contents[]`)"
        );
    }

    fn short_json(v: &Value) -> String {
        let s = v.to_string();
        if s.chars().count() <= 240 {
            s
        } else {
            format!("{}…", s.chars().take(240).collect::<String>())
        }
    }

    /// Human-readable description of the first difference between two canonical
    /// prefixes, used to point at the offending section on a failed assertion.
    fn prefix_diff(base: &Value, mutated: &Value) -> String {
        let mut out = String::new();
        if base.get("system").is_some() || mutated.get("system").is_some() {
            let bs = base.get("system").cloned().unwrap_or(Value::Null);
            let ms = mutated.get("system").cloned().unwrap_or(Value::Null);
            if bs != ms {
                out.push_str(&format!(
                    "  systemInstruction changed:\n    base:    {}\n    mutated: {}\n",
                    short_json(&bs),
                    short_json(&ms)
                ));
            }
        }
        let bp = base
            .get("prefix")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mp = mutated
            .get("prefix")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if bp.len() != mp.len() {
            out.push_str(&format!(
                "  prefix length changed: {} -> {}\n",
                bp.len(),
                mp.len()
            ));
        }
        for (i, (a, c)) in bp.iter().zip(mp.iter()).enumerate() {
            if a != c {
                out.push_str(&format!(
                    "  part[{}] changed:\n    base:    {}\n    mutated: {}\n",
                    i,
                    short_json(a),
                    short_json(c)
                ));
                break;
            }
        }
        if out.is_empty() {
            out.push_str("  (no single-part difference located; structures diverge)\n");
        }
        out
    }

    /// Asserts two payloads share a byte-identical KV-cache prefix.
    fn assert_prefix_stable(label: &str, base: &Value, mutated: &Value) {
        let b = canonical_prefix(base);
        let m = canonical_prefix(mutated);
        if b == m {
            return;
        }
        panic!(
            "KV-cache prefix changed after: {label}\n\
             The cached prefix (system + history minus the last message) is no longer \
             byte-identical, so this turn re-tokenizes the whole prompt.\n{}",
            prefix_diff(&b, &m)
        );
    }

    /// Builds both provider payloads for the same inputs, returning (Ollama, Gemini).
    fn build_both(
        cfg: &Config,
        turn: &TurnConfig,
        history: &[ChatMessage],
        session_id: Option<&str>,
        st: &tools::SessionToolState,
    ) -> (Value, Value) {
        let ollama = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            cfg,
            history.to_vec(),
            turn,
            session_id,
            st,
            &[],
        );
        let gemini = Provider::Gemini.build_turn_payload(
            "gemini-4-hydrogen",
            cfg,
            history.to_vec(),
            turn,
            session_id,
            st,
            &[],
        );
        (ollama, gemini)
    }

    /// Shared fixture: a temp config, an active plan ("Step one"), and a 3-message
    /// history ending in a user message (so the ephemeral `<plan>` tail appends to it).
    struct PrefixFixture {
        /// Kept alive so the on-disk plan survives until the owning test ends.
        #[allow(dead_code)]
        tmp: tempfile::TempDir,
        cfg: Config,
        session_id: String,
        turn: TurnConfig,
        history: Vec<ChatMessage>,
    }

    fn prefix_fixture() -> PrefixFixture {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let session_id = "kv_prefix_stability";

        let ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.into()),
            session_tools: tools::SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Step one".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        let turn = TurnConfig {
            system_prompt: "Base system prompt.".into(),
            num_ctx: 32_768,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        };
        let history = vec![
            ChatMessage::new("user", "Initial question"),
            ChatMessage::new("assistant", "Initial answer"),
            ChatMessage::new("user", "Next step"),
        ];

        PrefixFixture {
            tmp,
            cfg,
            session_id: session_id.to_string(),
            turn,
            history,
        }
    }

    /// The original bug class: mutating the plan must NOT touch the cached prefix,
    /// because `<plan>` is ephemeral and tail-appended.
    #[test]
    fn kv_prefix_is_stable_across_plan_mutation() {
        let fx = prefix_fixture();
        let st = tools::SessionToolState::default();

        let (o_base, g_base) =
            build_both(&fx.cfg, &fx.turn, &fx.history, Some(&fx.session_id), &st);

        // Add another plan task; the `<plan>` block changes but lives in the tail.
        let ctx = tools::ToolContext {
            root: fx.tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(fx.session_id.clone()),
            session_tools: st.clone(),
            config: fx.cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Step two".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        let (o_mut, g_mut) = build_both(&fx.cfg, &fx.turn, &fx.history, Some(&fx.session_id), &st);

        assert_prefix_stable("plan task added (Ollama)", &o_base, &o_mut);
        assert_prefix_stable("plan task added (Gemini)", &g_base, &g_mut);
    }

    /// Loading a deferred tool mid-session must NOT touch the cached prefix: the
    /// `<deferred_tools>` catalog is intentionally independent of `session_tools.loaded`,
    /// and tool schemas live in a separate payload field. This pins that design
    /// decision so a future refactor that couples them to `loaded` is caught here.
    #[test]
    fn kv_prefix_is_stable_across_tool_load() {
        let fx = prefix_fixture();
        let st_base = tools::SessionToolState::default();

        // Load an enabled, non-core (deferred) tool for this session.
        let mut st_loaded = st_base.clone();
        st_loaded.loaded.push("git".to_string());

        let (o_base, g_base) = build_both(
            &fx.cfg,
            &fx.turn,
            &fx.history,
            Some(&fx.session_id),
            &st_base,
        );
        let (o_mut, g_mut) = build_both(
            &fx.cfg,
            &fx.turn,
            &fx.history,
            Some(&fx.session_id),
            &st_loaded,
        );

        assert_prefix_stable("tool loaded (Ollama)", &o_base, &o_mut);
        assert_prefix_stable("tool loaded (Gemini)", &g_base, &g_mut);
    }

    /// Writing to `knowledge.db` mid-session (adding notes to existing or new
    /// collections) and loading the deferred `knowledge` tool must NOT touch the
    /// cached prefix: the `<knowledge>` catalog is snapshotted onto `Config` at
    /// startup/workspace/session boundaries and omits source counts.
    #[tokio::test]
    async fn kv_prefix_is_stable_across_knowledge_writes_and_tool_load() {
        let mut fx = prefix_fixture();
        fx.cfg.knowledge.db_path = fx
            .tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        fx.cfg.knowledge_collections = vec![
            tools::knowledge::KnowledgeCollectionEntry {
                name: "image_gen".into(),
            },
            tools::knowledge::KnowledgeCollectionEntry {
                name: "media-notes".into(),
            },
        ];
        fx.cfg.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into(), "media-notes".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        let st_base = tools::SessionToolState::default();

        let (o_base, g_base) = build_both(
            &fx.cfg,
            &fx.turn,
            &fx.history,
            Some(&fx.session_id),
            &st_base,
        );
        let o_sys = o_base["messages"][0]["content"].as_str().unwrap();
        let g_sys = g_base["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap();
        let o_kb = o_sys
            .split("<knowledge>")
            .nth(1)
            .and_then(|s| s.split("</knowledge>").next())
            .unwrap();
        let g_kb = g_sys
            .split("<knowledge>")
            .nth(1)
            .and_then(|s| s.split("</knowledge>").next())
            .unwrap();
        assert!(
            o_kb.contains("- media-notes (tools: image_gen)") && !o_kb.contains("- image_gen"),
            "expected <knowledge> block to list only non-per-tool collection in Ollama system prompt:\n{o_kb}"
        );
        assert!(
            g_kb.contains("- media-notes (tools: image_gen)") && !g_kb.contains("- image_gen"),
            "expected <knowledge> block to list only non-per-tool collection in Gemini system prompt:\n{g_kb}"
        );

        // Mutate the SQLite knowledge DB mid-session (new note + brand-new collection).
        let ctx = tools::ToolContext {
            root: fx.tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(fx.session_id.clone()),
            session_tools: st_base.clone(),
            config: fx.cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::knowledge::Tool as tools::AsyncTool>::execute(
            tools::knowledge::KnowledgeArgs {
                action: tools::knowledge::KnowledgeAction::Add,
                collection: Some("brand-new-topic".into()),
                content: Some("Fresh note added mid-session.".into()),
                title: Some("Mid-session".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        let mut st_loaded = st_base.clone();
        st_loaded.loaded.push("knowledge".to_string());
        st_loaded.loaded.push("image_gen".to_string());

        let (o_mut, g_mut) = build_both(
            &fx.cfg,
            &fx.turn,
            &fx.history,
            Some(&fx.session_id),
            &st_loaded,
        );

        assert_prefix_stable("knowledge write + load (Ollama)", &o_base, &o_mut);
        assert_prefix_stable("knowledge write + load (Gemini)", &g_base, &g_mut);
    }

    /// Documents a *known, accepted* cache-buster: editing memory rewrites the system
    /// prompt, so the prefix legitimately changes. This is rare and user-initiated,
    /// so it is not treated as a bug — but pinning it here means any future change
    /// (e.g. moving memory to an ephemeral tail) is a conscious decision that must
    /// update this test.
    #[test]
    fn kv_prefix_memory_edit_is_a_known_buster() {
        let mut fx = prefix_fixture();
        let st = tools::SessionToolState::default();

        let (o_base, g_base) =
            build_both(&fx.cfg, &fx.turn, &fx.history, Some(&fx.session_id), &st);

        // Add a memory fact; the `<memory>` block lives in the system prompt.
        fx.cfg
            .memory
            .items
            .push("User prefers concise answers".to_string());

        let (o_mut, g_mut) = build_both(&fx.cfg, &fx.turn, &fx.history, Some(&fx.session_id), &st);

        // The memory block is in the prefix, so this MUST bust it.
        assert_ne!(
            canonical_prefix(&o_base),
            canonical_prefix(&o_mut),
            "memory edit unexpectedly left the Ollama KV prefix unchanged"
        );
        assert_ne!(
            canonical_prefix(&g_base),
            canonical_prefix(&g_mut),
            "memory edit unexpectedly left the Gemini KV prefix unchanged"
        );
    }

    #[test]
    fn active_plan_block_is_omitted_when_plan_tool_is_unavailable_for_turn() {
        let mut fx = prefix_fixture();
        // Add a restricted skill (like `git-branch`) that excludes `plan`,
        // and a skill that includes `plan`.
        fx.cfg.skills.push(crate::skills::SkillDefinition {
            name: "git-branch".into(),
            description: "branch only".into(),
            command: "branch".into(),
            tools: vec!["git".into()],
            tools_restricted: true,
            ..Default::default()
        });
        fx.cfg.skills.push(crate::skills::SkillDefinition {
            name: "coder".into(),
            description: "coder".into(),
            command: "coder".into(),
            tools: vec!["plan".into(), "edit_file".into()],
            tools_restricted: true,
            ..Default::default()
        });

        let st = tools::SessionToolState::default();

        // Seed an active plan task for this session.
        let ctx = tools::ToolContext {
            root: fx.tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(fx.session_id.clone()),
            session_tools: st.clone(),
            config: fx.cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Implement feature".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        // Normal turn (no skill) -> `<plan>` is injected.
        assert!(
            active_plan_block_for_turn(&fx.cfg, &fx.turn, Some(&fx.session_id), &st).is_some(),
            "normal turn with plan enabled should include <plan>"
        );

        // Skill that allows `plan` -> `<plan>` is injected.
        let mut coder_turn = fx.turn.clone();
        coder_turn.skill.name = Some("coder".into());
        assert!(
            active_plan_block_for_turn(&fx.cfg, &coder_turn, Some(&fx.session_id), &st).is_some(),
            "skill allowing `plan` should include <plan>"
        );

        // Restricted skill excluding `plan` (e.g. `git-branch` during `@ship` step 1) -> omitted.
        let mut branch_turn = fx.turn.clone();
        branch_turn.skill.name = Some("git-branch".into());
        assert!(
            active_plan_block_for_turn(&fx.cfg, &branch_turn, Some(&fx.session_id), &st).is_none(),
            "skill excluding `plan` must not inject <plan>"
        );

        // Tools disabled globally for turn -> omitted.
        let mut no_tools_turn = fx.turn.clone();
        no_tools_turn.enable_tools = false;
        assert!(
            active_plan_block_for_turn(&fx.cfg, &no_tools_turn, Some(&fx.session_id), &st)
                .is_none(),
            "turn with enable_tools = false must not inject <plan>"
        );

        // `plan` force-disabled in session -> omitted.
        let mut st_no_plan = st.clone();
        st_no_plan.disable_tools(&["plan".into()]);
        assert!(
            active_plan_block_for_turn(&fx.cfg, &fx.turn, Some(&fx.session_id), &st_no_plan)
                .is_none(),
            "turn with session-disabled `plan` must not inject <plan>"
        );
    }

    #[tokio::test]
    async fn complete_oneshot_with_image_filters_empty_and_sends_images() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let jpg_b64 = STANDARD.encode([0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let cfg = Config::default();

        // Verify Gemini payload construction with sniffed MIME type.
        let gemini_msgs = [ChatMessage {
            images: Some(vec![jpg_b64.clone()]),
            ..ChatMessage::new("user", "what is this?")
        }];
        let gemini_payload = Provider::Gemini.build_oneshot_payload(
            "gemini-2.0-flash",
            &cfg,
            32_768,
            "be terse",
            &gemini_msgs,
        );
        assert_eq!(
            gemini_payload["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            json!("image/jpeg")
        );
        assert_eq!(
            gemini_payload["contents"][0]["parts"][1]["inlineData"]["data"],
            json!(jpg_b64)
        );
        assert_eq!(
            gemini_payload["systemInstruction"]["parts"][0]["text"],
            json!("be terse")
        );

        // Verify Ollama end-to-end streaming + empty-image filtering over loopback.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = std::sync::Arc::new(tokio::sync::Mutex::new(String::new()));
        let captured_srv = std::sync::Arc::clone(&captured);

        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end;
            loop {
                let n = sock.read(&mut chunk).await.unwrap();
                assert!(n > 0);
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
            }
            let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let content_len: usize = headers
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() - header_end < content_len {
                let n = sock.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            *captured_srv.lock().await =
                String::from_utf8_lossy(&buf[header_end..header_end + content_len]).to_string();

            let body = concat!(
                r#"{"message":{"role":"assistant","content":"A small "},"done":false}"#,
                "\n",
                r#"{"message":{"role":"assistant","content":"test image."},"done":true,"prompt_eval_count":12,"eval_count":5}"#,
                "\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let mut ollama_cfg = Config::default();
        ollama_cfg.ollama.base_url = format!("http://{addr}");
        let client = Provider::Ollama.build_client(&ollama_cfg).unwrap();

        let (text, pt, et) = Provider::Ollama
            .complete_oneshot_with_image(
                client,
                "llava:7b".into(),
                ollama_cfg,
                8192,
                "concise",
                "describe".into(),
                vec![String::new(), jpg_b64.clone(), String::new()],
            )
            .await
            .unwrap();
        srv.await.unwrap();

        assert_eq!(text, "A small test image.");
        assert_eq!((pt, et), (12, 5));

        let req_json: Value = serde_json::from_str(&captured.lock().await).unwrap();
        assert_eq!(req_json["model"], json!("llava:7b"));
        assert_eq!(req_json["messages"][0]["role"], json!("system"));
        assert_eq!(req_json["messages"][1]["role"], json!("user"));
        assert_eq!(req_json["messages"][1]["images"], json!([jpg_b64]));
    }

    #[test]
    fn build_turn_payload_injects_session_videos_catalog_only_when_present() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("sample.mp4");
        std::fs::write(&clip, b"mp4").unwrap();
        let sid_empty = format!("sess-prov-novids-{}", std::process::id());
        let sid_with = format!("sess-prov-vids-{}", std::process::id());

        let _ = crate::video_registry::attach_video(
            &sid_with,
            &clip,
            crate::video_registry::VideoMetadata {
                width: Some(1280),
                height: Some(720),
                fps: Some(30.0),
                duration: Some(3.5),
                ..Default::default()
            },
        )
        .unwrap();

        let cfg = Config::default();
        let turn = TurnConfig {
            system_prompt: "base".into(),
            num_ctx: 8192,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        };
        let session_tools = crate::tools::SessionToolState::default();

        let p_empty = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            vec![ChatMessage::new("user", "hi")],
            &turn,
            Some(&sid_empty),
            &session_tools,
            &[],
        );
        let empty_user = p_empty["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(!empty_user.contains("<session_videos>"), "{empty_user}");

        let p_with = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            vec![ChatMessage::new("user", "convert to 24fps")],
            &turn,
            Some(&sid_with),
            &session_tools,
            &[],
        );
        let with_user = p_with["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(with_user.contains("<session_videos>"), "{with_user}");
        assert!(
            with_user.contains("`v#1` [attached] `sample.mp4`"),
            "{with_user}"
        );
        assert!(with_user.contains("30.00fps"), "{with_user}");
    }

    #[test]
    fn build_turn_payload_injects_session_audio_catalog_only_when_present() {
        let dir = tempfile::tempdir().unwrap();
        let track = dir.path().join("theme.flac");
        std::fs::write(&track, b"flac").unwrap();
        let sid_empty = format!("sess-prov-noaud-{}", std::process::id());
        let sid_with = format!("sess-prov-aud-{}", std::process::id());

        let _ = crate::audio_registry::attach_audio(
            &sid_with,
            &track,
            crate::audio_registry::AudioMetadata {
                duration: Some(18.5),
                sample_rate: Some(48_000),
                channels: Some(2),
                codec: Some("flac".into()),
                bit_rate: None,
            },
        )
        .unwrap();

        let cfg = Config::default();
        let turn = TurnConfig {
            system_prompt: "base".into(),
            num_ctx: 8192,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        };
        let session_tools = crate::tools::SessionToolState::default();

        let p_empty = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            vec![ChatMessage::new("user", "hi")],
            &turn,
            Some(&sid_empty),
            &session_tools,
            &[],
        );
        let empty_user = p_empty["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(!empty_user.contains("<session_audio>"), "{empty_user}");

        let p_with = Provider::Ollama.build_turn_payload(
            "qwen3.8:27b",
            &cfg,
            vec![ChatMessage::new("user", "transcribe this track")],
            &turn,
            Some(&sid_with),
            &session_tools,
            &[],
        );
        let with_user = p_with["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_str()
            .unwrap();
        assert!(with_user.contains("<session_audio>"), "{with_user}");
        assert!(
            with_user.contains("`a#1` [attached] `theme.flac`"),
            "{with_user}"
        );
        assert!(with_user.contains("48kHz, stereo, 18.50s"), "{with_user}");
    }

    #[test]
    fn truncate_and_tail_chars_handle_ascii_and_utf8() {
        assert_eq!(truncate_chars("abc", 3), "abc");
        assert_eq!(truncate_chars("abcd", 3), "abc…");
        assert_eq!(truncate_chars("αβγδ", 2), "αβ…");

        assert_eq!(tail_chars("", 3), "");
        assert_eq!(tail_chars("abc", 0), "");
        assert_eq!(tail_chars("ab", 3), "ab");
        assert_eq!(tail_chars("abc", 3), "abc");
        assert_eq!(tail_chars("abcd", 3), "…bcd");
        assert_eq!(tail_chars("αβγδ", 2), "…γδ");
    }

    #[test]
    fn stream_diagnostics_caps_recent_lines_and_formats_ui_error() {
        let mut diag = StreamDiagnostics::new(
            Provider::Ollama,
            "huihui_ai/Qwen4-abliterated",
            "http://localhost:11434/api/chat",
            None,
        );
        for i in 0..15 {
            diag.record_line(&format!("line-{i}"));
        }
        let long_line = "x".repeat(RECENT_LINE_MAX_CHARS + 50);
        diag.record_line(&long_line);
        diag.record_thinking("let me search the codebase");
        diag.record_content("hello");

        assert_eq!(diag.chunks, 16);
        assert_eq!(diag.recent_lines.len(), RECENT_LINES_CAP);
        assert_eq!(
            diag.recent_lines.front().map(String::as_str),
            Some("line-6")
        );
        let last = diag.recent_lines.back().unwrap();
        assert_eq!(last.chars().count(), RECENT_LINE_MAX_CHARS + 1);
        assert!(last.ends_with('…'));

        let ui = diag.format_ui_error(
            "XML syntax error on line 14: unexpected EOF",
            1,
            Some(false),
            None,
        );
        assert_eq!(
            ui,
            "XML syntax error on line 14: unexpected EOF\n\
             [model=huihui_ai/Qwen4-abliterated, chunks=16, thinking=26B, content=5B, tools=1, done=false]"
        );

        let ui_with_reason = diag.format_ui_error("boom", 0, None, Some("MALFORMED_FUNCTION_CALL"));
        assert!(ui_with_reason.contains("done_reason=MALFORMED_FUNCTION_CALL"));
        assert!(!ui_with_reason.contains("done="));
    }

    #[test]
    fn stream_diagnostics_error_snapshot_strips_images_and_captures_context() {
        let mut diag = StreamDiagnostics::new(
            Provider::Ollama,
            "huihui_ai/Qwen4-abliterated",
            "http://localhost:11434/api/chat",
            None,
        );
        diag.record_line(r#"{"message":{"thinking":"abc"}}"#);
        diag.record_thinking("abc");

        let payload = json!({
            "model": "huihui_ai/Qwen4-abliterated",
            "messages": [
                {"role": "user", "content": "hi", "images": ["BASE64DATA"]}
            ],
            "options": {"temperature": 0.2, "repeat_penalty": 1.0}
        });
        let raw_err = r#"{"error":"XML syntax error on line 14: unexpected EOF"}"#;
        let details = StreamErrorDetails {
            err: "XML syntax error on line 14: unexpected EOF",
            raw_line: Some(raw_err),
            tools: 0,
            done: Some(false),
            done_reason: None,
            thinking_text: "thinking content",
        };
        let snap = diag.build_error_snapshot(&details, &payload);

        assert_eq!(snap["provider"], "ollama");
        assert_eq!(snap["model"], "huihui_ai/Qwen4-abliterated");
        assert_eq!(snap["chunks"], 1);
        assert_eq!(snap["thinking_bytes"], 3);
        assert_eq!(snap["content_bytes"], 0);
        assert_eq!(snap["raw_error_line"], raw_err);
        assert_eq!(snap["thinking_tail"], "thinking content");
        assert!(snap["payload"]["messages"][0].get("images").is_none());
        assert_eq!(snap["payload"]["options"]["repeat_penalty"], 1.0);
    }

    #[tokio::test]
    async fn stream_diagnostics_emit_error_sends_event_and_debug_dump_writes_file() {
        let tmp = tempfile::tempdir().unwrap();
        let history_dir = tmp.path().to_string_lossy().to_string();

        let mut diag = StreamDiagnostics::new(
            Provider::Ollama,
            "qwen4",
            "http://localhost:11434/api/chat",
            None,
        );
        diag.record_line(r#"{"error":"bad xml"}"#);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let payload = json!({"model": "qwen4", "messages": []});
        let details = StreamErrorDetails {
            err: "bad xml",
            raw_line: Some(r#"{"error":"bad xml"}"#),
            tools: 0,
            done: Some(false),
            done_reason: None,
            thinking_text: "",
        };
        diag.emit_error(&tx, &details, &payload);

        match rx.recv().await {
            Some(EngineEvent::StreamError(msg)) => {
                assert!(msg.starts_with("bad xml\n[model=qwen4, chunks=1,"));
            }
            other => panic!("expected StreamError, got {other:?}"),
        }

        // Verify write_debug_json_dump writes atomically to <history_dir>/logs/last_error_payload.json.
        let snap = diag.build_error_snapshot(&details, &payload);
        write_debug_json_dump(history_dir, "last_error_payload.json", snap)
            .await
            .unwrap();

        let dump_path = tmp.path().join("logs").join("last_error_payload.json");
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&dump_path).unwrap()).unwrap();
        assert_eq!(written["error"], "bad xml");
        assert_eq!(written["provider"], "ollama");
        assert_eq!(written["chunks"], 1);
    }
}
