//! Isolated subagent execution.
//!
//! A subagent runs a bounded agent loop in a **fresh context window**: its own
//! system prompt, a restricted (read-only by default) toolset, and no access to
//! the parent conversation history. Only the final report is returned to the
//! caller, keeping long research tasks from polluting or overflowing the main
//! conversation.

use crate::config::Config;
use crate::engine::protocol::{EngineEvent, SkillState, TurnConfig};
use crate::provider::Provider;
use crate::session::ChatMessage;
use crate::tools::{self, ToolCall};
use anyhow::{Result, bail};
use tracing::{debug, info};

/// The `subagent` tool name (excluded from subagent allowlists — no nesting).
pub const SUBAGENT_TOOL_NAME: &str = "subagent";

/// Tools that must never be available inside a subagent.
const FORBIDDEN_IN_SUBAGENT: &[&str] = &[SUBAGENT_TOOL_NAME, "ask_user"];

const SUBAGENT_SYSTEM_PROMPT: &str = "\
You are an autonomous research subagent inside Archon, an AI coding assistant. \
You operate in an isolated context window: you cannot see the parent conversation and \
cannot ask the user questions. Work autonomously using only the tools available to you.

Guidelines:
- Investigate thoroughly but efficiently; prefer targeted searches over broad scans.
- Ground every claim in evidence you actually observed (file paths, line numbers, signatures).
- If information is unavailable or ambiguous, say so explicitly rather than guessing.
- When you have enough evidence, stop calling tools and produce your final report.

Final report format (markdown):
## Findings
- Key answers to the task, each with supporting evidence (file:line, signature, URL).
## Evidence
- Exact file paths, symbols, or URLs consulted.
## Gaps
- Anything you could not determine, and what would resolve it.";

/// Parameters for a single subagent run.
#[derive(Debug, Clone)]
pub struct SubAgentSpec {
    /// The task the subagent must accomplish (required).
    pub task: String,
    /// Optional role/behavior guidance appended to the task prompt.
    pub instructions: Option<String>,
    /// Optional model override; defaults to the configured startup model.
    pub model: Option<String>,
    /// Tool allowlist for this run (validated by [`resolve_allowed_tools`]).
    pub allowed_tools: Vec<String>,
    /// Maximum number of tool-loop turns before a final report is forced.
    pub max_turns: u32,
}

/// Outcome of a completed subagent run.
#[derive(Debug)]
pub struct SubAgentResult {
    /// The subagent's final report (markdown).
    pub summary: String,
    /// Number of model turns consumed (including the forced final report, if any).
    pub turns_used: u32,
    /// Total input tokens across all subagent model calls.
    pub prompt_tokens: u64,
    /// Total output tokens across all subagent model calls.
    pub eval_tokens: u64,
}

/// Validates and normalizes a raw tool allowlist for subagent use.
///
/// Falls back to `app.subagents.allowed_tools` when `requested` is empty/None,
/// expands `@group` entries, drops forbidden tools (`subagent`, `ask_user`) and
/// wildcards, and rejects unknown tool names.
pub fn resolve_allowed_tools(config: &Config, requested: Option<&[String]>) -> Result<Vec<String>> {
    let specs: Vec<String> = match requested {
        Some(list) if !list.is_empty() => list.to_vec(),
        _ => config.app.subagents.allowed_tools.clone(),
    };
    let expanded = tools::expand_tool_list(&specs, &config.tool_groups);
    let mut out = Vec::new();
    for name in expanded {
        let trimmed = name.trim().to_string();
        if trimmed.is_empty() || trimmed == "*" {
            continue;
        }
        if FORBIDDEN_IN_SUBAGENT.contains(&trimmed.as_str()) {
            continue;
        }
        if !tools::ALL_TOOL_NAMES.contains(&trimmed.as_str()) {
            bail!(
                "Unknown tool '{trimmed}' in subagent allowlist. Valid tools: {}",
                tools::ALL_TOOL_NAMES.join(", ")
            );
        }
        if !out.iter().any(|t| t == &trimmed) {
            out.push(trimmed);
        }
    }
    if out.is_empty() {
        bail!(
            "Subagent allowlist is empty. Provide at least one tool name (or configure \
             `app.subagents.allowed_tools`)."
        );
    }
    Ok(out)
}

/// Builds a config clone whose enabled/core toolset is exactly `allowed_tools`,
/// so the subagent's payload only advertises those schemas and nothing else.
fn restricted_config(config: &Config, allowed_tools: &[String]) -> Config {
    let mut cfg = config.clone();
    cfg.app.enabled_tools = allowed_tools.to_vec();
    cfg.app.core_tools = allowed_tools.to_vec();
    cfg
}

/// Streams one subagent model turn into a local channel and collects the
/// result text, tool calls, and token usage.
async fn collect_stream(
    provider: &Provider,
    client: reqwest::Client,
    model: String,
    config: Config,
    history: Vec<ChatMessage>,
    enable_tools: bool,
    num_ctx: u32,
) -> Result<(String, Vec<ToolCall>, u64, u64)> {
    let turn = TurnConfig {
        system_prompt: SUBAGENT_SYSTEM_PROMPT.to_string(),
        num_ctx,
        enable_tools,
        skill: SkillState::default(),
    };
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    provider
        .stream_turn(
            client,
            model,
            config,
            history,
            turn,
            None,
            tools::SessionToolState::default(),
            Vec::new(),
            false,
            tx,
        )
        .await;

    let mut text = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut prompt_tokens = 0u64;
    let mut eval_tokens = 0u64;
    let mut finished = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::StreamChunk(chunk) => text.push_str(&chunk),
            EngineEvent::StreamError(err) => bail!("Subagent model error: {err}"),
            EngineEvent::StreamDone {
                prompt_tokens: pt,
                eval_tokens: et,
                tool_calls: calls,
                ..
            } => {
                prompt_tokens = pt;
                eval_tokens = et;
                tool_calls = calls;
                finished = true;
                break;
            }
            _ => {}
        }
    }
    if !finished {
        bail!("Subagent model stream ended without a completion event.");
    }
    Ok((text, tool_calls, prompt_tokens, eval_tokens))
}

/// Runs a bounded agent loop in an isolated context and returns the final report.
pub async fn run_subagent(config: &Config, spec: SubAgentSpec) -> Result<SubAgentResult> {
    let model = spec.model.clone().unwrap_or_else(|| config.startup_model());
    let provider = Provider::from_model(&model);
    let client = provider.build_client(config)?;
    let sub_cfg = restricted_config(config, &spec.allowed_tools);
    let num_ctx = config.context_for_model(&model);
    let max_size = config.max_tool_output_for_model(&model);

    let mut task_prompt = spec.task.clone();
    if let Some(instructions) = spec
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        task_prompt.push_str(&format!("\n\nAdditional guidance:\n{instructions}"));
    }
    let mut history = vec![ChatMessage::new("user", task_prompt)];

    let mut prompt_tokens = 0u64;
    let mut eval_tokens = 0u64;
    let mut turns_used = 0u32;

    for _ in 0..spec.max_turns {
        turns_used += 1;
        let (text, tool_calls, pt, et) = collect_stream(
            &provider,
            client.clone(),
            model.clone(),
            sub_cfg.clone(),
            history.clone(),
            true,
            num_ctx,
        )
        .await?;
        prompt_tokens += pt;
        eval_tokens += et;

        if tool_calls.is_empty() {
            let summary = text.trim().to_string();
            if summary.is_empty() {
                bail!("Subagent finished without producing a final report.");
            }
            info!(turns = turns_used, "Subagent completed");
            return Ok(SubAgentResult {
                summary,
                turns_used,
                prompt_tokens,
                eval_tokens,
            });
        }

        debug!(count = tool_calls.len(), "Subagent requested tool calls");
        history.push(ChatMessage {
            tool_calls: Some(tool_calls.clone()),
            ..ChatMessage::new("assistant", text)
        });
        for call in &tool_calls {
            let out = tools::execute_erased(
                call,
                &sub_cfg,
                None,
                None,
                &tools::SessionToolState::default(),
                max_size,
                max_size,
            )
            .await;
            history.push(ChatMessage::new_tool(
                call.function.name.clone(),
                out.truncated_output,
                out.truncated,
                out.is_error,
            ));
        }
    }

    // Turn budget exhausted: force a final report with no tools.
    turns_used += 1;
    history.push(ChatMessage::new(
        "user",
        "You have reached your tool-call budget. Stop calling tools and produce your \
         final report now based on the evidence gathered so far.",
    ));
    let (text, _calls, pt, et) = collect_stream(
        &provider,
        client.clone(),
        model.clone(),
        sub_cfg,
        history,
        false,
        num_ctx,
    )
    .await?;
    prompt_tokens += pt;
    eval_tokens += et;
    let summary = text.trim().to_string();
    if summary.is_empty() {
        bail!("Subagent reached its turn budget and produced no final report.");
    }
    Ok(SubAgentResult {
        summary,
        turns_used,
        prompt_tokens,
        eval_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, SubAgentSettings};

    fn test_config() -> Config {
        let mut cfg = Config::default();
        cfg.app.subagents = SubAgentSettings {
            allowed_tools: vec![
                "search".into(),
                "read_file".into(),
                "repo_map".into(),
                "fetch_url".into(),
            ],
            ..SubAgentSettings::default()
        };
        cfg
    }

    #[test]
    fn resolve_allowed_tools_defaults_to_config_when_none_requested() {
        let cfg = test_config();
        let Ok(out) = resolve_allowed_tools(&cfg, None) else {
            panic!("default allowlist should resolve");
        };
        assert_eq!(
            out,
            vec![
                "search".to_string(),
                "read_file".to_string(),
                "repo_map".to_string(),
                "fetch_url".to_string()
            ]
        );
    }

    #[test]
    fn resolve_allowed_tools_drops_forbidden_and_wildcards() {
        let cfg = test_config();
        let requested: Vec<String> = vec![
            "search".into(),
            "subagent".into(),
            "ask_user".into(),
            "*".into(),
            "read_file".into(),
            "search".into(),
        ];
        let Ok(out) = resolve_allowed_tools(&cfg, Some(&requested)) else {
            panic!("allowlist should resolve");
        };
        assert_eq!(out, vec!["search".to_string(), "read_file".to_string()]);
    }

    #[test]
    fn resolve_allowed_tools_rejects_unknown_and_empty_lists() {
        let cfg = test_config();
        let unknown: Vec<String> = vec!["nope".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&unknown)).is_err());

        let empty: Vec<String> = vec![];
        // Explicit empty list falls back to the config default (non-empty).
        assert!(resolve_allowed_tools(&cfg, Some(&empty)).is_ok());

        // A list of only forbidden tools is rejected.
        let forbidden: Vec<String> = vec!["subagent".into(), "ask_user".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&forbidden)).is_err());
    }

    #[test]
    fn restricted_config_limits_enabled_and_core_tools() {
        let cfg = test_config();
        let allowed: Vec<String> = vec!["search".into(), "repo_map".into()];
        let sub = restricted_config(&cfg, &allowed);
        assert_eq!(sub.app.enabled_tools, allowed);
        assert_eq!(sub.app.core_tools, allowed);
        // The parent config is untouched.
        assert_ne!(cfg.app.enabled_tools, allowed);
    }

    #[test]
    fn subagent_tool_is_registered() {
        assert!(tools::ALL_TOOL_NAMES.contains(&SUBAGENT_TOOL_NAME));
    }
}
