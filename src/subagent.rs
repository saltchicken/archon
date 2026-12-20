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
use crate::session::{ChatMessage, ThoughtPart};
use crate::tools::executor::progress::{TOOL_ACTIVE_MODEL, TOOL_PROGRESS_TX};
use crate::tools::{self, ToolCall};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::fmt::Write as _;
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
    /// Optional model override; defaults to `app.subagents.model`, then the
    /// active session model, then `config.startup_model()`.
    pub model: Option<String>,
    /// Tool allowlist rules for this run (bare tool names or `tool:action`
    /// rules, validated by [`resolve_allowed_tools`]).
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct ToolRule {
    tool: String,
    action: Option<String>,
}

impl ToolRule {
    fn to_rule_string(&self) -> String {
        match &self.action {
            Some(action) => format!("{}:{action}", self.tool),
            None => self.tool.clone(),
        }
    }
}

fn is_forbidden_tool(name: &str) -> bool {
    FORBIDDEN_IN_SUBAGENT
        .iter()
        .any(|&f| f.eq_ignore_ascii_case(name))
}

fn normalize_action_alias<'a>(tool: &str, action: &'a str) -> &'a str {
    match (tool, action) {
        ("skill", "edit" | "update") => "modify",
        ("memory", "get") => "read",
        ("memory", "delete" | "rm") => "remove",
        ("dotfiles", "revert" | "checkout") => "restore",
        (_, other) => other,
    }
}

fn parse_tool_rule(raw: &str) -> Result<Option<ToolRule>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return Ok(None);
    }

    let (raw_tool, raw_action) = match trimmed.split_once(':') {
        Some((t, a)) => (t.trim(), Some(a.trim())),
        None => (trimmed, None),
    };

    if raw_tool.is_empty() || raw_tool == "*" {
        return Ok(None);
    }
    if is_forbidden_tool(raw_tool) {
        return Ok(None);
    }

    let Some(tool) = tools::ALL_TOOL_NAMES
        .iter()
        .copied()
        .find(|&t| t.eq_ignore_ascii_case(raw_tool))
    else {
        bail!(
            "Unknown tool '{raw_tool}' in subagent allowlist. Valid tools: {}",
            tools::ALL_TOOL_NAMES.join(", ")
        );
    };

    let action = match raw_action {
        None | Some("*") => None,
        Some("") => bail!("Invalid empty action in subagent rule '{trimmed}'."),
        Some(a) => {
            let valid_actions = tools::tool_subactions(tool);
            if valid_actions.is_empty() {
                bail!(
                    "Tool '{tool}' does not support subactions; use '{tool}' instead of '{trimmed}'."
                );
            }
            let lower = a.to_ascii_lowercase();
            let normalized = normalize_action_alias(tool, &lower);
            let Some(&canonical) = valid_actions
                .iter()
                .find(|&&valid| valid.eq_ignore_ascii_case(normalized))
            else {
                bail!(
                    "Unknown action '{a}' for tool '{tool}' in subagent allowlist. Valid actions: {}",
                    valid_actions.join(", ")
                );
            };
            Some(canonical.to_string())
        }
    };

    Ok(Some(ToolRule {
        tool: tool.to_string(),
        action,
    }))
}

fn compact_rules(rules: Vec<ToolRule>) -> Vec<ToolRule> {
    let mut out: Vec<ToolRule> = Vec::new();
    for rule in rules {
        if rule.action.is_none() {
            // Bare tool subsumes any earlier action-scoped rules for the same tool.
            out.retain(|existing| !(existing.tool == rule.tool && existing.action.is_some()));
            if !out.iter().any(|existing| existing == &rule) {
                out.push(rule);
            }
        } else {
            let covered_by_bare = out
                .iter()
                .any(|existing| existing.tool == rule.tool && existing.action.is_none());
            if !covered_by_bare && !out.iter().any(|existing| existing == &rule) {
                out.push(rule);
            }
        }
    }
    out
}

fn parse_rule_list(
    specs: &[String],
    tool_groups: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<ToolRule>> {
    let expanded = tools::expand_tool_list(specs, tool_groups);
    let mut rules = Vec::new();
    for entry in expanded {
        if let Some(rule) = parse_tool_rule(&entry)? {
            rules.push(rule);
        }
    }
    Ok(compact_rules(rules))
}

fn format_rules(rules: &[ToolRule]) -> String {
    rules
        .iter()
        .map(ToolRule::to_rule_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Validates and normalizes a tool allowlist for subagent use, enforcing
/// `app.subagents.allowed_tools` (intersected with `app.enabled_tools`) as a
/// strict ceiling.
///
/// Supports bare tool names, `tool:action` rules (e.g. `"knowledge:query"`,
/// `"git:status"`), and `@group` entries. Forbidden tools (`subagent`,
/// `ask_user`) and bare `"*"` wildcards are dropped. Per-call `requested`
/// entries may only **narrow** the configured ceiling, never widen it.
pub fn resolve_allowed_tools(config: &Config, requested: Option<&[String]>) -> Result<Vec<String>> {
    let ceiling: Vec<ToolRule> =
        parse_rule_list(&config.app.subagents.allowed_tools, &config.tool_groups)?
            .into_iter()
            .filter(|rule| tools::is_tool_enabled(&rule.tool, config))
            .collect();

    if ceiling.is_empty() {
        bail!(
            "Subagent allowlist is empty (no configured tools in `app.subagents.allowed_tools` \
             are enabled)."
        );
    }

    let Some(req_list) = requested.filter(|list| !list.is_empty()) else {
        return Ok(ceiling.into_iter().map(|r| r.to_rule_string()).collect());
    };

    let req_rules = parse_rule_list(req_list, &config.tool_groups)?;
    if req_rules.is_empty() {
        bail!(
            "Subagent allowlist is empty. Provide at least one permitted tool name (or omit \
             `tools` to use `app.subagents.allowed_tools`)."
        );
    }

    let mut narrowed = Vec::new();
    for req in req_rules {
        let ceiling_has_bare = ceiling
            .iter()
            .any(|c| c.tool == req.tool && c.action.is_none());
        if ceiling_has_bare {
            narrowed.push(req);
            continue;
        }

        let ceiling_actions: Vec<&str> = ceiling
            .iter()
            .filter(|c| c.tool == req.tool)
            .filter_map(|c| c.action.as_deref())
            .collect();

        if ceiling_actions.is_empty() {
            bail!(
                "Tool '{}' is not permitted for subagents. Allowed rules: {}",
                req.to_rule_string(),
                format_rules(&ceiling)
            );
        }

        match req.action {
            None => {
                // Requesting the bare tool when the ceiling only allows specific actions
                // narrows to those permitted actions instead of escalating.
                for action in ceiling_actions {
                    narrowed.push(ToolRule {
                        tool: req.tool.clone(),
                        action: Some(action.to_string()),
                    });
                }
            }
            Some(ref action) if ceiling_actions.contains(&action.as_str()) => {
                narrowed.push(req);
            }
            Some(_) => {
                bail!(
                    "Tool action '{}' is not permitted for subagents. Allowed actions for '{}': {}",
                    req.to_rule_string(),
                    req.tool,
                    ceiling_actions.join(", ")
                );
            }
        }
    }

    let final_rules = compact_rules(narrowed);
    if final_rules.is_empty() {
        bail!(
            "Subagent allowlist is empty after applying `app.subagents.allowed_tools` restrictions."
        );
    }
    Ok(final_rules
        .into_iter()
        .map(|r| r.to_rule_string())
        .collect())
}

/// Resolves the model for a subagent run with precedence:
/// 1. Explicit per-call `requested` override
/// 2. Configured `app.subagents.model`
/// 3. Active session model (if running inside a `CoreEngine` turn)
/// 4. Configured `config.startup_model()`
pub fn resolve_subagent_model(
    config: &Config,
    active_model: Option<&str>,
    requested: Option<&str>,
) -> String {
    for candidate in [
        requested,
        config.app.subagents.model.as_deref(),
        active_model,
    ] {
        if let Some(model) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            return model.to_string();
        }
    }
    config.startup_model()
}

/// Returns `true` if `call` is permitted under `allowed_rules`.
///
/// Enforces both tool-name and `tool:action` restrictions at runtime as a hard
/// security gate before [`tools::execute_erased`], and always rejects forbidden
/// tools (`subagent`, `ask_user`) and bare `"*"` wildcards.
pub fn is_call_allowed(call: &ToolCall, allowed_rules: &[String]) -> bool {
    let name = call.function.name.as_str();
    if is_forbidden_tool(name) {
        return false;
    }
    let sig = tools::call_signature(call);
    allowed_rules.iter().any(|raw| {
        let r = raw.trim();
        if r.is_empty() || r == "*" {
            return false;
        }
        if r == sig || r == name {
            return true;
        }
        r.strip_suffix(":*").is_some_and(|prefix| prefix == name)
    })
}

/// Extracts distinct base tool names from `allowed_rules` (stripping `:action`
/// suffixes and dropping forbidden/wildcard entries) for config schema exposure.
fn distinct_base_tool_names(allowed_rules: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    for raw in allowed_rules {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "*" {
            continue;
        }
        let base = trimmed
            .split_once(':')
            .map_or(trimmed, |(tool, _)| tool.trim());
        if base.is_empty() || base == "*" || is_forbidden_tool(base) {
            continue;
        }
        if !names.iter().any(|existing: &String| existing == base) {
            names.push(base.to_string());
        }
    }
    names
}

/// Builds a config clone whose enabled/core toolset is limited to the base tool
/// names present in `allowed_rules`, so the subagent's payload only advertises
/// those schemas and nothing else.
fn restricted_config(config: &Config, allowed_rules: &[String]) -> Config {
    let base_tools = distinct_base_tool_names(allowed_rules);
    let mut cfg = config.clone();
    cfg.app.enabled_tools.clone_from(&base_tools);
    cfg.app.core_tools = base_tools;
    cfg
}

/// Builds the subagent system prompt, appending explicit action restrictions
/// when any allowed tool is scoped to specific `tool:action` rules.
fn build_system_prompt(allowed_rules: &[String]) -> String {
    let mut bare_tools: Vec<String> = Vec::new();
    let mut scoped_order: Vec<String> = Vec::new();
    let mut scoped_actions: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for raw in allowed_rules {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "*" {
            continue;
        }
        match trimmed.split_once(':') {
            None => bare_tools.push(trimmed.to_string()),
            Some((tool, "*")) => bare_tools.push(tool.trim().to_string()),
            Some((tool, action)) => {
                let tool = tool.trim().to_string();
                let action = action.trim().to_string();
                if tool.is_empty() || action.is_empty() {
                    continue;
                }
                if !scoped_actions.contains_key(&tool) {
                    scoped_order.push(tool.clone());
                }
                let entry = scoped_actions.entry(tool).or_default();
                if !entry.iter().any(|a| a == &action) {
                    entry.push(action);
                }
            }
        }
    }

    let restrictions: Vec<(String, Vec<String>)> = scoped_order
        .into_iter()
        .filter(|tool| !bare_tools.iter().any(|b| b == tool))
        .filter_map(|tool| scoped_actions.remove(&tool).map(|actions| (tool, actions)))
        .collect();

    if restrictions.is_empty() {
        return SUBAGENT_SYSTEM_PROMPT.to_string();
    }

    let mut prompt = SUBAGENT_SYSTEM_PROMPT.to_string();
    prompt.push_str(
        "\n\nAction restrictions (only these actions are permitted on the following tools; \
         other actions will be rejected):",
    );
    for (tool, actions) in restrictions {
        let _ = write!(prompt, "\n- {tool}: {}", actions.join(", "));
    }
    prompt
}

fn emit_progress(summary: String, label: Option<String>, index: usize, total: usize) {
    let _ = TOOL_PROGRESS_TX.try_with(|tx| {
        let _ = tx.send(EngineEvent::ToolStarted {
            summary,
            label,
            index,
            total,
        });
    });
}

struct StreamTurnOutcome {
    text: String,
    tool_calls: Vec<ToolCall>,
    thoughts: Vec<ThoughtPart>,
    prompt_tokens: u64,
    eval_tokens: u64,
}

/// Streams one subagent model turn into a local channel and collects the
/// result text, tool calls, thought parts, and token usage.
async fn collect_stream(
    provider: &Provider,
    client: reqwest::Client,
    model: String,
    config: Config,
    history: Vec<ChatMessage>,
    turn: TurnConfig,
) -> Result<StreamTurnOutcome> {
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
    let mut thoughts: Vec<ThoughtPart> = Vec::new();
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
                thoughts: th,
            } => {
                prompt_tokens = pt;
                eval_tokens = et;
                tool_calls = calls;
                thoughts = th;
                finished = true;
                break;
            }
            _ => {}
        }
    }
    if !finished {
        bail!("Subagent model stream ended without a completion event.");
    }
    Ok(StreamTurnOutcome {
        text,
        tool_calls,
        thoughts,
        prompt_tokens,
        eval_tokens,
    })
}

const BUDGET_EXHAUSTED_NOTICE: &str = "You have reached your tool-call budget. Stop calling tools and produce your \
final report now based on the evidence gathered so far.";

/// Appends the turn-budget-exhausted instruction without breaking strict
/// `user`/`model` role alternation required by providers like Gemini (where a
/// trailing `"tool"` message already occupies a `"user"` `functionResponse`
/// turn).
fn append_budget_exhausted_notice(history: &mut Vec<ChatMessage>) {
    if let Some(last) = history
        .last_mut()
        .filter(|m| matches!(m.role.as_str(), "tool" | "user"))
    {
        if last.content.trim().is_empty() {
            last.content = BUDGET_EXHAUSTED_NOTICE.to_string();
        } else {
            last.content.push_str("\n\n");
            last.content.push_str(BUDGET_EXHAUSTED_NOTICE);
        }
    } else {
        history.push(ChatMessage::new("user", BUDGET_EXHAUSTED_NOTICE));
    }
}

/// Runs a bounded agent loop in an isolated context and returns the final report.
pub async fn run_subagent(config: &Config, spec: SubAgentSpec) -> Result<SubAgentResult> {
    let active_model = TOOL_ACTIVE_MODEL.try_with(Clone::clone).ok();
    let model = resolve_subagent_model(config, active_model.as_deref(), spec.model.as_deref());
    let provider = config.provider_for(&model);
    let client = provider.build_client(config)?;
    let sub_cfg = restricted_config(config, &spec.allowed_tools);
    let system_prompt = build_system_prompt(&spec.allowed_tools);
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
        emit_progress(
            format!("subagent [{turns_used}/{}]", spec.max_turns),
            Some(format!("thinking ({model})")),
            turns_used as usize,
            spec.max_turns as usize,
        );
        let turn_cfg = TurnConfig {
            system_prompt: system_prompt.clone(),
            num_ctx,
            enable_tools: true,
            skill: SkillState::default(),
        };
        let outcome = collect_stream(
            &provider,
            client.clone(),
            model.clone(),
            sub_cfg.clone(),
            history.clone(),
            turn_cfg,
        )
        .await?;
        prompt_tokens += outcome.prompt_tokens;
        eval_tokens += outcome.eval_tokens;

        if outcome.tool_calls.is_empty() {
            let summary = outcome.text.trim().to_string();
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

        debug!(
            count = outcome.tool_calls.len(),
            "Subagent requested tool calls"
        );
        history.push(ChatMessage {
            tool_calls: Some(outcome.tool_calls.clone()),
            thoughts: (!outcome.thoughts.is_empty()).then_some(outcome.thoughts),
            ..ChatMessage::new("assistant", outcome.text)
        });
        for call in &outcome.tool_calls {
            let sig = tools::call_signature(call);
            if !is_call_allowed(call, &spec.allowed_tools) {
                history.push(ChatMessage::new_tool(
                    call.function.name.clone(),
                    format!(
                        "Error: '{sig}' is not permitted in this subagent run. Allowed rules: {}",
                        spec.allowed_tools.join(", ")
                    ),
                    false,
                    true,
                ));
                continue;
            }
            let label = tools::tool_header_label(&call.function.name, &call.function.arguments);
            emit_progress(
                format!("subagent [{turns_used}/{}] {sig}", spec.max_turns),
                label,
                turns_used as usize,
                spec.max_turns as usize,
            );
            let out = tools::execute_erased(
                call,
                &sub_cfg,
                None,
                None,
                &tools::SessionToolState::default(),
                max_size,
                max_size,
                Vec::new(),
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
    emit_progress(
        "subagent [final report]".to_string(),
        Some(format!("synthesizing ({model})")),
        turns_used as usize,
        turns_used as usize,
    );
    append_budget_exhausted_notice(&mut history);
    let final_turn_cfg = TurnConfig {
        system_prompt,
        num_ctx,
        enable_tools: false,
        skill: SkillState::default(),
    };
    let outcome = collect_stream(
        &provider,
        client.clone(),
        model.clone(),
        sub_cfg,
        history,
        final_turn_cfg,
    )
    .await?;
    prompt_tokens += outcome.prompt_tokens;
    eval_tokens += outcome.eval_tokens;
    let summary = outcome.text.trim().to_string();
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
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{Config, SubAgentSettings};
    use crate::tools::ToolFunction;
    use serde_json::json;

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

    fn make_call(name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            function: ToolFunction {
                name: name.to_string(),
                arguments: args,
            },
            thought_signature: None,
        }
    }

    #[test]
    fn resolve_allowed_tools_defaults_to_config_when_none_requested() {
        let cfg = test_config();
        let out = resolve_allowed_tools(&cfg, None).unwrap();
        assert_eq!(out, vec!["search", "read_file", "repo_map", "fetch_url"]);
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
        let out = resolve_allowed_tools(&cfg, Some(&requested)).unwrap();
        assert_eq!(out, vec!["search", "read_file"]);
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
    fn resolve_allowed_tools_enforces_config_ceiling_against_escalation() {
        let cfg = test_config();
        // Attempting to escalate to mutating tools not in `app.subagents.allowed_tools` must fail.
        let escalate: Vec<String> = vec!["search".into(), "edit_file".into()];
        let err = resolve_allowed_tools(&cfg, Some(&escalate)).unwrap_err();
        assert!(
            err.to_string().contains("edit_file"),
            "error should name blocked tool: {err}"
        );

        let git_escalate: Vec<String> = vec!["git".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&git_escalate)).is_err());
    }

    #[test]
    fn resolve_allowed_tools_intersects_with_global_enabled_tools() {
        let mut cfg = test_config();
        cfg.app.enabled_tools = vec!["search".into(), "read_file".into()];

        // Default resolution drops tools disabled in `app.enabled_tools`.
        let out = resolve_allowed_tools(&cfg, None).unwrap();
        assert_eq!(out, vec!["search", "read_file"]);

        // Explicitly requesting a disabled tool is rejected.
        let req: Vec<String> = vec!["repo_map".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&req)).is_err());
    }

    #[test]
    fn resolve_allowed_tools_supports_tool_action_scoping_and_narrowing() {
        let mut cfg = test_config();
        cfg.app.subagents.allowed_tools = vec![
            "search".into(),
            "knowledge:query".into(),
            "knowledge:list".into(),
            "git:status".into(),
            "git:diff".into(),
        ];

        // Default preserves action-scoped rules.
        let out = resolve_allowed_tools(&cfg, None).unwrap();
        assert_eq!(
            out,
            vec![
                "search",
                "knowledge:query",
                "knowledge:list",
                "git:status",
                "git:diff"
            ]
        );

        // Requesting a permitted subaction succeeds.
        let req_ok: Vec<String> = vec!["knowledge:query".into(), "git:status".into()];
        assert_eq!(
            resolve_allowed_tools(&cfg, Some(&req_ok)).unwrap(),
            vec!["knowledge:query", "git:status"]
        );

        // Requesting the bare tool against an action-scoped ceiling narrows safely
        // to only the permitted actions (never widens to add/remove/ingest).
        let req_bare: Vec<String> = vec!["search".into(), "knowledge".into()];
        assert_eq!(
            resolve_allowed_tools(&cfg, Some(&req_bare)).unwrap(),
            vec!["search", "knowledge:query", "knowledge:list"]
        );

        // Requesting a disallowed subaction is rejected.
        let req_bad: Vec<String> = vec!["knowledge:remove".into()];
        let err = resolve_allowed_tools(&cfg, Some(&req_bad)).unwrap_err();
        assert!(
            err.to_string().contains("knowledge:remove"),
            "error should name blocked action: {err}"
        );

        // Unknown subaction is rejected.
        let req_unknown_action: Vec<String> = vec!["knowledge:bogus".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&req_unknown_action)).is_err());

        // Subaction on a tool that has no subactions is rejected.
        let req_actionless: Vec<String> = vec!["search:query".into()];
        assert!(resolve_allowed_tools(&cfg, Some(&req_actionless)).is_err());

        // Narrowing from a bare ceiling to a specific subaction succeeds.
        cfg.app.subagents.allowed_tools = vec!["knowledge".into()];
        let req_narrow: Vec<String> = vec!["knowledge:query".into()];
        assert_eq!(
            resolve_allowed_tools(&cfg, Some(&req_narrow)).unwrap(),
            vec!["knowledge:query"]
        );
    }

    #[test]
    fn is_call_allowed_enforces_action_and_forbidden_gates() {
        let rules: Vec<String> = vec![
            "search".into(),
            "knowledge:query".into(),
            "memory:read".into(),
            "*".into(),
        ];

        assert!(is_call_allowed(
            &make_call("search", json!({ "pattern": "foo" })),
            &rules
        ));
        assert!(is_call_allowed(
            &make_call("knowledge", json!({ "action": "query", "query": "test" })),
            &rules
        ));
        assert!(!is_call_allowed(
            &make_call("knowledge", json!({ "action": "remove", "id": "1" })),
            &rules
        ));
        // Missing action does not match action-scoped rule.
        assert!(!is_call_allowed(&make_call("knowledge", json!({})), &rules));
        // Alias normalization (`memory:delete` -> `memory:remove`) is blocked.
        assert!(!is_call_allowed(
            &make_call("memory", json!({ "action": "delete" })),
            &rules
        ));
        // Alias normalization (`memory:get` -> `memory:read`) is allowed.
        assert!(is_call_allowed(
            &make_call("memory", json!({ "action": "get" })),
            &rules
        ));
        // Bare `*` in rules must never grant access to unmentioned tools.
        assert!(!is_call_allowed(&make_call("edit_file", json!({})), &rules));
        // Forbidden tools are always blocked even if present in rules.
        let bad_rules: Vec<String> = vec!["subagent".into(), "ask_user".into()];
        assert!(!is_call_allowed(
            &make_call("subagent", json!({ "task": "recurse" })),
            &bad_rules
        ));
        assert!(!is_call_allowed(
            &make_call("ask_user", json!({ "question": "?" })),
            &bad_rules
        ));
    }

    #[test]
    fn restricted_config_extracts_base_tool_names() {
        let cfg = test_config();
        let allowed: Vec<String> = vec![
            "search".into(),
            "knowledge:query".into(),
            "knowledge:list".into(),
            "git:status".into(),
        ];
        let sub = restricted_config(&cfg, &allowed);
        assert_eq!(sub.app.enabled_tools, vec!["search", "knowledge", "git"]);
        assert_eq!(sub.app.core_tools, vec!["search", "knowledge", "git"]);
        // The parent config is untouched.
        assert_ne!(cfg.app.enabled_tools, sub.app.enabled_tools);
    }

    #[test]
    fn build_system_prompt_appends_action_restrictions_only_when_needed() {
        let bare: Vec<String> = vec!["search".into(), "read_file".into()];
        assert_eq!(build_system_prompt(&bare), SUBAGENT_SYSTEM_PROMPT);

        let scoped: Vec<String> = vec![
            "search".into(),
            "knowledge:query".into(),
            "knowledge:list".into(),
            "git:status".into(),
        ];
        let prompt = build_system_prompt(&scoped);
        assert!(prompt.contains("Action restrictions"));
        assert!(prompt.contains("- knowledge: query, list"));
        assert!(prompt.contains("- git: status"));
        assert!(!prompt.contains("- search:"));
    }

    #[test]
    fn resolve_subagent_model_follows_precedence() {
        let mut cfg = test_config();
        cfg.app.default_model = "startup-model".into();

        // 4. Fallback to startup_model.
        assert_eq!(resolve_subagent_model(&cfg, None, None), "startup-model");

        // 3. Active session model overrides startup_model.
        assert_eq!(
            resolve_subagent_model(&cfg, Some("session-model"), None),
            "session-model"
        );

        // 2. Configured app.subagents.model overrides active session model.
        cfg.app.subagents.model = Some("subagent-default".into());
        assert_eq!(
            resolve_subagent_model(&cfg, Some("session-model"), None),
            "subagent-default"
        );

        // 1. Explicit per-call override wins over everything.
        assert_eq!(
            resolve_subagent_model(&cfg, Some("session-model"), Some("override-model")),
            "override-model"
        );

        // Blank overrides are ignored.
        assert_eq!(
            resolve_subagent_model(&cfg, Some("session-model"), Some("   ")),
            "subagent-default"
        );
    }

    #[tokio::test]
    async fn emit_progress_forwards_events_when_task_local_scoped() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        TOOL_PROGRESS_TX
            .scope(tx, async {
                emit_progress("subagent [1/4] search".into(), Some("foo".into()), 1, 4);
            })
            .await;

        let ev = rx.try_recv().expect("expected ToolStarted progress event");
        match ev {
            EngineEvent::ToolStarted {
                summary,
                label,
                index,
                total,
            } => {
                assert_eq!(summary, "subagent [1/4] search");
                assert_eq!(label.as_deref(), Some("foo"));
                assert_eq!(index, 1);
                assert_eq!(total, 4);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn subagent_tool_is_registered() {
        assert!(tools::ALL_TOOL_NAMES.contains(&SUBAGENT_TOOL_NAME));
    }

    #[test]
    fn default_config_allowlist_grants_readonly_knowledge_and_git_only() {
        let cfg = Config::default();
        let resolved = resolve_allowed_tools(&cfg, None).unwrap();
        for expected in [
            "search",
            "read_file",
            "repo_map",
            "fetch_url",
            "knowledge:query",
            "knowledge:list",
            "git:status",
            "git:diff",
            "git:log",
            "git:show",
            "git:blame",
            "git:branch",
        ] {
            assert!(
                resolved.iter().any(|r| r == expected),
                "expected '{expected}' in default subagent allowlist: {resolved:?}"
            );
        }

        // Runtime gate allows read-only knowledge/git calls and blocks mutating ones.
        assert!(is_call_allowed(
            &make_call("knowledge", json!({ "action": "query", "query": "foo" })),
            &resolved
        ));
        assert!(is_call_allowed(
            &make_call("git", json!({ "action": "diff" })),
            &resolved
        ));
        assert!(!is_call_allowed(
            &make_call("knowledge", json!({ "action": "add", "content": "x" })),
            &resolved
        ));
        assert!(!is_call_allowed(
            &make_call("knowledge", json!({ "action": "remove", "id": "1" })),
            &resolved
        ));
        assert!(!is_call_allowed(
            &make_call("git", json!({ "action": "commit", "message": "x" })),
            &resolved
        ));
        assert!(!is_call_allowed(
            &make_call("git", json!({ "action": "switch", "target": "main" })),
            &resolved
        ));

        // Requesting mutating subactions explicitly via `tools` is rejected at resolution time.
        assert!(resolve_allowed_tools(&cfg, Some(&["knowledge:add".into()])).is_err());
        assert!(resolve_allowed_tools(&cfg, Some(&["git:commit".into()])).is_err());
    }

    #[test]
    fn budget_exhausted_notice_preserves_gemini_role_alternation() {
        let mut history = vec![
            ChatMessage::new("user", "Investigate auth flow"),
            ChatMessage {
                tool_calls: Some(vec![make_call("search", json!({ "pattern": "auth" }))]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool("search", "src/auth.rs:10: fn login()", false, false),
        ];

        append_budget_exhausted_notice(&mut history);

        assert_eq!(history.len(), 3);
        assert_eq!(history[2].role, "tool");
        assert!(history[2].content.contains("src/auth.rs:10: fn login()"));
        assert!(history[2].content.contains(BUDGET_EXHAUSTED_NOTICE));

        let payload =
            crate::provider::gemini::build_payload(&history, SUBAGENT_SYSTEM_PROMPT, None);
        let roles: Vec<&str> = payload["contents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["user", "model", "user"]);
        for pair in roles.windows(2) {
            assert_ne!(
                pair[0], pair[1],
                "Gemini contents must not contain consecutive identical roles: {roles:?}"
            );
        }
    }
}
