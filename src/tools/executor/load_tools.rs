//! Meta-tool for activating deferred tools on demand during a session.

use super::groups::{all_group_names, resolve_tool_group};
use crate::config::Config;
use crate::tools::{
    ALL_TOOL_NAMES, BlockingTool, SessionToolState, ToolContext, ToolMeta, TurnToolSet,
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;

pub struct Tool;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadToolsArgs {
    /// Tool names (e.g. `["git", "cargo"]`) and/or `@group` names (e.g. `["@mygroup"]`) to activate so their full schemas are included on subsequent turns.
    pub names: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadToolsResolution {
    pub newly_loaded: Vec<String>,
    pub already_active: Vec<String>,
    pub skipped_disabled: Vec<String>,
    pub evicted: Vec<String>,
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !vec.iter().any(|existing| existing == &item) {
        vec.push(item);
    }
}

fn format_available_tools_and_groups(
    config: &Config,
    session_tools: &SessionToolState,
    active_skill: Option<&str>,
) -> String {
    let available_tools = TurnToolSet::new(config, session_tools, active_skill).enabled();
    let available_groups: Vec<String> = all_group_names(&config.tool_groups)
        .into_iter()
        .filter(|group| {
            resolve_tool_group(group, &config.tool_groups).is_some_and(|members| {
                members.iter().any(|m| {
                    ALL_TOOL_NAMES.contains(&m.as_str())
                        && crate::tools::is_tool_enabled_for_turn(
                            m,
                            config,
                            session_tools,
                            active_skill,
                        )
                })
            })
        })
        .collect();

    if available_groups.is_empty() {
        format!("Available tools: {}.", available_tools.join(", "))
    } else {
        format!(
            "Available tools: {}. Available groups: {}.",
            available_tools.join(", "),
            available_groups.join(", ")
        )
    }
}

/// Validates and resolves a `load_tools` request against the active config,
/// session tool overrides, and active skill.
pub fn resolve_load_tools_request(
    names: &[String],
    config: &Config,
    session_tools: &SessionToolState,
    active_skill: Option<&str>,
) -> Result<LoadToolsResolution> {
    let cleaned: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        bail!("Provide at least one tool name or `@group` name in `names`.");
    }

    let currently_active =
        crate::tools::TurnToolSet::new(config, session_tools, active_skill).active();

    let mut unknown = Vec::new();
    let mut disabled = Vec::new();
    let mut newly_loaded = Vec::new();
    let mut already_active = Vec::new();
    let mut skipped_disabled = Vec::new();

    for entry in cleaned {
        if let Some(group_key) = entry.strip_prefix('@') {
            let Some(members) = resolve_tool_group(group_key, &config.tool_groups) else {
                push_unique(&mut unknown, entry.to_string());
                continue;
            };
            let mut group_enabled_any = false;
            let mut group_disabled = Vec::new();
            for member in members {
                if !ALL_TOOL_NAMES.contains(&member.as_str()) {
                    push_unique(&mut unknown, member);
                    continue;
                }
                if !crate::tools::is_tool_enabled_for_turn(
                    &member,
                    config,
                    session_tools,
                    active_skill,
                ) {
                    push_unique(&mut group_disabled, member);
                    continue;
                }
                group_enabled_any = true;
                if currently_active.iter().any(|a| a == &member) {
                    push_unique(&mut already_active, member);
                } else {
                    push_unique(&mut newly_loaded, member);
                }
            }
            if group_enabled_any {
                for d in group_disabled {
                    push_unique(&mut skipped_disabled, d);
                }
            } else if !group_disabled.is_empty() {
                push_unique(
                    &mut disabled,
                    format!(
                        "{entry} (all members disabled: {})",
                        group_disabled.join(", ")
                    ),
                );
            }
        } else {
            let Some(&canonical) = ALL_TOOL_NAMES
                .iter()
                .find(|&&name| name.eq_ignore_ascii_case(entry))
            else {
                push_unique(&mut unknown, entry.to_string());
                continue;
            };
            if !crate::tools::is_tool_enabled_for_turn(
                canonical,
                config,
                session_tools,
                active_skill,
            ) {
                push_unique(&mut disabled, canonical.to_string());
                continue;
            }
            if currently_active.iter().any(|a| a == canonical) {
                push_unique(&mut already_active, canonical.to_string());
            } else {
                push_unique(&mut newly_loaded, canonical.to_string());
            }
        }
    }

    if !unknown.is_empty() || !disabled.is_empty() {
        let mut parts = Vec::new();
        if !unknown.is_empty() {
            parts.push(format!(
                "Unknown tool/group(s): {}. {}",
                unknown.join(", "),
                format_available_tools_and_groups(config, session_tools, active_skill)
            ));
        }
        if !disabled.is_empty() {
            parts.push(format!(
                "Disabled tool(s) cannot be loaded: {} (not enabled for this turn/session).",
                disabled.join(", ")
            ));
        }
        bail!("{}", parts.join(" "));
    }

    // Reject single requests that exceed the available dynamic slot budget so we never
    // immediately evict newly requested tools in the same call.
    let core_count = crate::tools::TurnToolSet::new(config, session_tools, active_skill)
        .core()
        .len();
    if config.app.max_loaded_tools > 0 {
        let dynamic_cap = config
            .app
            .max_loaded_tools
            .saturating_sub(core_count)
            .max(1);
        if newly_loaded.len() > dynamic_cap {
            bail!(
                "Requested {} tool(s) ({}), which exceeds the dynamic tool slot budget ({} slot(s) available with max_loaded_tools={} and {} core tool(s)). Load fewer tools at once or raise `app.max_loaded_tools`.",
                newly_loaded.len(),
                newly_loaded.join(", "),
                dynamic_cap,
                config.app.max_loaded_tools,
                core_count
            );
        }
    }

    // Preview FIFO evictions without mutating the caller's state.
    // Skip eviction preview when nothing new is loaded to match
    // `CoreEngine::apply_load_tools_side_effect`, which is a no-op on empty batches.
    let evicted = if newly_loaded.is_empty() {
        Vec::new()
    } else {
        let mut preview_state = session_tools.clone();
        preview_state.apply_loaded(&newly_loaded, core_count, config.app.max_loaded_tools)
    };

    Ok(LoadToolsResolution {
        newly_loaded,
        already_active,
        skipped_disabled,
        evicted,
    })
}

impl ToolMeta for Tool {
    const NAME: &'static str = "load_tools";
    const DESCRIPTION: &'static str = "Activate one or more deferred tools (or `@group` names) so their full JSON schemas become available on the next turn. Automatically returns any bound working-knowledge briefs/playbooks for newly loaded tools.";
    const PARAM_HINT: &'static str = "<tool|@group> [tool|@group ...]";
    const SHORT_SUMMARY: &'static str = "Activate deferred tools or @groups on demand so their full schemas are loaded on the next turn.";
    type Args = LoadToolsArgs;

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        let entry = map
            .entry("names".to_string())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
        if let serde_json::Value::Array(arr) = entry {
            arr.push(serde_json::Value::String(token.to_string()));
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("names")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .filter(|s| !s.is_empty())
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

pub(crate) fn execute_with_injected_sources(
    args: LoadToolsArgs,
    ctx: &ToolContext,
    injected_sources: Option<&HashSet<String>>,
) -> Result<String> {
    let res = resolve_load_tools_request(
        &args.names,
        &ctx.config,
        &ctx.session_tools,
        ctx.active_skill.as_deref(),
    )?;

    let mut parts = Vec::new();
    if !res.newly_loaded.is_empty() {
        parts.push(format!(
            "Activated tool schema(s) for next turn: {}.",
            res.newly_loaded.join(", ")
        ));
    }
    if !res.already_active.is_empty() {
        parts.push(format!(
            "Already active: {}.",
            res.already_active.join(", ")
        ));
    }
    if !res.skipped_disabled.is_empty() {
        parts.push(format!(
            "Skipped disabled group member(s): {}.",
            res.skipped_disabled.join(", ")
        ));
    }
    if !res.evicted.is_empty() {
        parts.push(format!(
            "Evicted oldest loaded tool(s) to stay within max_loaded_tools={}: {}.",
            ctx.config.app.max_loaded_tools,
            res.evicted.join(", ")
        ));
    }

    let summary = if parts.is_empty() {
        "No tools needed to be loaded.".to_string()
    } else {
        parts.join(" ")
    };

    // Surface read-only working-knowledge briefs once per newly activated
    // tool when the `knowledge` tool is enabled for this turn, sharing a
    // single `max_output_size`-aware budget across all loaded tools so
    // `load_tools` never trips the truncation modal, and skipping full
    // re-inlining for any pinned sources already inlined earlier in the
    // session or by an earlier tool in this same batch.
    let mut briefs = Vec::new();
    if !res.newly_loaded.is_empty()
        && crate::tools::is_tool_enabled_for_turn(
            crate::tools::knowledge::Tool::NAME,
            &ctx.config,
            &ctx.session_tools,
            ctx.active_skill.as_deref(),
        )
    {
        let ws_key = ctx.config.workspace_key();
        let mut remaining_output = ctx.max_output_size.saturating_sub(summary.len() + 64);
        let mut remaining_pinned = crate::tools::knowledge::effective_pinned_brief_budget(
            ctx.config.knowledge.max_pinned_brief_bytes,
            Some(ctx.max_output_size),
        );
        let mut seen_inlined = injected_sources.cloned().unwrap_or_default();
        for tool_name in &res.newly_loaded {
            // Keep enough output headroom for brief headers/footers and
            // indentation overhead so the rendered text fits cleanly.
            let output_pinned_cap = remaining_output.saturating_sub(256);
            let tool_pinned_budget = remaining_pinned.min(output_pinned_cap);
            if let Some(brief) =
                crate::tools::knowledge::format_tool_load_brief_with_budget_and_excluded(
                    &ctx.config.knowledge,
                    &ws_key,
                    tool_name,
                    tool_pinned_budget,
                    &seen_inlined,
                )
            {
                let needed = brief.text.len().saturating_add(2);
                if needed <= remaining_output {
                    remaining_output = remaining_output.saturating_sub(needed);
                    remaining_pinned = remaining_pinned.saturating_sub(brief.inlined_bytes);
                    seen_inlined.extend(brief.inlined_source_ids);
                    briefs.push(brief.text);
                } else if tool_pinned_budget > 0
                    && let Some(titles_brief) =
                        crate::tools::knowledge::format_tool_load_brief_with_budget_and_excluded(
                            &ctx.config.knowledge,
                            &ws_key,
                            tool_name,
                            0,
                            &seen_inlined,
                        )
                    && titles_brief.text.len().saturating_add(2) <= remaining_output
                {
                    remaining_output = remaining_output.saturating_sub(titles_brief.text.len() + 2);
                    remaining_pinned = 0;
                    briefs.push(titles_brief.text);
                }
            }
        }
    }

    if briefs.is_empty() {
        Ok(summary)
    } else {
        Ok(format!("{summary}\n\n{}", briefs.join("\n\n")))
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        execute_with_injected_sources(args, ctx, None)
    }
}
