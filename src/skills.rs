//! Skill system: parsing, discovery, inheritance, typed arguments,
//! template rendering, and hook management.

mod args;
pub mod check;
mod hooks;
mod parse;
mod resolve;
mod steps;
mod template;
mod types;

pub use args::{
    activate_skill_for_turn, apply_at_skill_to_turn, format_arg_value, resolve_skill_inputs,
    validate_arg_json_value, validate_turn_skill,
};
pub use hooks::{
    collect_after_turn_hooks, collect_due_hooks, format_hook_summary, interpolate_hook_args,
};
pub use parse::{
    DetailedSkillParse, discover_skills_with_groups, find_skill, parse_at_command,
    parse_skill_markdown, parse_skill_markdown_detailed, scan_skills_dir, split_toml_frontmatter,
};
pub use resolve::{
    check_skill_activation, replace_super_placeholder, resolve_skills, resolve_skills_with_groups,
};
pub use steps::{
    Gate, PLAN_GATE_DIRECTIVE, SkillStep, StepContext, VERDICT_DIRECTIVE,
    format_always_step_directive, format_completed_banner, format_step_banner, normalize_steps,
    plan_gate_failed, render_step_args, verdict_gate_failed,
};
pub use template::{TemplateContext, inspect_template, render_template};
pub use types::{
    HookTrigger, KNOWN_FRONTMATTER_KEYS, RESERVED_ARG_NAMES, SkillArgDef, SkillArgType,
    SkillDefinition, SkillHook,
};

use crate::{
    config::Config,
    session::PinnedPage,
    tools::{SessionToolState, ToolMeta as _, knowledge::KnowledgeCollectionEntry},
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn get_ci<'a, V>(map: &'a BTreeMap<String, V>, key: &str) -> Option<&'a V> {
    map.get(key).or_else(|| {
        map.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    })
}

/// Formats a compact `<deferred_tools>` catalog block for non-core enabled tools
/// that can be activated on demand with `load_tools`.
pub fn format_deferred_tools_catalog(
    deferred_tools: &[String],
    custom_groups: &BTreeMap<String, Vec<String>>,
) -> Option<String> {
    if deferred_tools.is_empty() {
        return None;
    }
    let mut lines = Vec::with_capacity(deferred_tools.len());
    for name in deferred_tools {
        let summary = crate::tools::tool_short_summary(name);
        lines.push(format!("- {name}: {summary}"));
    }
    let groups_hint = crate::tools::all_group_names(custom_groups)
        .into_iter()
        .map(|g| format!("`{g}`"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "<deferred_tools>\n\
         Additional enabled tools are available on demand. Call `load_tools(names: [...])` with tool names or `@group` names ({groups_hint}) to load their full schemas before using them if not already active:\n\
         {}\n\
         </deferred_tools>",
        lines.join("\n")
    ))
}

/// Formats session-scoped pinned web pages as a `<pinned_pages>` system-prompt block.
pub fn format_pinned_pages_for_prompt(pages: &[PinnedPage]) -> Option<String> {
    if pages.is_empty() {
        return None;
    }
    let mut out = String::from(
        "<pinned_pages>\nUser-pinned web pages for reference in this session (always available):\n",
    );
    for page in pages {
        let title = page.title.replace('"', "'");
        let url = page.url.replace('"', "'");
        let kind = page.captured_kind.replace('"', "'");
        let _ = writeln!(
            out,
            "<page id=\"{}\" title=\"{title}\" url=\"{url}\" captured=\"{kind}\">\n{}\n</page>",
            page.id,
            page.content.trim()
        );
    }
    out.push_str("</pinned_pages>");
    Some(out)
}

/// Maximum number of knowledge collections rendered into the `<knowledge>`
/// system-prompt catalog before summarizing the remainder.
pub const MAX_PROMPT_KNOWLEDGE_COLLECTIONS: usize = 30;

/// Formats the indexed knowledge collection names as a compact `<knowledge>`
/// system-prompt catalog. Intentionally omits source/chunk counts so routine
/// writes to existing collections do not invalidate the KV-cache prefix.
pub fn format_knowledge_collections_for_prompt(
    collections: &[KnowledgeCollectionEntry],
) -> Option<String> {
    format_knowledge_collections_for_prompt_with_tools(collections, |_| Vec::new())
}

/// Like [`format_knowledge_collections_for_prompt`], but additionally annotates
/// collections that have active per-tool working knowledge bindings
/// (e.g. `- image_gen (global; tools: image_gen)`).
pub fn format_knowledge_collections_for_prompt_with_tools<F>(
    collections: &[KnowledgeCollectionEntry],
    mut bound_tools: F,
) -> Option<String>
where
    F: FnMut(&str) -> Vec<String>,
{
    if collections.is_empty() {
        return None;
    }

    let mut has_bound_tools = false;
    let mut body = String::new();
    for entry in collections.iter().take(MAX_PROMPT_KNOWLEDGE_COLLECTIONS) {
        let tools = bound_tools(&entry.name);
        if tools.is_empty() {
            let _ = writeln!(body, "- {} ({})", entry.name, entry.scope_label());
        } else {
            has_bound_tools = true;
            let _ = writeln!(
                body,
                "- {} ({}; tools: {})",
                entry.name,
                entry.scope_label(),
                tools.join(", ")
            );
        }
    }
    let mut out = String::from(
        "<knowledge>\nAvailable knowledge collections (search with `knowledge(action: \"query\", collection: \"...\")`; omit `collection` to search all):\n",
    );
    out.push_str(&body);
    let omitted = collections
        .len()
        .saturating_sub(MAX_PROMPT_KNOWLEDGE_COLLECTIONS);
    if omitted > 0 {
        let _ = writeln!(
            out,
            "... and {omitted} more (use `knowledge(action: \"list\")` to view all)"
        );
    }
    if has_bound_tools {
        out.push_str(
            "Note: collections tagged `tools: ...` automatically surface their working-knowledge briefs/playbooks when you activate those tools via `load_tools` — wait for the brief instead of calling `knowledge(action: \"query\")` alongside `load_tools`.\n",
        );
    }
    out.push_str("</knowledge>");
    Some(out)
}

/// Returns the knowledge collections declared/inherited by `active_skill` (if any).
#[must_use]
pub fn active_skill_knowledge_collections(
    config: &Config,
    active_skill: Option<&str>,
) -> Vec<String> {
    let Some(skill_name) = active_skill else {
        return Vec::new();
    };
    let Some(skill) = find_skill(config, skill_name) else {
        return Vec::new();
    };
    skill.knowledge.clone()
}

/// Composes the full system prompt for a turn, incorporating the base prompt,
/// memory blocks, pinned pages, active skill prompt, and (when applicable) the
/// compact `<deferred_tools>` and `<knowledge>` catalogs.
///
/// The active `<plan>` is intentionally excluded here and appended ephemerally
/// to the tail of the message list in `Provider::build_turn_payload` so plan
/// mutations do not invalidate the KV cache prefix.
#[allow(clippy::too_many_arguments)]
pub fn compose_system_prompt_for_turn(
    base_system_prompt: &str,
    active_skill: Option<&str>,
    skill_args: Option<&str>,
    raw_skill_args: Option<&str>,
    skill_inputs: &BTreeMap<String, Value>,
    config: &Config,
    enable_tools: bool,
    session_tools: &SessionToolState,
    pinned_pages: &[PinnedPage],
) -> String {
    let mut sections = Vec::new();
    if !base_system_prompt.trim().is_empty() {
        sections.push(base_system_prompt.trim().to_string());
    }

    if let Some(mem_block) = config
        .effective_memory()
        .format_for_prompt(config.app.memory_include_date)
    {
        sections.push(mem_block);
    }

    if let Some(pinned_block) = format_pinned_pages_for_prompt(pinned_pages) {
        sections.push(pinned_block);
    }

    if let Some(skill_name) = active_skill
        && let Some(skill) = find_skill(config, skill_name)
    {
        let args = skill_args.unwrap_or("").trim();
        let raw_args = raw_skill_args.or(skill_args).unwrap_or("").trim();
        let tmpl_ctx = TemplateContext {
            skill_name: &skill.name,
            args,
            raw_args,
            last_response: None,
            inputs: skill_inputs,
        };
        let (referenced_vars, _) = inspect_template(&skill.prompt);
        let prompt_body = render_template(&skill.prompt, &tmpl_ctx).trim().to_string();

        let mut block = String::new();

        let unreferenced_inputs: Vec<String> = skill_inputs
            .iter()
            .filter(|(k, _)| !referenced_vars.iter().any(|v| v.eq_ignore_ascii_case(k)))
            .map(|(k, v)| format!("{k}={}", format_arg_value(v)))
            .collect();
        if !unreferenced_inputs.is_empty() {
            let _ = writeln!(block, "Skill inputs: {}", unreferenced_inputs.join(", "));
        }

        if !skill.knowledge.is_empty()
            && enable_tools
            && crate::tools::is_tool_enabled_for_turn(
                crate::tools::knowledge::Tool::NAME,
                config,
                session_tools,
                active_skill,
            )
        {
            let _ = writeln!(
                block,
                "Skill knowledge collections: {} (query with `knowledge(action: \"query\", collection: \"...\")`)",
                skill.knowledge.join(", ")
            );
        }

        if !prompt_body.is_empty() {
            let _ = writeln!(block, "{prompt_body}");
        } else if args.is_empty() && unreferenced_inputs.is_empty() {
            let _ = writeln!(block, "Active skill: {}", skill.description);
        }

        let prompt_used_args = referenced_vars
            .iter()
            .any(|v| v == "args" || v == "raw_args");
        if !args.is_empty() && !prompt_used_args {
            let _ = writeln!(block, "\nUser arguments / instructions: {args}");
        }
        sections.push(format!(
            "<skill name=\"{}\">\n{}\n</skill>",
            skill.name,
            block.trim_end()
        ));
    }

    if enable_tools {
        let deferred =
            crate::tools::TurnToolSet::new(config, session_tools, active_skill).deferred_catalog();
        if let Some(deferred_block) = format_deferred_tools_catalog(&deferred, &config.tool_groups)
        {
            sections.push(deferred_block);
        }

        if crate::tools::is_tool_enabled_for_turn(
            crate::tools::knowledge::Tool::NAME,
            config,
            session_tools,
            active_skill,
        ) {
            if config.knowledge.prompt_collections
                && let Some(knowledge_block) = format_knowledge_collections_for_prompt_with_tools(
                    &config.knowledge_collections,
                    |collection| {
                        config
                            .knowledge
                            .tools_bound_to_collection(collection)
                            .into_iter()
                            .filter(|tool| {
                                crate::tools::is_tool_enabled_for_turn(
                                    tool,
                                    config,
                                    session_tools,
                                    active_skill,
                                )
                            })
                            .collect()
                    },
                )
            {
                sections.push(knowledge_block);
            }

            let core_tools =
                crate::tools::TurnToolSet::new(config, session_tools, active_skill).core();
            let playbook_budget = config
                .active_tool_playbook_budget
                .unwrap_or(config.knowledge.max_pinned_brief_bytes);
            if let Some(playbooks_block) = crate::tools::knowledge::format_tool_playbooks_for_prompt(
                &config.knowledge,
                &config.tool_playbooks,
                &core_tools,
                playbook_budget,
            ) {
                sections.push(playbooks_block);
            }
        }
    }

    sections.join("\n\n")
}
