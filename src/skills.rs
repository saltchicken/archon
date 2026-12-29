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
    discover_skills_with_groups, find_skill, parse_at_command, parse_skill_markdown,
    parse_skill_markdown_detailed, scan_skills_dir, split_toml_frontmatter,
};
pub use resolve::{
    check_skill_activation, replace_super_placeholder, resolve_skills, resolve_skills_with_groups,
};
pub use steps::{
    Gate, PLAN_GATE_DIRECTIVE, SkillStep, StepContext, VERDICT_DIRECTIVE,
    format_always_step_directive, format_completed_banner, format_step_banner, plan_gate_failed,
    render_step_args, verdict_gate_failed,
};
pub use template::{TemplateContext, inspect_template, render_template};
pub use types::{
    HookTrigger, KNOWN_FRONTMATTER_KEYS, RESERVED_ARG_NAMES, SkillArgDef, SkillArgType,
    SkillDefinition, SkillHook,
};

use crate::{
    config::{Config, KnowledgeSettings},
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

/// Formats the `<knowledge>` system-prompt block.
///
/// When `knowledge.tool_knowledge` is enabled (the default first-class opt-out
/// mode), pure per-tool collections (those named after and bound exclusively to
/// a single tool) are summarized with a single note rather than enumerated by
/// name, and only collections outside that default mapping (standalone topic
/// collections, custom-named tool collections, and shared multi-tool
/// collections) are listed under `Other collections:`.
///
/// Intentionally omits source/chunk counts so routine writes to existing
/// collections do not invalidate the KV-cache prefix.
pub fn format_knowledge_collections_for_prompt_with_tools<F>(
    collections: &[KnowledgeCollectionEntry],
    knowledge: &KnowledgeSettings,
    mut is_tool_enabled: F,
) -> Option<String>
where
    F: FnMut(&str) -> bool,
{
    if !knowledge.tool_knowledge && collections.is_empty() {
        return None;
    }

    let mut listed: Vec<(String, bool)> = Vec::new();
    for entry in collections {
        let all_bound = knowledge.tools_bound_to_collection(&entry.name);
        let bound_to_archon = knowledge.is_collection_bound_to_archon(&entry.name);
        let is_pure_tool_collection = knowledge.tool_knowledge
            && !bound_to_archon
            && all_bound.len() == 1
            && all_bound[0].eq_ignore_ascii_case(&entry.name);
        let is_pure_archon_collection = bound_to_archon
            && all_bound.is_empty()
            && entry
                .name
                .eq_ignore_ascii_case(crate::config::ARCHON_KNOWLEDGE_COLLECTION);
        if is_pure_tool_collection || is_pure_archon_collection {
            continue;
        }
        let enabled_tools: Vec<String> = all_bound
            .into_iter()
            .filter(|tool| is_tool_enabled(tool))
            .collect();
        match (bound_to_archon, enabled_tools.is_empty()) {
            (false, true) => listed.push((format!("- {}", entry.name), false)),
            (false, false) => listed.push((
                format!("- {} (tools: {})", entry.name, enabled_tools.join(", ")),
                true,
            )),
            (true, true) => listed.push((format!("- {} (archon)", entry.name), false)),
            (true, false) => listed.push((
                format!(
                    "- {} (archon; tools: {})",
                    entry.name,
                    enabled_tools.join(", ")
                ),
                true,
            )),
        }
    }

    let mut out = String::from("<knowledge>\n");
    if knowledge.tool_knowledge {
        out.push_str(
            "Each tool (except `knowledge` and `load_tools`) has its own collection named after the tool; it is only created once something has been learned for that tool.\n",
        );
        if let Some(archon_cfg) = knowledge.archon_config() {
            let write_col = archon_cfg.resolved_write_collection();
            let _ = writeln!(
                out,
                "Archon itself also has a general cross-tool working-knowledge collection (`{write_col}`, created once something is learned; pinned playbooks and a title index surface automatically in `<archon_knowledge>`)."
            );
        }
        if !listed.is_empty() {
            out.push_str("\nOther collections:\n");
        }
    } else {
        out.push_str("Available knowledge collections:\n");
    }

    let mut has_extra_bound_tools = false;
    for (line, has_tools) in listed.iter().take(MAX_PROMPT_KNOWLEDGE_COLLECTIONS) {
        has_extra_bound_tools |= *has_tools;
        let _ = writeln!(out, "{line}");
    }
    let omitted = listed
        .len()
        .saturating_sub(MAX_PROMPT_KNOWLEDGE_COLLECTIONS);
    if omitted > 0 {
        let _ = writeln!(
            out,
            "... and {omitted} more (use `knowledge(action: \"list\")` to view all)"
        );
    }

    out.push_str(
        "\nSearch with `knowledge(action: \"query\", collection: \"...\")` (omit `collection` to search all), and record reusable gotchas or fixes with `knowledge(action: \"add\", collection: \"...\", kind: \"lesson\", ...)`.\n",
    );
    if knowledge.tool_knowledge {
        out.push_str(
            "Working-knowledge briefs/playbooks surface automatically when you activate a tool via `load_tools` — wait for the brief instead of calling `knowledge(action: \"query\")` alongside `load_tools`.",
        );
        if has_extra_bound_tools {
            out.push_str(" Collections tagged `tools: ...` are additionally bound to those tools.");
        }
        out.push('\n');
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

/// Formats the active `<workspace>` system-prompt block from `config.workspace`
/// (plus any configured `app.read_roots` / `app.write_roots` when tools are
/// enabled).
///
/// Pure and I/O-free: reads `config.workspace` directly without falling back to
/// `std::env::current_dir()`, so callers with `Config::default()` (such as unit
/// tests) remain deterministic while real sessions — which always populate
/// `config.workspace` at startup and on `/cd` — expose the canonical working
/// directory.
#[must_use]
pub fn format_workspace_for_prompt(config: &Config, enable_tools: bool) -> Option<String> {
    let workspace = config
        .workspace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;

    let mut lines = vec![format!("Current working directory: {workspace}")];
    if enable_tools {
        let read_roots: Vec<&str> = config
            .app
            .read_roots
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if !read_roots.is_empty() {
            lines.push(format!(
                "Extra readable roots (`app.read_roots`): {}",
                read_roots.join(", ")
            ));
        }
        let write_roots: Vec<&str> = config
            .app
            .write_roots
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if !write_roots.is_empty() {
            lines.push(format!(
                "Extra writable roots (`app.write_roots`, also readable): {}",
                write_roots.join(", ")
            ));
        }
    }

    Some(format!("<workspace>\n{}\n</workspace>", lines.join("\n")))
}

/// Composes the full system prompt for a turn, incorporating the base prompt,
/// memory blocks, pinned pages, active skill prompt, (when applicable) the
/// compact `<deferred_tools>` and `<knowledge>` catalogs, and the active
/// `<workspace>` block (placed at the tail so a mid-session `/cd` preserves
/// KV-cache prefix hits for all earlier static sections).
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
    compose_system_prompt_for_session(
        base_system_prompt,
        active_skill,
        skill_args,
        raw_skill_args,
        skill_inputs,
        config,
        enable_tools,
        session_tools,
        pinned_pages,
        None,
    )
}

/// Same as [`compose_system_prompt_for_turn`], additionally injecting any
/// inline-pinned local files (`<pinned_files>`) for `session_id` alongside
/// `<pinned_pages>`.
#[allow(clippy::too_many_arguments)]
pub fn compose_system_prompt_for_session(
    base_system_prompt: &str,
    active_skill: Option<&str>,
    skill_args: Option<&str>,
    raw_skill_args: Option<&str>,
    skill_inputs: &BTreeMap<String, Value>,
    config: &Config,
    enable_tools: bool,
    session_tools: &SessionToolState,
    pinned_pages: &[PinnedPage],
    session_id: Option<&str>,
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

    if let Some(sid) = session_id
        && let Some(pinned_files_block) = crate::file_registry::format_pinned_files_for_prompt(sid)
    {
        sections.push(pinned_files_block);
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
                    &config.knowledge,
                    |tool| {
                        crate::tools::is_tool_enabled_for_turn(
                            tool,
                            config,
                            session_tools,
                            active_skill,
                        )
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
            let mut archon_rendered_ids = std::collections::HashSet::new();
            let mut remaining_playbook_budget = playbook_budget;
            if let Some((archon_block, cov)) =
                crate::tools::knowledge::format_archon_knowledge_for_prompt(
                    &config.knowledge,
                    config.archon_knowledge.as_ref(),
                    playbook_budget,
                )
            {
                archon_rendered_ids.extend(cov.rendered_source_ids);
                remaining_playbook_budget = playbook_budget.saturating_sub(cov.used_bytes);
                sections.push(archon_block);
            }
            if let Some(playbooks_block) =
                crate::tools::knowledge::format_tool_playbooks_for_prompt_excluding(
                    &config.knowledge,
                    &config.tool_playbooks,
                    &core_tools,
                    remaining_playbook_budget,
                    &archon_rendered_ids,
                )
            {
                sections.push(playbooks_block);
            }
        }
    }

    if let Some(workspace_block) = format_workspace_for_prompt(config, enable_tools) {
        sections.push(workspace_block);
    }

    sections.join("\n\n")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Memory;

    #[test]
    fn format_workspace_for_prompt_omits_when_unset_or_blank() {
        let mut cfg = Config::default();
        assert_eq!(format_workspace_for_prompt(&cfg, true), None);
        cfg.workspace = Some("   ".into());
        assert_eq!(format_workspace_for_prompt(&cfg, true), None);
    }

    #[test]
    fn format_workspace_for_prompt_renders_cwd_and_optional_roots() {
        let mut cfg = Config {
            workspace: Some("/tmp/my-project".into()),
            ..Config::default()
        };

        // Without extra roots, only the current working directory is emitted.
        assert_eq!(
            format_workspace_for_prompt(&cfg, true).as_deref(),
            Some("<workspace>\nCurrent working directory: /tmp/my-project\n</workspace>")
        );

        // With read_roots / write_roots configured, include them when tools are enabled...
        cfg.app.read_roots = vec!["~/.cargo/registry/src".into(), "  ".into()];
        cfg.app.write_roots = vec!["~/projects".into(), "/tmp".into()];
        assert_eq!(
            format_workspace_for_prompt(&cfg, true).as_deref(),
            Some(
                "<workspace>\n\
                 Current working directory: /tmp/my-project\n\
                 Extra readable roots (`app.read_roots`): ~/.cargo/registry/src\n\
                 Extra writable roots (`app.write_roots`, also readable): ~/projects, /tmp\n\
                 </workspace>"
            )
        );

        // ...and omit tool-only roots when tools are disabled.
        assert_eq!(
            format_workspace_for_prompt(&cfg, false).as_deref(),
            Some("<workspace>\nCurrent working directory: /tmp/my-project\n</workspace>")
        );
    }

    #[test]
    fn compose_system_prompt_places_workspace_at_tail_and_independent_of_memory() {
        let mut cfg = Config {
            memory: Memory::new(vec!["ignored".into()], false),
            workspace: Some("/tmp/dir-a".into()),
            ..Config::default()
        };
        let st = SessionToolState::default();
        let empty = BTreeMap::new();

        let prompt_a =
            compose_system_prompt_for_turn("Base.", None, None, None, &empty, &cfg, true, &st, &[]);
        assert!(!prompt_a.contains("<memory>"));
        assert!(
            prompt_a.ends_with("<workspace>\nCurrent working directory: /tmp/dir-a\n</workspace>"),
            "expected `<workspace>` at tail of system prompt, got:\n{prompt_a}"
        );

        // Changing workspace (e.g. via `/cd`) preserves the entire preceding prefix verbatim.
        cfg.workspace = Some("/tmp/dir-b".into());
        let prompt_b =
            compose_system_prompt_for_turn("Base.", None, None, None, &empty, &cfg, true, &st, &[]);
        let prefix_a = prompt_a.split("<workspace>").next().unwrap();
        let prefix_b = prompt_b.split("<workspace>").next().unwrap();
        assert_eq!(prefix_a, prefix_b);
        assert!(
            prompt_b.ends_with("<workspace>\nCurrent working directory: /tmp/dir-b\n</workspace>")
        );
    }
}
