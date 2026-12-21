use super::{
    BlockingTool, SessionToolState, ToolContext, ToolMeta,
    executor::approval,
    executor::utils::{
        edit::{EditHunk, apply_hunks_to_str},
        fs::{atomic_write_file, read_file_contents},
        path::ensure_parent_dir,
    },
    parse_args,
};
use crate::config::{Config, expand_tilde, format_tilde_path};
use crate::skills::check as skill_check;
use crate::skills::{
    Gate, HookTrigger, SkillArgDef, SkillDefinition, SkillHook, SkillStep, format_hook_summary,
    parse_skill_markdown_detailed, resolve_skills_with_groups, scan_skills_dir,
    split_toml_frontmatter,
};
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

pub struct Tool;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkillAction {
    /// List available skills in the configured skills directory with their trigger commands, tools, and descriptions.
    List,
    /// Read a skill's `SKILL.md` definition with optional 1-based `[start_line, end_line]`.
    Read,
    /// Create a new skill (`SKILL.md` with `+++` TOML frontmatter and markdown prompt).
    Create,
    /// Modify an existing skill by updating its frontmatter fields (`description`, `command`, `extends`, `abstract`, `tools`, `auto_approve`, `knowledge`, `hooks`, `args`, `steps`, `max_iterations`), replacing its `prompt`/`content`, or applying disjoint search/replace `edits` hunks to `SKILL.md`.
    #[serde(alias = "edit", alias = "update")]
    Modify,
    /// Validate skills (`SKILL.md` frontmatter, `extends` chains, tool names, hook argument JSON Schemas, typed `[[args]]`, and template variables).
    Check,
}

#[derive(Deserialize, JsonSchema)]
pub struct SkillArgs {
    /// The skill operation to perform: `list`, `read`, `create`, `modify`, or `check`.
    pub action: SkillAction,
    /// Skill name or `@command` trigger (required for `read`, `create`, and `modify`; optional filter for `list` and `check`).
    #[serde(default)]
    pub name: String,
    /// Optional short description of the skill (for `create` or `modify` frontmatter).
    #[serde(default)]
    pub description: Option<String>,
    /// Optional `@command` trigger shorthand without leading `@` (for `create` or `modify` frontmatter; defaults to `name` on `create`).
    #[serde(default)]
    pub command: Option<String>,
    /// Optional parent skill name(s) to inherit tools, hooks, typed args, and prompt from (e.g. `["base-rust"]`).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    pub extends: Option<Vec<String>>,
    /// If true, marks this skill as a reusable base skill that can be extended via `extends` but not invoked directly via `@name`.
    #[serde(default, rename = "abstract")]
    pub is_abstract: Option<bool>,
    /// Optional list of tool names enabled when this skill is active (for `create` or `modify` frontmatter, e.g. `["cargo", "git"]`; prefix with `!` to exclude an inherited tool).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    pub tools: Option<Vec<String>>,
    /// Optional list of auto-approval rules active while this skill is running (for `create` or `modify` frontmatter, e.g. `["edit_file", "cargo:check"]`; prefix with `!` to negate an inherited rule).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    pub auto_approve: Option<Vec<String>>,
    /// Optional list of knowledge collection names associated with this skill (for `create` or `modify` frontmatter, e.g. `["coder", "archon-implementation"]`; prefix with `!` to drop an inherited collection).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    pub knowledge: Option<Vec<String>>,
    /// Optional list of tool hooks executed automatically when this skill is used (for `create` or `modify` frontmatter, e.g. `[{"trigger": "on_activate", "tool": "repo_map", "args": {"action": "tree"}}]`; string values in `args` may reference `{{last_response}}`, `{{args}}`, or declared `{{arg_name}}` placeholders).
    #[serde(default)]
    pub hooks: Option<Vec<SkillHook>>,
    /// Optional typed input argument declarations (`[[args]]`) for `create` or `modify` frontmatter.
    #[serde(default)]
    pub args: Option<Vec<SkillArgDef>>,
    /// Optional ordered list of steps (`[[steps]]`) for creating/modifying a multi-step skill.
    #[serde(default)]
    pub steps: Option<Vec<SkillStep>>,
    /// Optional loop-cycle cap (`max_iterations`) for a multi-step skill.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub max_iterations: Option<usize>,

    /// Optional markdown prompt body for `SKILL.md` (without `+++` frontmatter) when `action` is `create` or `modify`.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Optional full file content when `action` is `create` or `modify` (can be a complete `SKILL.md` with `+++` frontmatter).
    #[serde(default)]
    pub content: Option<String>,
    /// Disjoint search/replace hunks when `action` is `modify` (applied to `SKILL.md`).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_object_or_list"
    )]
    pub edits: Vec<EditHunk>,
    /// Optional 1-based starting line number (inclusive) when `action` is `read`.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub start_line: Option<usize>,
    /// Optional 1-based ending line number (inclusive) when `action` is `read`.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub end_line: Option<usize>,
}

impl SkillArgs {
    fn has_frontmatter_overrides(&self) -> bool {
        self.description.is_some()
            || self.command.is_some()
            || self.extends.is_some()
            || self.is_abstract.is_some()
            || self.tools.is_some()
            || self.auto_approve.is_some()
            || self.knowledge.is_some()
            || self.hooks.is_some()
            || self.args.is_some()
            || self.steps.is_some()
            || self.max_iterations.is_some()
    }
}

struct ResolvedSkill {
    definition: SkillDefinition,
    skill_dir: PathBuf,
    skill_md_path: PathBuf,
}

fn skills_root(ctx: &ToolContext) -> PathBuf {
    expand_tilde(&ctx.config.app.skills_dir)
}

fn clean_skill_query(raw: &str) -> &str {
    raw.trim().trim_start_matches(['@', '/']).trim()
}

fn validate_skill_slug(raw: &str, field: &str) -> Result<String> {
    let cleaned = clean_skill_query(raw);
    if cleaned.is_empty() {
        bail!("'{field}' is required and cannot be empty");
    }
    if cleaned.starts_with(['.', '-']) {
        bail!("Invalid {field} '{cleaned}': cannot start with '.' or '-'");
    }
    if !cleaned
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        bail!("Invalid {field} '{cleaned}': only ASCII letters, digits, '-', and '_' are allowed");
    }
    Ok(cleaned.to_string())
}

fn locate_skill_in_dir(root: &Path, query: &str) -> Option<ResolvedSkill> {
    for skill in scan_skills_dir(root) {
        let dir_path = skill.dir_path.clone()?;
        let dir_name = dir_path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let matches = skill.name.eq_ignore_ascii_case(query)
            || (!skill.command.is_empty() && skill.command.eq_ignore_ascii_case(query))
            || dir_name.eq_ignore_ascii_case(query);
        if !matches {
            continue;
        }

        let dir_md = dir_path.join("SKILL.md");
        let flat_md = dir_path.with_extension("md");
        let skill_md_path = if dir_md.is_file() || !flat_md.is_file() {
            dir_md
        } else {
            flat_md
        };

        return Some(ResolvedSkill {
            definition: skill,
            skill_dir: dir_path,
            skill_md_path,
        });
    }
    None
}

fn resolve_existing_skill(raw_name: &str, ctx: &ToolContext) -> Result<ResolvedSkill> {
    let query = clean_skill_query(raw_name);
    if query.is_empty() {
        bail!("'name' is required to identify the skill");
    }

    let root = skills_root(ctx);
    locate_skill_in_dir(&root, query)
        .with_context(|| format!("Skill '{query}' not found in skills directory"))
}

#[allow(clippy::too_many_arguments)]
fn format_skill_document(
    name: &str,
    description: &str,
    command: &str,
    extends: &[String],
    is_abstract: bool,
    tools: &[String],
    auto_approve: &[String],
    knowledge: &[String],
    hooks: &[SkillHook],
    skill_args: &[SkillArgDef],
    steps: &[SkillStep],
    max_iterations: Option<usize>,
    extra: Option<&toml::Table>,
    prompt: &str,
) -> Result<String> {
    let mut table = toml::Table::new();
    table.insert("name".into(), toml::Value::String(name.trim().to_string()));
    table.insert(
        "description".into(),
        toml::Value::String(description.trim().to_string()),
    );
    let clean_cmd = clean_skill_query(command);
    if !clean_cmd.is_empty() && !is_abstract {
        table.insert("command".into(), toml::Value::String(clean_cmd.to_string()));
    }
    let clean_extends: Vec<String> = extends
        .iter()
        .map(|e| clean_skill_query(e).to_string())
        .filter(|e| !e.is_empty())
        .collect();
    if clean_extends.len() == 1 {
        table.insert(
            "extends".into(),
            toml::Value::String(clean_extends[0].clone()),
        );
    } else if clean_extends.len() > 1 {
        table.insert(
            "extends".into(),
            toml::Value::Array(clean_extends.into_iter().map(toml::Value::String).collect()),
        );
    }
    if is_abstract {
        table.insert("abstract".into(), toml::Value::Boolean(true));
    }

    let clean_tools: Vec<toml::Value> = tools
        .iter()
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .map(|t| toml::Value::String(t.to_string()))
        .collect();
    if !clean_tools.is_empty() || (extends.is_empty() && steps.is_empty()) {
        table.insert("tools".into(), toml::Value::Array(clean_tools));
    }

    let clean_auto_approve: Vec<toml::Value> = auto_approve
        .iter()
        .map(|r| r.trim())
        .filter(|r| !r.is_empty())
        .map(|r| toml::Value::String(r.to_string()))
        .collect();
    if !clean_auto_approve.is_empty() {
        table.insert(
            "auto_approve".into(),
            toml::Value::Array(clean_auto_approve),
        );
    }

    let clean_knowledge: Vec<toml::Value> = knowledge
        .iter()
        .map(|k| k.trim())
        .filter(|k| !k.is_empty())
        .map(|k| toml::Value::String(k.to_string()))
        .collect();
    if !clean_knowledge.is_empty() {
        table.insert("knowledge".into(), toml::Value::Array(clean_knowledge));
    }

    let mut clean_args = Vec::new();
    for a in skill_args.iter().filter(|a| !a.name.trim().is_empty()) {
        let val = toml::Value::try_from(a).with_context(|| {
            format!(
                "Failed to serialize argument '{}' to TOML (TOML does not support null values)",
                a.name
            )
        })?;
        clean_args.push(val);
    }
    if !clean_args.is_empty() {
        table.insert("args".into(), toml::Value::Array(clean_args));
    }

    let clean_hooks: Vec<toml::Value> = hooks
        .iter()
        .filter(|h| !h.tool.trim().is_empty())
        .map(|h| {
            let mut ht = toml::Table::new();
            if h.trigger != HookTrigger::OnActivate {
                ht.insert(
                    "trigger".into(),
                    toml::Value::String(h.trigger.as_str().to_string()),
                );
            }
            ht.insert(
                "tool".into(),
                toml::Value::String(h.tool.trim().to_string()),
            );
            if let Some(obj) = h.args.as_object().filter(|o| !o.is_empty())
                && let Ok(toml_args) = toml::Value::try_from(obj.clone())
            {
                ht.insert("args".into(), toml_args);
            }
            toml::Value::Table(ht)
        })
        .collect();
    if !clean_hooks.is_empty() {
        table.insert("hooks".into(), toml::Value::Array(clean_hooks));
    }

    if let Some(max_iter) = max_iterations {
        table.insert(
            "max_iterations".into(),
            toml::Value::Integer(max_iter as i64),
        );
    }

    let clean_steps: Vec<toml::Value> = steps
        .iter()
        .filter(|s| !s.skill.trim().is_empty())
        .map(|s| {
            let mut st = toml::Table::new();
            let label = s.label.trim();
            if !label.is_empty() {
                st.insert("label".into(), toml::Value::String(label.to_string()));
            }
            st.insert(
                "skill".into(),
                toml::Value::String(s.skill.trim().trim_start_matches('@').to_string()),
            );
            let step_args = s.args.trim();
            if !step_args.is_empty() {
                st.insert("args".into(), toml::Value::String(step_args.to_string()));
            }
            if s.gate != Gate::Always {
                st.insert(
                    "gate".into(),
                    toml::Value::String(s.gate.as_str().to_string()),
                );
            }
            if let Some(ref target) = s.loop_to {
                let t = target.trim().trim_start_matches('@');
                if !t.is_empty() {
                    st.insert("loop_to".into(), toml::Value::String(t.to_string()));
                }
            }
            toml::Value::Table(st)
        })
        .collect();
    if !clean_steps.is_empty() {
        table.insert("steps".into(), toml::Value::Array(clean_steps));
    }

    if let Some(ext) = extra {
        for (k, v) in ext {
            if !matches!(
                k.as_str(),
                "name"
                    | "description"
                    | "command"
                    | "extends"
                    | "abstract"
                    | "tools"
                    | "auto_approve"
                    | "knowledge"
                    | "hooks"
                    | "args"
                    | "steps"
                    | "max_iterations"
            ) {
                table.insert(k.clone(), v.clone());
            }
        }
    }

    let fm_str = toml::to_string_pretty(&table).context("Failed to serialize skill frontmatter")?;
    let body = prompt.trim();
    if body.is_empty() {
        Ok(format!("+++\n{fm_str}+++\n"))
    } else {
        Ok(format!("+++\n{fm_str}+++\n{body}\n"))
    }
}

fn validate_and_parse_skill_doc(raw: &str, fallback_dir: &Path) -> Result<(toml::Table, String)> {
    let trimmed = raw.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with("+++") {
        let (Some(fm_str), body) = split_toml_frontmatter(trimmed) else {
            bail!(
                "Invalid skill markdown: opening '+++' frontmatter fence is missing a closing '+++' line"
            );
        };
        let table: toml::Table =
            toml::from_str(fm_str).context("Invalid TOML in skill '+++' frontmatter")?;
        let detailed = parse_skill_markdown_detailed(trimmed, fallback_dir);
        if let Some(err) = detailed.frontmatter_error {
            bail!("Invalid skill frontmatter: {err}");
        }
        if detailed.definition.is_none() {
            bail!("Invalid skill definition: skill 'name' could not be resolved");
        }
        Ok((table, body.to_string()))
    } else {
        Ok((toml::Table::new(), trimmed.to_string()))
    }
}

fn table_string(table: &toml::Table, key: &str) -> Option<String> {
    table
        .get(key)
        .and_then(toml::Value::as_str)
        .map(String::from)
}

fn table_string_vec(table: &toml::Table, key: &str) -> Option<Vec<String>> {
    let arr = table.get(key)?.as_array()?;
    Some(
        arr.iter()
            .filter_map(toml::Value::as_str)
            .map(String::from)
            .collect(),
    )
}

fn table_hooks(table: &toml::Table) -> Option<Vec<SkillHook>> {
    let val = table.get("hooks")?.clone();
    val.try_into::<Vec<SkillHook>>().ok()
}

fn table_string_or_vec(table: &toml::Table, key: &str) -> Option<Vec<String>> {
    match table.get(key)? {
        toml::Value::String(s) => Some(vec![s.clone()]),
        toml::Value::Array(arr) => Some(
            arr.iter()
                .filter_map(toml::Value::as_str)
                .map(String::from)
                .collect(),
        ),
        _ => None,
    }
}

fn table_args(table: &toml::Table) -> Option<Vec<SkillArgDef>> {
    let val = table.get("args")?.clone();
    val.try_into::<Vec<SkillArgDef>>().ok()
}

fn table_steps(table: &toml::Table) -> Option<Vec<SkillStep>> {
    let val = table.get("steps")?.clone();
    val.try_into::<Vec<SkillStep>>().ok()
}

fn table_max_iterations(table: &toml::Table) -> Option<usize> {
    table
        .get("max_iterations")
        .and_then(toml::Value::as_integer)
        .and_then(|v| usize::try_from(v).ok())
}

fn check_unknown_tools(
    tools: &[String],
    custom_groups: &std::collections::BTreeMap<String, Vec<String>>,
) -> Option<String> {
    let cleaned: Vec<String> = tools
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .map(|t| t.strip_prefix('!').unwrap_or(t).trim())
        .filter(|&t| !t.is_empty())
        .map(str::to_string)
        .collect();
    let Err(unknown) = super::expand_tool_spec_checked(&cleaned, custom_groups) else {
        return None;
    };
    Some(format!(
        "[Note: unrecognized tool name(s) in `tools`: {}. {}]",
        unknown.join(", "),
        super::format_valid_tools_and_groups(custom_groups)
    ))
}

fn normalize_doc_newlines(raw: &str) -> String {
    let mut normalized = raw.replace("\r\n", "\n");
    if !normalized.ends_with('\n') {
        normalized.push('\n');
    }
    normalized
}

#[allow(clippy::too_many_arguments)]
fn merge_and_format_skill_doc(
    args: &SkillArgs,
    table: &toml::Table,
    fallback_name: &str,
    fallback_desc: &str,
    fallback_cmd: &str,
    fallback_extends: &[String],
    fallback_abstract: bool,
    fallback_tools: &[String],
    fallback_auto_approve: &[String],
    fallback_knowledge: &[String],
    fallback_hooks: &[SkillHook],
    fallback_args: &[SkillArgDef],
    fallback_steps: &[SkillStep],
    fallback_max_iterations: Option<usize>,
    body: &str,
    validate_cmd: bool,
) -> Result<String> {
    let name = table_string(table, "name").unwrap_or_else(|| fallback_name.to_string());
    let desc = args
        .description
        .clone()
        .or_else(|| table_string(table, "description"))
        .unwrap_or_else(|| fallback_desc.to_string());
    let cmd = args
        .command
        .clone()
        .or_else(|| table_string(table, "command"))
        .unwrap_or_else(|| fallback_cmd.to_string());
    if validate_cmd && !cmd.is_empty() {
        validate_skill_slug(&cmd, "command")?;
    }
    let extends = args
        .extends
        .clone()
        .or_else(|| table_string_or_vec(table, "extends"))
        .unwrap_or_else(|| fallback_extends.to_vec());
    let is_abstract = args
        .is_abstract
        .or_else(|| table.get("abstract").and_then(toml::Value::as_bool))
        .unwrap_or(fallback_abstract);
    let tools = args
        .tools
        .clone()
        .or_else(|| table_string_vec(table, "tools"))
        .unwrap_or_else(|| fallback_tools.to_vec());
    let auto_approve = args
        .auto_approve
        .clone()
        .or_else(|| table_string_vec(table, "auto_approve"))
        .unwrap_or_else(|| fallback_auto_approve.to_vec());
    let knowledge = args
        .knowledge
        .clone()
        .or_else(|| table_string_or_vec(table, "knowledge"))
        .unwrap_or_else(|| fallback_knowledge.to_vec());
    let hooks = args
        .hooks
        .clone()
        .or_else(|| table_hooks(table))
        .unwrap_or_else(|| fallback_hooks.to_vec());
    let skill_args = args
        .args
        .clone()
        .or_else(|| table_args(table))
        .unwrap_or_else(|| fallback_args.to_vec());
    let steps = args
        .steps
        .clone()
        .or_else(|| table_steps(table))
        .unwrap_or_else(|| fallback_steps.to_vec());
    let max_iterations = args
        .max_iterations
        .or_else(|| table_max_iterations(table))
        .or(fallback_max_iterations);
    format_skill_document(
        &name,
        &desc,
        &cmd,
        &extends,
        is_abstract,
        &tools,
        &auto_approve,
        &knowledge,
        &hooks,
        &skill_args,
        &steps,
        max_iterations,
        Some(table),
        body,
    )
}

fn append_unknown_tools_note(
    msg: &mut String,
    doc: &str,
    path: &Path,
    custom_groups: &std::collections::BTreeMap<String, Vec<String>>,
) {
    if let Ok((table, _)) = validate_and_parse_skill_doc(doc, path) {
        let mut all_tools = table_string_vec(&table, "tools").unwrap_or_default();
        if let Some(hooks) = table_hooks(&table) {
            all_tools.extend(hooks.into_iter().map(|h| h.tool));
        }
        if let Some(note) = check_unknown_tools(&all_tools, custom_groups) {
            let _ = write!(msg, "\n{note}");
        }
    }
}

fn preview_create(args: &SkillArgs, ctx: &ToolContext) -> Result<(PathBuf, String, String)> {
    let slug = validate_skill_slug(&args.name, "name")?;
    let root_dir = skills_root(ctx);
    let skill_dir = root_dir.join(&slug);

    let target_path = skill_dir.join("SKILL.md");
    let flat_path = root_dir.join(format!("{slug}.md"));
    if target_path.exists() || flat_path.exists() {
        let existing = if target_path.exists() {
            &target_path
        } else {
            &flat_path
        };
        bail!(
            "Skill '{slug}' already exists at {}. Use action: \"modify\" instead.",
            format_tilde_path(existing)
        );
    }

    let rendered = if let Some(raw_content) = args.content.as_deref().filter(|c| {
        c.trim_start_matches('\u{feff}')
            .trim_start()
            .starts_with("+++")
    }) {
        let (table, body) = validate_and_parse_skill_doc(raw_content, &skill_dir)?;
        if args.has_frontmatter_overrides() || args.prompt.is_some() {
            let prompt_body = args.prompt.as_deref().unwrap_or(&body);
            merge_and_format_skill_doc(
                args,
                &table,
                &slug,
                "",
                &slug,
                &[],
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                None,
                prompt_body,
                false,
            )?
        } else {
            normalize_doc_newlines(raw_content)
        }
    } else {
        let prompt_body = args
            .prompt
            .as_deref()
            .or(args.content.as_deref())
            .unwrap_or("")
            .trim();
        let has_extends = args.extends.as_ref().is_some_and(|e| !e.is_empty());
        let has_steps = args.steps.as_ref().is_some_and(|s| !s.is_empty());
        let is_abstract = args.is_abstract.unwrap_or(false);
        if prompt_body.is_empty() && !has_extends && !is_abstract && !has_steps {
            bail!(
                "Creating a skill requires 'prompt' (the markdown instructions), 'steps', 'extends', or full 'content'"
            );
        }
        let desc = args
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                prompt_body
                    .lines()
                    .map(|l| l.trim().trim_start_matches('#').trim())
                    .find(|l| !l.is_empty())
                    .unwrap_or(if has_steps {
                        "Multi-step skill"
                    } else {
                        "Custom skill"
                    })
            });
        let cmd = args
            .command
            .as_deref()
            .map(clean_skill_query)
            .filter(|s| !s.is_empty())
            .unwrap_or(if is_abstract { "" } else { &slug });
        if !cmd.is_empty() {
            validate_skill_slug(cmd, "command")?;
        }
        let extends = args.extends.as_deref().unwrap_or(&[]);
        let tools = args.tools.as_deref().unwrap_or(&[]);
        let auto_approve = args.auto_approve.as_deref().unwrap_or(&[]);
        let knowledge = args.knowledge.as_deref().unwrap_or(&[]);
        let hooks = args.hooks.as_deref().unwrap_or(&[]);
        let skill_args = args.args.as_deref().unwrap_or(&[]);
        let steps = args.steps.as_deref().unwrap_or(&[]);
        format_skill_document(
            &slug,
            desc,
            cmd,
            extends,
            is_abstract,
            tools,
            auto_approve,
            knowledge,
            hooks,
            skill_args,
            steps,
            args.max_iterations,
            None,
            prompt_body,
        )?
    };

    let display = format_tilde_path(&target_path);
    Ok((target_path, display, rendered))
}

fn preview_modify(
    args: &SkillArgs,
    ctx: &ToolContext,
) -> Result<(PathBuf, String, String, String, usize)> {
    let resolved = resolve_existing_skill(&args.name, ctx)?;

    let target_path = resolved.skill_md_path;
    let display = format_tilde_path(&target_path);
    let original = fs::read_to_string(&target_path).context("Error reading SKILL.md")?;

    let mut working = if !args.edits.is_empty() {
        apply_hunks_to_str(&original, &display, &args.edits)?
    } else {
        original.clone()
    };

    let has_field_updates =
        args.has_frontmatter_overrides() || args.prompt.is_some() || args.content.is_some();

    if args.edits.is_empty() && !has_field_updates {
        bail!(
            "Nothing to modify for skill '{}': provide 'edits' hunks or at least one of 'description', 'command', 'extends', 'abstract', 'tools', 'auto_approve', 'knowledge', 'hooks', 'args', 'steps', 'max_iterations', 'prompt', or 'content'",
            resolved.definition.name
        );
    }

    let mut body_override = args.prompt.as_deref();
    if let Some(raw_content) = args.content.as_deref() {
        if raw_content
            .trim_start_matches('\u{feff}')
            .trim_start()
            .starts_with("+++")
        {
            working = normalize_doc_newlines(raw_content);
        } else if body_override.is_none() {
            body_override = Some(raw_content);
        }
    }

    if args.has_frontmatter_overrides() || body_override.is_some() {
        let (table, current_body) = validate_and_parse_skill_doc(&working, &resolved.skill_dir)?;
        let def = &resolved.definition;
        let body = body_override.unwrap_or(&current_body);
        working = merge_and_format_skill_doc(
            args,
            &table,
            &def.name,
            &def.description,
            &def.command,
            &def.extends,
            def.is_abstract,
            &def.tools,
            &def.auto_approve,
            &def.knowledge,
            &def.hooks,
            &def.args,
            &def.steps,
            def.max_iterations,
            body,
            true,
        )?;
    } else {
        validate_and_parse_skill_doc(&working, &resolved.skill_dir)?;
    }

    Ok((target_path, display, original, working, args.edits.len()))
}

fn execute_list(args: &SkillArgs, ctx: &ToolContext) -> Result<String> {
    let root_dir = skills_root(ctx);
    let filter = clean_skill_query(&args.name);

    let raw_skills = scan_skills_dir(&root_dir);
    let mut skills = resolve_skills_with_groups(raw_skills, &ctx.config.tool_groups);

    if !filter.is_empty() {
        skills.retain(|s| {
            s.name.eq_ignore_ascii_case(filter)
                || (!s.command.is_empty() && s.command.eq_ignore_ascii_case(filter))
        });
    }

    let mut out = String::new();
    let _ = writeln!(out, "Skills directory: {}\n", format_tilde_path(&root_dir));

    if skills.is_empty() {
        if filter.is_empty() {
            let _ = writeln!(out, "No skills found.");
        } else {
            let _ = writeln!(out, "No skills matching '{filter}' found.");
        }
        return Ok(out.trim_end().to_string());
    }

    let _ = writeln!(out, "Declared skills ({}):", skills.len());
    for skill in &skills {
        let trigger = skill.trigger();
        let tools_str = if skill.tools.is_empty() {
            if skill.tools_restricted || skill.excluded_tools.is_empty() {
                "(none)".to_string()
            } else {
                let excl: Vec<String> = skill
                    .excluded_tools
                    .iter()
                    .map(|t| format!("!{t}"))
                    .collect();
                format!("*, {}", excl.join(", "))
            }
        } else if skill.excluded_tools.is_empty() {
            skill.tools.join(", ")
        } else {
            let mut parts = skill.tools.clone();
            parts.extend(skill.excluded_tools.iter().map(|t| format!("!{t}")));
            parts.join(", ")
        };
        let path_str = skill
            .dir_path
            .as_deref()
            .map(|d| {
                let md = d.join("SKILL.md");
                format_tilde_path(if md.is_file() { &md } else { d })
            })
            .unwrap_or_default();

        let trigger_label = if skill.is_abstract {
            "abstract base".to_string()
        } else {
            format!("@{trigger}")
        };
        let _ = writeln!(out, "\n- {} ({})", skill.name, trigger_label);
        let _ = writeln!(out, "  description: {}", skill.description);
        if !skill.extends.is_empty() {
            let _ = writeln!(out, "  extends:     {}", skill.extends.join(", "));
        }
        if skill.is_multi_step() {
            let steps_str: Vec<String> = skill
                .steps
                .iter()
                .map(|st| {
                    let mut details = vec![format!("@{}", st.skill)];
                    if st.gate != Gate::Always {
                        details.push(format!("gate={}", st.gate.as_str()));
                    }
                    if let Some(ref target) = st.loop_to {
                        details.push(format!("loop→{target}"));
                    }
                    format!("{} ({})", st.label, details.join(", "))
                })
                .collect();
            let _ = writeln!(out, "  steps:       {}", steps_str.join(" → "));
            if let Some(max_iter) = skill.max_iterations {
                let _ = writeln!(out, "  max_iter:    {max_iter}");
            }
        } else {
            let _ = writeln!(out, "  tools:       {tools_str}");
        }
        if !skill.auto_approve.is_empty() || !skill.excluded_auto_approve.is_empty() {
            let mut aa_parts = skill.auto_approve.clone();
            aa_parts.extend(skill.excluded_auto_approve.iter().map(|r| format!("!{r}")));
            let _ = writeln!(out, "  auto_approve: {}", aa_parts.join(", "));
        }
        if !skill.args.is_empty() {
            let _ = writeln!(out, "  args:        {}", skill.args_usage_hint());
        }
        if !skill.hooks.is_empty() {
            let hooks_str: Vec<String> = skill
                .hooks
                .iter()
                .map(|h| format!("{} [{}]", format_hook_summary(h), h.trigger.as_str()))
                .collect();
            let _ = writeln!(out, "  hooks:       {}", hooks_str.join(", "));
        }
        if !path_str.is_empty() {
            let _ = writeln!(out, "  path:        {path_str}");
        }
        if !skill.resolution_errors.is_empty() {
            let _ = writeln!(out, "  errors:      {}", skill.resolution_errors.join("; "));
        }
    }

    Ok(out.trim_end().to_string())
}

fn resolve_skill_for_read(raw_name: &str, ctx: &ToolContext) -> Result<ResolvedSkill> {
    let mut resolved = resolve_existing_skill(raw_name, ctx)?;
    if resolved.definition.extends.is_empty() {
        return Ok(resolved);
    }

    let root_dir = skills_root(ctx);
    let defs = scan_skills_dir(&root_dir);
    if let Some(effective) = resolve_skills_with_groups(defs, &ctx.config.tool_groups)
        .into_iter()
        .find(|s| {
            s.name.eq_ignore_ascii_case(&resolved.definition.name)
                && s.dir_path.as_deref() == Some(resolved.skill_dir.as_path())
        })
    {
        resolved.definition = effective;
    }
    Ok(resolved)
}

fn execute_read(args: &SkillArgs, ctx: &ToolContext) -> Result<String> {
    let resolved = resolve_skill_for_read(&args.name, ctx)?;

    let display = format_tilde_path(&resolved.skill_md_path);
    let content = read_file_contents(
        &resolved.skill_md_path,
        &display,
        args.start_line,
        args.end_line,
        ctx.max_output_size,
    )?;

    let trigger_label = if resolved.definition.is_abstract {
        "abstract base".to_string()
    } else {
        format!("@{}", resolved.definition.trigger())
    };
    let header = format!(
        "# Skill: {} ({})\n# Path: {}\n\n{}",
        resolved.definition.name, trigger_label, display, content
    );
    Ok(header)
}

fn execute_check(args: &SkillArgs, ctx: &ToolContext) -> Result<String> {
    let filter = clean_skill_query(&args.name);
    let filter_opt = (!filter.is_empty()).then_some(filter);
    let report = skill_check::check_configured_skills(&ctx.config, filter_opt, None);
    Ok(report.format_report(false))
}

impl ToolMeta for Tool {
    const NAME: &'static str = "skill";
    const DESCRIPTION: &'static str = "List, read, create, modify, and check/validate Archon skills (`SKILL.md` definitions) in the configured skills directory.";
    const SUBACTIONS: &'static [&'static str] = &["list", "read", "create", "modify", "check"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "<list|read|create|modify|check> [name]";
    const SHORT_SUMMARY: &'static str =
        "List, read, create, modify, and validate Archon SKILL.md definitions.";
    type Args = SkillArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "name"]
    }

    fn format_approval(
        out: &mut String,
        args: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        config: &Config,
        active_skill: Option<&str>,
    ) {
        approval::append_filtered_kvs(out, obj, &["edits", "content", "prompt"]);

        if let Ok(parsed) = parse_args::<SkillArgs>(args, Self::NAME)
            && let Ok(ctx) =
                ToolContext::new(config, active_skill, None, &SessionToolState::default(), 0)
        {
            match parsed.action {
                SkillAction::Modify => approval::append_diff_result(
                    out,
                    preview_modify(&parsed, &ctx).map(|(_, d, o, u, n)| (d, o, u, Some(n))),
                ),
                SkillAction::Create => approval::append_diff_result(
                    out,
                    preview_create(&parsed, &ctx).map(|(_, d, r)| (d, String::new(), r, None)),
                ),
                _ => {}
            }
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            SkillAction::List => execute_list(&args, ctx),
            SkillAction::Read => execute_read(&args, ctx),
            SkillAction::Check => execute_check(&args, ctx),
            SkillAction::Create => {
                let (target_path, display, rendered) = preview_create(&args, ctx)?;
                let root_dir = skills_root(ctx);
                fs::create_dir_all(&root_dir).with_context(|| {
                    format!("Failed to create skills root {}", root_dir.display())
                })?;
                let canon_root = dunce::canonicalize(&root_dir).with_context(|| {
                    format!("Failed to resolve skills root {}", root_dir.display())
                })?;
                ensure_parent_dir(&target_path, &canon_root, "created skill directory")?;
                atomic_write_file(&target_path, &rendered).context("Error writing skill file")?;

                let mut msg = format!("Successfully created {display}");
                append_unknown_tools_note(
                    &mut msg,
                    &rendered,
                    &target_path,
                    &ctx.config.tool_groups,
                );
                Ok(msg)
            }
            SkillAction::Modify => {
                let (target_path, display, _, updated, hunk_count) = preview_modify(&args, ctx)?;
                atomic_write_file(&target_path, &updated).context("Error writing skill file")?;

                let mut msg = if hunk_count > 1 {
                    format!("Successfully applied {hunk_count} edits to {display}")
                } else {
                    format!("Successfully modified {display}")
                };
                append_unknown_tools_note(
                    &mut msg,
                    &updated,
                    &target_path,
                    &ctx.config.tool_groups,
                );
                Ok(msg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::skills::{SkillArgType, parse_skill_markdown};

    fn test_ctx(skills_dir: &Path) -> ToolContext {
        let mut config = Config::default();
        config.app.skills_dir = skills_dir.to_string_lossy().into_owned();
        ToolContext {
            root: skills_dir.to_path_buf(),
            max_output_size: 8192,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config,
            attachments: None,
            bg_tasks: None,
        }
    }

    fn create_args(name: &str) -> SkillArgs {
        SkillArgs {
            action: SkillAction::Create,
            name: name.to_string(),
            description: Some("Craft music generation prompts".to_string()),
            command: Some("music".to_string()),
            extends: None,
            is_abstract: None,
            tools: Some(vec!["create_file".to_string()]),
            auto_approve: Some(vec!["create_file".to_string()]),
            knowledge: None,
            hooks: None,
            args: Some(vec![SkillArgDef {
                name: "mood".to_string(),
                arg_type: SkillArgType::String,
                required: false,
                default: None,
                choices: Vec::new(),
                description: "Target mood".to_string(),
            }]),
            steps: None,
            max_iterations: None,
            prompt: Some("# Music Prompting\n\nGenerate prompts.".to_string()),
            content: None,
            edits: Vec::new(),
            start_line: None,
            end_line: None,
        }
    }

    #[test]
    fn skill_create_creates_missing_skills_root_and_writes_skill_md() {
        let tmp = tempfile::tempdir().unwrap();
        let skills_dir = tmp.path().join("nested").join("skills");
        let ctx = test_ctx(&skills_dir);

        let out = Tool::execute(create_args("yue2-music"), &ctx).unwrap();
        assert!(out.contains("Successfully created"), "{out}");

        let created = skills_dir.join("yue2-music").join("SKILL.md");
        assert!(created.is_file());
        let raw = fs::read_to_string(&created).unwrap();
        let parsed = parse_skill_markdown(&raw, created.parent().unwrap()).unwrap();
        assert_eq!(parsed.name, "yue2-music");
        assert_eq!(parsed.command, "music");
        assert_eq!(parsed.tools, vec!["create_file"]);
        assert_eq!(parsed.auto_approve, vec!["create_file"]);
        assert_eq!(parsed.args.len(), 1);
        assert_eq!(parsed.args[0].name, "mood");
    }

    #[cfg(unix)]
    #[test]
    fn skill_create_works_when_skills_dir_is_a_symlink() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let real_skills = tmp.path().join("repo").join("skills");
        fs::create_dir_all(&real_skills).unwrap();

        let config_dir = tmp.path().join("config").join("archon");
        fs::create_dir_all(&config_dir).unwrap();
        let symlink_skills = config_dir.join("skills");
        symlink(&real_skills, &symlink_skills).unwrap();

        let ctx = test_ctx(&symlink_skills);
        let out = Tool::execute(create_args("yue2-music"), &ctx).unwrap();
        assert!(out.contains("Successfully created"), "{out}");

        let created_in_real = real_skills.join("yue2-music").join("SKILL.md");
        assert!(created_in_real.is_file());
        assert!(symlink_skills.join("yue2-music").join("SKILL.md").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn skill_create_works_when_skills_dir_has_symlink_ancestor() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let real_archon = tmp.path().join("dotfiles").join("archon");
        fs::create_dir_all(&real_archon).unwrap();

        let config_dir = tmp.path().join("config");
        fs::create_dir_all(&config_dir).unwrap();
        let symlink_archon = config_dir.join("archon");
        symlink(&real_archon, &symlink_archon).unwrap();

        let skills_dir = symlink_archon.join("skills");
        let ctx = test_ctx(&skills_dir);
        let out = Tool::execute(create_args("yue2-music"), &ctx).unwrap();
        assert!(out.contains("Successfully created"), "{out}");

        assert!(
            real_archon
                .join("skills")
                .join("yue2-music")
                .join("SKILL.md")
                .is_file()
        );
    }

    #[test]
    fn skill_create_and_list_support_multi_step_skills() {
        let tmp = tempfile::tempdir().unwrap();
        let skills_dir = tmp.path().join("skills");
        let ctx = test_ctx(&skills_dir);

        let args = SkillArgs {
            action: SkillAction::Create,
            name: "ship".to_string(),
            description: Some("Implement, review, commit.".to_string()),
            command: Some("ship".to_string()),
            extends: None,
            is_abstract: None,
            tools: None,
            auto_approve: None,
            knowledge: None,
            hooks: None,
            args: None,
            steps: Some(vec![
                SkillStep {
                    label: "implement".to_string(),
                    skill: "coder".to_string(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: "{{task}}".to_string(),
                    gate: Gate::Plan,
                    loop_to: None,
                },
                SkillStep {
                    label: "review".to_string(),
                    skill: "review".to_string(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: String::new(),
                    gate: Gate::Verdict,
                    loop_to: Some("implement".to_string()),
                },
            ]),
            max_iterations: Some(4),
            prompt: None,
            content: None,
            edits: Vec::new(),
            start_line: None,
            end_line: None,
        };

        let out = Tool::execute(args, &ctx).unwrap();
        assert!(out.contains("Successfully created"), "{out}");

        let created = skills_dir.join("ship").join("SKILL.md");
        let raw = fs::read_to_string(&created).unwrap();
        let parsed = parse_skill_markdown(&raw, created.parent().unwrap()).unwrap();
        assert!(parsed.is_multi_step());
        assert_eq!(parsed.steps.len(), 2);
        assert_eq!(parsed.steps[0].gate, Gate::Plan);
        assert_eq!(parsed.steps[1].gate, Gate::Verdict);
        assert_eq!(parsed.steps[1].loop_to.as_deref(), Some("implement"));
        assert_eq!(parsed.max_iterations, Some(4));

        let list_out = Tool::execute(
            SkillArgs {
                action: SkillAction::List,
                name: "ship".to_string(),
                description: None,
                command: None,
                extends: None,
                is_abstract: None,
                tools: None,
                auto_approve: None,
                knowledge: None,
                hooks: None,
                args: None,
                steps: None,
                max_iterations: None,
                prompt: None,
                content: None,
                edits: Vec::new(),
                start_line: None,
                end_line: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(list_out.contains("steps:"), "{list_out}");
        assert!(
            list_out.contains("implement (@coder, gate=plan)"),
            "{list_out}"
        );
        assert!(
            list_out.contains("review (@review, gate=verdict, loop→implement)"),
            "{list_out}"
        );
        assert!(list_out.contains("max_iter:    4"), "{list_out}");
    }

    #[test]
    fn skill_create_and_modify_preserve_single_string_knowledge_frontmatter() {
        let tmp = tempfile::tempdir().unwrap();
        let skills_dir = tmp.path().join("skills");
        let ctx = test_ctx(&skills_dir);

        // Create from full `content` with single-string `knowledge = "coder"` AND a frontmatter override.
        let mut create = create_args("rust-helper");
        create.description = Some("Updated description".into());
        create.command = None;
        create.tools = None;
        create.auto_approve = None;
        create.args = None;
        create.prompt = None;
        create.content = Some(
            "+++\nname = \"rust-helper\"\ntools = [\"read_file\", \"knowledge\"]\nknowledge = \"coder\"\n+++\nBody.\n"
                .into(),
        );
        Tool::execute(create, &ctx).unwrap();

        let md_path = skills_dir.join("rust-helper").join("SKILL.md");
        let parsed = parse_skill_markdown(
            &fs::read_to_string(&md_path).unwrap(),
            md_path.parent().unwrap(),
        )
        .unwrap();
        assert_eq!(parsed.description, "Updated description");
        assert_eq!(parsed.knowledge, vec!["coder"]);

        // Modify `description` only -> must still preserve `knowledge`.
        let mut modify = create_args("rust-helper");
        modify.action = SkillAction::Modify;
        modify.description = Some("Second description".into());
        modify.command = None;
        modify.tools = None;
        modify.auto_approve = None;
        modify.args = None;
        modify.prompt = None;
        Tool::execute(modify, &ctx).unwrap();

        let parsed2 = parse_skill_markdown(
            &fs::read_to_string(&md_path).unwrap(),
            md_path.parent().unwrap(),
        )
        .unwrap();
        assert_eq!(parsed2.description, "Second description");
        assert_eq!(parsed2.knowledge, vec!["coder"]);
    }
}
