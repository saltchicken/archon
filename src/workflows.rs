//! Workflow system: declarative, multi-step automation pipelines.
//!
//! A *workflow* is an ordered list of **steps**, each of which runs a single
//! skill (e.g. `coder`, `review`, `commit`) as its own turn. After a step
//! completes, a **gate** decides whether to advance to the next step, loop back
//! to an earlier step, or terminate. This is what lets a workflow express things
//! like "implement → review until there are no medium+ findings → commit" with
//! deterministic, engine-driven control flow (rather than relying on the model
//! to self-orchestrate).
//!
//! Workflows live in `workflows/<name>/WORKFLOW.md` (or `workflows/<name>.md`)
//! and use TOML frontmatter, mirroring the skill system:
//!
//! ```toml
//! +++
//! name = "ship"
//! command = "ship"
//! description = "Implement, review until clean, then commit."
//! max_iterations = 5
//!
//! [[steps]]
//! label = "implement"
//! skill = "coder"
//! args = "{{task}}"
//!
//! [[steps]]
//! label = "review"
//! skill = "review"
//! gate = "verdict"
//! loop_to = "implement"
//!
//! [[steps]]
//! label = "commit"
//! skill = "commit"
//! +++
//! ```

use crate::config::{Config, expand_tilde};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

/// Gate evaluated after a step completes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    /// Always advance to the next step (default).
    #[default]
    Always,
    /// Advance only if the structured [`crate::tools::review_verdict`] recorded
    /// for this session is clean (no critical/high/medium findings); otherwise
    /// loop back (if `loop_to` is set) or terminate.
    Verdict,
    /// Advance only once the session plan is empty (all tasks removed). While
    /// tasks remain the step HOLDS and the plan autoloop re-prompts the same
    /// step to keep working — turning a single "do it all in one turn"
    /// expectation into a deterministic multi-turn loop. Requires
    /// `app.plan_autoloop` to be enabled and the step's skill to allow the
    /// `plan` tool (both validated up-front before a run starts).
    Plan,
}

impl Gate {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::Verdict => "verdict",
            Self::Plan => "plan",
        }
    }
}

/// A single step in a workflow: run one skill, then evaluate its gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowStep {
    /// Human-readable label (used for `loop_to` references and UI progress).
    /// Optional — defaults to the step's skill name when omitted.
    #[serde(default)]
    pub label: String,
    /// The skill to activate for this step (e.g. `"coder"`, `"review"`).
    pub skill: String,
    /// Optional args passed to the skill. Supports `{{task}}` (the workflow's
    /// invocation argument) and `{{last_response}}` (the previous step's reply).
    #[serde(default)]
    pub args: String,
    /// Gate evaluated after this step completes (default: `always`).
    #[serde(default)]
    pub gate: Gate,
    /// Label of the step to loop back to when the gate fails. If absent and the
    /// gate fails, the workflow terminates with an escalation message.
    #[serde(default)]
    pub loop_to: Option<String>,
}

/// A fully-parsed workflow definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowDefinition {
    pub name: String,
    pub command: String,
    pub description: String,
    pub steps: Vec<WorkflowStep>,
    /// Per-workflow cap on loop cycles (overrides the config default when set).
    #[serde(default)]
    pub max_iterations: Option<usize>,
    pub dir_path: Option<PathBuf>,
    /// Non-fatal problems found during parsing (e.g. a `loop_to` that names an
    /// unknown label). Surfaced to the user but does not block discovery.
    pub resolution_errors: Vec<String>,
}

impl WorkflowDefinition {
    /// The `@`-trigger used to invoke this workflow (command, falling back to name).
    pub fn trigger(&self) -> &str {
        if self.command.is_empty() {
            &self.name
        } else {
            &self.command
        }
    }

    /// Effective loop cap: the per-workflow override, else `default`, minimum 1.
    pub fn effective_max_iterations(&self, default: usize) -> usize {
        self.max_iterations.unwrap_or(default).max(1)
    }

    pub fn step_by_label(&self, label: &str) -> Option<&WorkflowStep> {
        self.steps
            .iter()
            .find(|s| s.label.eq_ignore_ascii_case(label))
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct WorkflowFrontmatter {
    name: String,
    command: String,
    description: String,
    steps: Vec<WorkflowStep>,
    max_iterations: Option<usize>,
}

/// Parses a `WORKFLOW.md` file into a [`WorkflowDefinition`], or `None` when the
/// file has no usable frontmatter / name.
pub fn parse_workflow_markdown(raw: &str, dir_path: &Path) -> Option<WorkflowDefinition> {
    let (fm_str, _body) = crate::skills::split_toml_frontmatter(raw);
    let fm_str = fm_str?;

    let fm: WorkflowFrontmatter = match toml::from_str(fm_str) {
        Ok(parsed) => parsed,
        Err(e) => {
            tracing::warn!(
                "Failed to parse workflow frontmatter in '{}': {e}",
                dir_path.display()
            );
            return None;
        }
    };

    let fallback_name = dir_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let name = if fm.name.trim().is_empty() {
        fallback_name
    } else {
        fm.name.trim().to_string()
    };
    if name.is_empty() {
        return None;
    }

    // Normalize steps and collect labels for cross-referencing `loop_to`.
    let mut steps: Vec<WorkflowStep> = Vec::new();
    let mut seen_labels: HashSet<String> = HashSet::new();
    let mut resolution_errors = Vec::new();
    for (idx, raw_step) in fm.steps.iter().enumerate() {
        let skill = raw_step.skill.trim().trim_start_matches('@').to_string();
        if skill.is_empty() {
            tracing::warn!(
                "Workflow '{}' step {} is missing a `skill`; skipping.",
                name,
                idx + 1
            );
            continue;
        }
        let label = if raw_step.label.trim().is_empty() {
            skill.clone()
        } else {
            raw_step.label.trim().to_string()
        };
        if !seen_labels.insert(label.to_ascii_lowercase()) {
            tracing::warn!("Workflow '{}' has duplicate step label '{label}'.", name);
            resolution_errors.push(format!("duplicate step label '{label}'"));
        }
        steps.push(WorkflowStep {
            label,
            skill,
            args: raw_step.args.trim().to_string(),
            gate: raw_step.gate,
            loop_to: raw_step
                .loop_to
                .clone()
                .map(|s| s.trim().trim_start_matches('@').to_string())
                .filter(|s| !s.is_empty()),
        });
    }

    // Validate `loop_to` targets resolve to a known step label.
    let labels: HashSet<String> = steps.iter().map(|s| s.label.to_ascii_lowercase()).collect();
    for step in &steps {
        if let Some(ref target) = step.loop_to
            && !labels.contains(&target.to_ascii_lowercase())
        {
            resolution_errors.push(format!(
                "step '{}' loops to unknown label '{target}'",
                step.label
            ));
        }
    }

    let description = if fm.description.trim().is_empty() {
        format!(
            "Workflow: {}",
            steps
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>()
                .join(" → ")
        )
    } else {
        fm.description.trim().to_string()
    };

    Some(WorkflowDefinition {
        name,
        command: fm.command.trim().trim_start_matches(['@', '/']).to_string(),
        description,
        steps,
        max_iterations: fm.max_iterations,
        dir_path: Some(dir_path.to_path_buf()),
        resolution_errors,
    })
}

/// Scans a directory for workflow definitions (subdir `WORKFLOW.md` or `*.md`).
pub fn scan_workflows_dir(dir: &Path) -> Vec<WorkflowDefinition> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();

    let mut out = Vec::new();
    for path in entries {
        let (md_path, wf_dir) = if path.is_dir() {
            let md = path.join("WORKFLOW.md");
            if !md.exists() {
                continue;
            }
            (md, path)
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            let stem = path.with_extension("");
            (path, stem)
        } else {
            continue;
        };

        match fs::read_to_string(&md_path) {
            Ok(raw) => {
                if let Some(def) = parse_workflow_markdown(&raw, &wf_dir) {
                    out.push(def);
                }
            }
            Err(e) => {
                tracing::warn!("Failed to read workflow file '{}': {e}", md_path.display());
            }
        }
    }
    out
}

/// Discovers and resolves all workflows under the configured directory.
pub fn discover_workflows(workflows_dir: &str) -> Vec<WorkflowDefinition> {
    let dir = expand_tilde(workflows_dir);
    scan_workflows_dir(&dir)
}

/// Finds a workflow by name or `@command` trigger (case-insensitive).
pub fn find_workflow<'a>(config: &'a Config, name_or_cmd: &str) -> Option<&'a WorkflowDefinition> {
    let q = name_or_cmd.trim().trim_start_matches('@');
    if q.is_empty() {
        return None;
    }
    config.workflows.iter().find(|w| {
        w.name.eq_ignore_ascii_case(q)
            || (!w.command.is_empty() && w.command.eq_ignore_ascii_case(q))
    })
}

/// Renders a step's `args` template in a single pass, substituting `{{task}}`
/// and `{{last_response}}` without double-expanding placeholders contained in
/// the substituted values.
pub fn render_step_args(template: &str, task: &str, last_response: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open..];
        if let Some(after_task) = after_open.strip_prefix("{{task}}") {
            out.push_str(task);
            rest = after_task;
        } else if let Some(after_last) = after_open.strip_prefix("{{last_response}}") {
            out.push_str(last_response);
            rest = after_last;
        } else {
            out.push_str("{{");
            rest = &rest[open + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// The directive appended to a `verdict`-gated step's args so the reviewing
/// model is instructed to emit the structured verdict the gate relies on.
pub const VERDICT_DIRECTIVE: &str = "\n\n[WORKFLOW GATE] When you finish your review, you MUST call the `review_verdict` tool exactly once with integer counts of your findings by severity (critical, high, medium, low, nit). The workflow uses this to decide whether to loop back for fixes.";

/// The directive appended to a `plan`-gated step's user message so the model
/// drives the step through the session plan — which the workflow treats as its
/// "done" signal (advance only once the plan is empty, via the plan autoloop).
pub const PLAN_GATE_DIRECTIVE: &str = "\n\n[WORKFLOW GATE] This step is plan-gated: it is only complete once `<plan>` is empty. A task is queued in `<plan>` — if the work has multiple parts and `<plan>` only has a single baseline item, break it down into concrete ordered tasks with `plan` (`action: \"add\"` / `remove`), otherwise work through `<plan>` top-to-bottom, removing each task with `plan` (`action: \"remove\"`) as soon as it is done. Keep going until `<plan>` is empty — do not stop early.";

/// Returns `true` when a `verdict` gate should be treated as failed.
///
/// A missing verdict is treated as a failure: we never advance past a review
/// gate (e.g. to commit) unless the reviewer explicitly recorded a clean result.
pub fn verdict_gate_failed(verdict: Option<&crate::tools::review_verdict::ReviewVerdict>) -> bool {
    match verdict {
        Some(v) => !v.is_clean(),
        None => true,
    }
}

/// Formats the 1-based progress banner for a workflow step.
pub fn format_step_banner(
    name: &str,
    label: &str,
    index: usize,
    total: usize,
    iteration: usize,
) -> String {
    let iter = if iteration > 0 {
        format!(" (iteration {iteration})")
    } else {
        String::new()
    };
    format!("▶ workflow `{name}`: step {index}/{total} — {label}{iter}")
}

/// Formats the completion banner for a finished workflow.
pub fn format_completed_banner(name: &str, iterations: usize) -> String {
    let iter = if iterations > 0 {
        format!(" after {iterations} iteration(s)")
    } else {
        String::new()
    };
    format!("✔ workflow `{name}` completed{iter}")
}

/// Returns `true` when a `plan` gate is "not done yet": there are still active
/// plan tasks to work through. Unlike [`verdict_gate_failed`], a failing plan
/// gate means HOLD (let the plan autoloop re-prompt the same step), not
/// loop/terminate — see [`crate::engine::workflow`].
pub fn plan_gate_failed(config: &Config, session_id: &str) -> bool {
    crate::tools::plan::should_autoloop(config, session_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &str) -> Option<WorkflowDefinition> {
        parse_workflow_markdown(raw, Path::new("ship"))
    }

    #[test]
    fn parses_full_workflow_with_steps_and_gate() {
        let raw = r#"+++
name = "ship"
command = "ship"
description = "Implement, review until clean, then commit."
max_iterations = 5

[[steps]]
label = "implement"
skill = "coder"
args = "{{task}}"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "implement"

[[steps]]
label = "commit"
skill = "commit"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert_eq!(wf.name, "ship");
        assert_eq!(wf.trigger(), "ship");
        assert_eq!(wf.steps.len(), 3);
        assert_eq!(wf.steps[0].skill, "coder");
        assert_eq!(wf.steps[0].args, "{{task}}");
        assert_eq!(wf.steps[1].gate, Gate::Verdict);
        assert_eq!(wf.steps[1].loop_to.as_deref(), Some("implement"));
        assert_eq!(wf.steps[2].gate, Gate::Always);
        assert_eq!(wf.effective_max_iterations(3), 5);
        assert!(wf.resolution_errors.is_empty());
    }

    #[test]
    fn defaults_gate_to_always_and_label_to_skill() {
        let raw = r#"+++
name = "quick"

[[steps]]
skill = "commit"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert_eq!(wf.steps.len(), 1);
        assert_eq!(wf.steps[0].label, "commit");
        assert_eq!(wf.steps[0].gate, Gate::Always);
        assert!(wf.steps[0].loop_to.is_none());
        // No max_iterations override → falls back to the provided default.
        assert_eq!(wf.effective_max_iterations(7), 7);
    }

    #[test]
    fn flags_unknown_loop_target() {
        let raw = r#"+++
name = "bad"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "does-not-exist"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert!(
            wf.resolution_errors
                .iter()
                .any(|e| e.contains("does-not-exist")),
            "expected an error about the unknown loop target, got {:?}",
            wf.resolution_errors
        );
    }

    #[test]
    fn strips_at_prefix_from_skill_and_loop_target() {
        let raw = r#"+++
name = "at"

[[steps]]
label = "a"
skill = "@coder"

[[steps]]
label = "b"
skill = "review"
gate = "verdict"
loop_to = "@a"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert_eq!(wf.steps[0].skill, "coder");
        assert_eq!(wf.steps[1].loop_to.as_deref(), Some("a"));
        assert!(wf.resolution_errors.is_empty());
    }

    #[test]
    fn render_step_args_substitutes_placeholders() {
        let out = render_step_args("Do {{task}} now", "add a feature", "prev reply");
        assert_eq!(out, "Do add a feature now");
        let out2 = render_step_args("Fix: {{last_response}}", "task", "a bug in foo.rs");
        assert_eq!(out2, "Fix: a bug in foo.rs");
        // Single-pass: `{{last_response}}` inside `task` must not be expanded.
        let out3 = render_step_args(
            "{{task}} | {{last_response}}",
            "fix {{last_response}}",
            "SECRET",
        );
        assert_eq!(out3, "fix {{last_response}} | SECRET");
    }

    #[test]
    fn verdict_gate_failed_semantics() {
        use crate::tools::review_verdict::ReviewVerdict;
        // Missing verdict → fail (never advance past review without confirmation).
        assert!(verdict_gate_failed(None));
        // Clean verdict → pass.
        let clean = ReviewVerdict {
            critical: 0,
            high: 0,
            medium: 0,
            low: 2,
            nit: 3,
        };
        assert!(!verdict_gate_failed(Some(&clean)));
        // Any medium+ finding → fail.
        let dirty = ReviewVerdict {
            critical: 0,
            high: 0,
            medium: 1,
            low: 0,
            nit: 0,
        };
        assert!(verdict_gate_failed(Some(&dirty)));
    }

    #[test]
    fn parses_plan_gate() {
        let raw = r#"+++
name = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert_eq!(wf.steps[0].gate, Gate::Plan);
        assert_eq!(Gate::Plan.as_str(), "plan");
    }

    #[test]
    fn plan_gate_failed_tracks_active_plan_tasks() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = crate::config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        // No tasks → gate passes (not failed).
        assert!(!plan_gate_failed(&cfg, "sess-x"));
        // Add a task → gate fails (tasks remain).
        crate::tools::tasks::execute(
            &cfg,
            crate::tools::tasks::ExecParams {
                kind: crate::tools::tasks::TaskKind::Plan,
                scope_key: "sess-x".into(),
                action: crate::tools::tasks::Action::Add,
                id: None,
                title: Some("do the thing".into()),
                tasks: Vec::new(),
                status: None,
                priority: None,
                notes: None,
                show_priority: false,
                show_status: false,
                header_label: "Session plan",
                empty_message: "none",
                noun: "task",
            },
        )
        .unwrap();
        assert!(plan_gate_failed(&cfg, "sess-x"));
    }

    #[test]
    fn no_frontmatter_yields_none() {
        assert!(parse("Just some prose.\nNo frontmatter here.").is_none());
    }

    #[test]
    fn strips_at_prefix_from_command_and_flags_duplicate_step_labels() {
        let raw = r#"+++
name = "ship"
command = "@ship"

[[steps]]
label = "work"
skill = "coder"

[[steps]]
label = "work"
skill = "review"
+++"#;
        let wf = parse(raw).expect("should parse");
        assert_eq!(wf.command, "ship");
        assert!(
            wf.resolution_errors
                .iter()
                .any(|e| e.contains("duplicate step label")),
            "expected duplicate label error, got {:?}",
            wf.resolution_errors
        );

        let mut cfg = Config::default();
        cfg.workflows.push(wf);
        assert!(find_workflow(&cfg, "@ship").is_some());
        assert!(find_workflow(&cfg, "ship").is_some());
    }

    #[test]
    fn banner_formatters_handle_zero_and_positive_iterations() {
        assert_eq!(
            format_step_banner("ship", "implement", 1, 3, 0),
            "▶ workflow `ship`: step 1/3 — implement"
        );
        assert_eq!(
            format_step_banner("ship", "implement", 1, 3, 1),
            "▶ workflow `ship`: step 1/3 — implement (iteration 1)"
        );
        assert_eq!(
            format_completed_banner("ship", 0),
            "✔ workflow `ship` completed"
        );
        assert_eq!(
            format_completed_banner("ship", 2),
            "✔ workflow `ship` completed after 2 iteration(s)"
        );
    }
}
