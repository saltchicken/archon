//! Multi-step skill orchestration primitives: step definitions, gates, argument
//! templating, gate evaluators, and progress banner formatting.
//!
//! A skill in `skills/<name>/SKILL.md` becomes a *multi-step skill* when it
//! declares one or more `[[steps]]` in its TOML frontmatter. Each step activates
//! a leaf skill (e.g. `coder`, `review`, `git-commit`) as its own turn, and a
//! deterministic [`Gate`] decides whether to advance, hold for the plan
//! autoloop, loop back to an earlier step, or terminate.

use crate::config::Config;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Gate evaluated after a step completes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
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

fn is_default_gate(gate: &Gate) -> bool {
    *gate == Gate::Always
}

/// Context visibility mode for a workflow step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepContext {
    /// Step sees the full session conversation history (default).
    #[default]
    Shared,
    /// Step sees only messages produced during this step (view-sliced; full
    /// session history is preserved in the TUI and SQLite).
    Isolated,
}

impl StepContext {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Isolated => "isolated",
        }
    }
}

fn is_default_context(ctx: &StepContext) -> bool {
    *ctx == StepContext::Shared
}

/// A single step in a multi-step skill: run one leaf skill, then evaluate its gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SkillStep {
    /// Human-readable label (used for `loop_to` references and UI progress).
    /// Optional — defaults to the step's skill name when omitted.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// The leaf skill to activate for this step (e.g. `"coder"`, `"review"`).
    pub skill: String,
    /// Optional model override for this step (takes precedence over the leaf
    /// skill's `model` and the active session model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional model used to evaluate a `verdict` gate via an isolated
    /// one-shot call on the step's final response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_model: Option<String>,
    /// Context visibility for this step (`shared` or `isolated`; default: `shared`).
    #[serde(default, skip_serializing_if = "is_default_context")]
    pub context: StepContext,
    /// Optional args passed to the skill. Supports `{{task}}` (the invocation
    /// argument) and `{{last_response}}` (the previous step's reply).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub args: String,
    /// Gate evaluated after this step completes (default: `always`).
    #[serde(default, skip_serializing_if = "is_default_gate")]
    pub gate: Gate,
    /// Label of the step to loop back to when the gate fails. If absent and the
    /// gate fails, the run terminates with an escalation message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_to: Option<String>,
}

/// Normalizes parsed `[[steps]]` entries and validates labels and `loop_to`
/// targets, returning `(normalized_steps, resolution_errors)`.
pub fn normalize_steps(raw_steps: &[SkillStep], skill_name: &str) -> (Vec<SkillStep>, Vec<String>) {
    let mut steps = Vec::new();
    let mut seen_labels = HashSet::new();
    let mut errors = Vec::new();

    for (idx, raw_step) in raw_steps.iter().enumerate() {
        let skill = raw_step.skill.trim().trim_start_matches('@').to_string();
        if skill.is_empty() {
            tracing::warn!(
                "Multi-step skill '{}' step {} is missing a `skill`; skipping.",
                skill_name,
                idx + 1
            );
            errors.push(format!("step {} is missing a `skill`", idx + 1));
            continue;
        }
        let label = if raw_step.label.trim().is_empty() {
            skill.clone()
        } else {
            raw_step.label.trim().to_string()
        };
        if !seen_labels.insert(label.to_ascii_lowercase()) {
            tracing::warn!(
                "Multi-step skill '{}' has duplicate step label '{label}'.",
                skill_name
            );
            errors.push(format!("duplicate step label '{label}'"));
        }
        steps.push(SkillStep {
            label,
            skill,
            model: raw_step
                .model
                .clone()
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty()),
            gate_model: raw_step
                .gate_model
                .clone()
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty()),
            context: raw_step.context,
            args: raw_step.args.trim().to_string(),
            gate: raw_step.gate,
            loop_to: raw_step
                .loop_to
                .clone()
                .map(|s| s.trim().trim_start_matches('@').to_string())
                .filter(|s| !s.is_empty()),
        });
    }

    let labels: HashSet<String> = steps.iter().map(|s| s.label.to_ascii_lowercase()).collect();
    for step in &steps {
        if let Some(ref target) = step.loop_to
            && !labels.contains(&target.to_ascii_lowercase())
        {
            errors.push(format!(
                "step '{}' loops to unknown label '{target}'",
                step.label
            ));
        }
    }

    (steps, errors)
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

/// Formats the step-boundary directive appended to a `Gate::Always` step's user
/// message so the model knows it is inside a bounded workflow step and that
/// ending its turn with a brief text response (no further tool calls) advances
/// to the next step (which activates its own skill and tools).
pub fn format_always_step_directive(
    wf_name: &str,
    step: &SkillStep,
    index: usize,
    total: usize,
    next_step: Option<&SkillStep>,
) -> String {
    match next_step {
        Some(next) => format!(
            "\n\n[WORKFLOW STEP {index}/{total}: `{label}` in `{wf_name}`] Focus ONLY on this step (`@{skill}`). Do NOT start later steps — as soon as you finish this step and respond with a brief status summary (no further tool calls), the workflow will automatically advance to step {next_idx}/{total} (`{next_label}`, `@{next_skill}`) with its own skill and tools.",
            label = step.label,
            skill = step.skill,
            next_idx = index + 1,
            next_label = next.label,
            next_skill = next.skill,
        ),
        None => format!(
            "\n\n[WORKFLOW STEP {index}/{total}: `{label}` in `{wf_name}`] This is the final step (`@{skill}`). Complete this step and respond with a concise summary to finish the workflow.",
            label = step.label,
            skill = step.skill,
        ),
    }
}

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

/// Returns `true` when a `plan` gate is "not done yet": there are still active
/// plan tasks to work through. Unlike [`verdict_gate_failed`], a failing plan
/// gate means HOLD (let the plan autoloop re-prompt the same step), not
/// loop/terminate — see [`crate::engine::workflow`].
pub fn plan_gate_failed(config: &Config, session_id: &str) -> bool {
    crate::tools::plan::should_autoloop(config, session_id)
}

/// Formats the 1-based progress banner for a multi-step skill step.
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

/// Formats the completion banner for a finished multi-step skill run.
pub fn format_completed_banner(name: &str, iterations: usize) -> String {
    let iter = if iterations > 0 {
        format!(" after {iterations} iteration(s)")
    } else {
        String::new()
    };
    format!("✔ workflow `{name}` completed{iter}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::skills::{SkillDefinition, find_skill, parse_skill_markdown};
    use std::path::Path;

    fn parse(raw: &str) -> Option<SkillDefinition> {
        parse_skill_markdown(raw, Path::new("ship"))
    }

    #[test]
    fn parses_multi_step_skill_with_steps_and_gate() {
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
        let sk = parse(raw).expect("should parse");
        assert!(sk.is_multi_step());
        assert_eq!(sk.name, "ship");
        assert_eq!(sk.trigger(), "ship");
        assert_eq!(sk.steps.len(), 3);
        assert_eq!(sk.steps[0].skill, "coder");
        assert_eq!(sk.steps[0].args, "{{task}}");
        assert_eq!(sk.steps[1].gate, Gate::Verdict);
        assert_eq!(sk.steps[1].loop_to.as_deref(), Some("implement"));
        assert_eq!(sk.steps[2].gate, Gate::Always);
        assert_eq!(sk.effective_max_iterations(3), 5);
        assert!(sk.resolution_errors.is_empty());
    }

    #[test]
    fn defaults_gate_to_always_and_label_to_skill() {
        let raw = r#"+++
name = "quick"

[[steps]]
skill = "commit"
+++"#;
        let sk = parse(raw).expect("should parse");
        assert!(sk.is_multi_step());
        assert_eq!(sk.steps.len(), 1);
        assert_eq!(sk.steps[0].label, "commit");
        assert_eq!(sk.steps[0].gate, Gate::Always);
        assert!(sk.steps[0].loop_to.is_none());
        assert_eq!(sk.effective_max_iterations(7), 7);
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
        let sk = parse(raw).expect("should parse");
        assert!(
            sk.resolution_errors
                .iter()
                .any(|e| e.contains("does-not-exist")),
            "expected an error about the unknown loop target, got {:?}",
            sk.resolution_errors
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
        let sk = parse(raw).expect("should parse");
        assert_eq!(sk.steps[0].skill, "coder");
        assert_eq!(sk.steps[1].loop_to.as_deref(), Some("a"));
        assert!(sk.resolution_errors.is_empty());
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
        assert!(verdict_gate_failed(None));
        let clean = ReviewVerdict {
            critical: 0,
            high: 0,
            medium: 0,
            low: 2,
            nit: 3,
        };
        assert!(!verdict_gate_failed(Some(&clean)));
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
        let sk = parse(raw).expect("should parse");
        assert_eq!(sk.steps[0].gate, Gate::Plan);
        assert_eq!(Gate::Plan.as_str(), "plan");
    }

    #[test]
    fn plan_gate_failed_tracks_active_plan_tasks() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        assert!(!plan_gate_failed(&cfg, "sess-x"));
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
        let sk = parse(raw).expect("should parse");
        assert_eq!(sk.command, "ship");
        assert!(
            sk.resolution_errors
                .iter()
                .any(|e| e.contains("duplicate step label")),
            "expected duplicate label error, got {:?}",
            sk.resolution_errors
        );

        let mut cfg = Config::default();
        cfg.skills.push(sk);
        assert!(find_skill(&cfg, "@ship").is_some());
        assert!(find_skill(&cfg, "ship").is_some());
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

    #[test]
    fn parses_step_model_gate_model_and_isolated_context() {
        let raw = r#"+++
name = "feature"

[[steps]]
label = "branch"
skill = "git-branch"
model = "qwen3.8:27b"
context = "isolated"

[[steps]]
label = "review"
skill = "review"
model = "gemini-4-carbon"
gate = "verdict"
gate_model = "qwen3.8:27b"
+++"#;
        let sk = parse(raw).expect("should parse");
        assert_eq!(sk.steps[0].model.as_deref(), Some("qwen3.8:27b"));
        assert_eq!(sk.steps[0].context, StepContext::Isolated);
        assert_eq!(sk.steps[0].gate_model, None);
        assert_eq!(sk.steps[1].model.as_deref(), Some("gemini-4-carbon"));
        assert_eq!(sk.steps[1].gate_model.as_deref(), Some("qwen3.8:27b"));
        assert_eq!(sk.steps[1].context, StepContext::Shared);
    }

    #[test]
    fn always_step_directive_mentions_handoff_or_final_step() {
        let branch = SkillStep {
            label: "branch".into(),
            skill: "git-branch".into(),
            model: None,
            gate_model: None,
            context: StepContext::Shared,
            args: String::new(),
            gate: Gate::Always,
            loop_to: None,
        };
        let implement = SkillStep {
            label: "implement".into(),
            skill: "coder".into(),
            model: None,
            gate_model: None,
            context: StepContext::Shared,
            args: String::new(),
            gate: Gate::Plan,
            loop_to: None,
        };
        let commit = SkillStep {
            label: "commit".into(),
            skill: "git-commit".into(),
            model: None,
            gate_model: None,
            context: StepContext::Shared,
            args: String::new(),
            gate: Gate::Always,
            loop_to: None,
        };

        let mid = format_always_step_directive("ship", &branch, 1, 4, Some(&implement));
        assert!(
            mid.contains("WORKFLOW STEP 1/4: `branch` in `ship`"),
            "{mid}"
        );
        assert!(mid.contains("@git-branch"), "{mid}");
        assert!(mid.contains("Do NOT start later steps"), "{mid}");
        assert!(mid.contains("step 2/4 (`implement`, `@coder`)"), "{mid}");

        let fin = format_always_step_directive("ship", &commit, 4, 4, None);
        assert!(
            fin.contains("WORKFLOW STEP 4/4: `commit` in `ship`"),
            "{fin}"
        );
        assert!(fin.contains("final step (`@git-commit`)"), "{fin}");
    }
}
