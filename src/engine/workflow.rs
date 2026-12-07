//! Engine-side driver for declarative workflows.
//!
//! A workflow is a sequence of skill steps with gates. This module owns the
//! control flow: launching each step as its own skill turn, evaluating the gate
//! after a step completes, and deciding whether to advance, loop back, or
//! terminate. It reuses the same "auto-spawn the next model turn" pattern as the
//! plan autoloop (see [`super::turns`]), but generalized to switch the active
//! skill per step and to enforce a deterministic gate + iteration cap.

use super::{CoreEngine, EngineEvent};
use crate::session::ChatMessage;
use crate::workflows::{self, Gate, WorkflowDefinition};
use tracing::{info, warn};

impl CoreEngine {
    /// Re-discovers workflows from disk (mirrors [`Self::refresh_skills`]).
    fn refresh_workflows(&mut self) {
        self.config.workflows = workflows::discover_workflows(&self.config.app.workflows_dir);
    }

    /// Starts a workflow run: validates every step's skill up-front, initializes
    /// the session's workflow state, and launches step 0.
    pub(super) async fn handle_run_workflow(&mut self, name: String, args: String) {
        if self.is_turn_active() {
            self.emit_error(
                "A turn is already in progress; wait for it to finish before starting a workflow.",
            )
            .await;
            return;
        }
        if !self.turn.enable_tools {
            self.emit_error("Workflows require tools to be enabled (press ^T or drop --no-tools).")
                .await;
            return;
        }

        self.refresh_workflows();
        let Some(wf) = workflows::find_workflow(&self.config, &name).cloned() else {
            self.emit_error(format!("Workflow '@{name}' not found.")).await;
            return;
        };
        if wf.steps.is_empty() {
            self.emit_error(format!("Workflow '{}' has no steps.", wf.name)).await;
            return;
        }

        // Fail fast: every step's skill must be activatable before we commit to a run.
        for step in &wf.steps {
            if let Err(e) = crate::skills::check_skill_activation(&step.skill, true, &self.config) {
                self.emit_error(format!(
                    "Workflow '{}' step '{}' cannot activate skill '@{}': {e}",
                    wf.name, step.label, step.skill
                ))
                .await;
                return;
            }
        }

        self.session.workflow = super::WorkflowState {
            name: Some(wf.name.clone()),
            step_index: 0,
            iteration: 0,
            task: args.clone(),
        };

        info!(
            "Starting workflow '{}' ({} steps): {}",
            wf.name,
            wf.steps.len(),
            wf.steps
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>()
                .join(" → ")
        );
        self.start_workflow_step(&wf, 0).await;
    }

    /// Launches a single workflow step as a skill turn.
    pub(super) async fn start_workflow_step(&mut self, wf: &WorkflowDefinition, step_idx: usize) {
        let step = &wf.steps[step_idx];
        let total = wf.steps.len();
        let iteration = self.session.workflow.iteration;

        let _ = self.tx.send(EngineEvent::WorkflowStep {
            name: wf.name.clone(),
            label: step.label.clone(),
            index: step_idx + 1,
            total,
            iteration,
        });

        let mut turn = self.turn.clone();
        turn.enable_tools = true;

        // Render the step's args template and (for verdict gates) clear any stale
        // verdict from a previous cycle so the gate reflects *this* review.
        let last_response = self.last_assistant_text();
        let rendered = workflows::render_step_args(&step.args, &self.session.workflow.task, &last_response);
        let mut final_args = rendered;
        if step.gate == Gate::Verdict {
            let _ = crate::tools::review_verdict::clear_verdict(&self.config, &self.session.id);
            final_args.push_str(workflows::VERDICT_DIRECTIVE);
        }

        match crate::skills::activate_skill_for_turn(&step.skill, &final_args, &[], &mut turn, &self.config) {
            Ok(prompt) => {
                self.turn = turn.clone();
                let user_text = if prompt.trim().is_empty() {
                    format!(
                        "[workflow:{name}] Step '{label}' ({idx}/{total}): proceed.",
                        name = wf.name,
                        label = step.label,
                        idx = step_idx + 1,
                        total = total
                    )
                } else {
                    prompt
                };
                self.session.messages.push(ChatMessage::new("user", user_text));
                self.save_and_emit_chat(Vec::new()).await;
                self.emit_estimated_token_usage();
                self.start_user_turn(&turn).await;
            }
            Err(e) => {
                warn!("Workflow step '{}' failed to start: {e}", step.label);
                self.session.workflow.clear();
                let _ = self.tx.send(EngineEvent::WorkflowFailed {
                    name: wf.name.clone(),
                    reason: format!("step '{}' failed to start: {e}", step.label),
                });
            }
        }
    }

    /// After a step's turn completes with no pending tool calls, evaluate its gate
    /// and advance / loop back / terminate. Returns `true` when the workflow
    /// continued or terminated (so the caller skips normal end-of-turn handling).
    pub(super) async fn maybe_continue_workflow(&mut self, prompt_tokens: u64, eval_tokens: u64) -> bool {
        let Some(wf_name) = self.session.workflow.name.clone() else {
            return false;
        };
        // Never auto-continue over a queued user interjection.
        if !self.inflight.queued_interjections.is_empty() {
            return false;
        }
        let Some(wf) = workflows::find_workflow(&self.config, &wf_name).cloned() else {
            self.session.workflow.clear();
            return false;
        };

        let step_idx = self.session.workflow.step_index;
        if step_idx >= wf.steps.len() {
            self.session.workflow.clear();
            return false;
        }
        let step = &wf.steps[step_idx];

        // Evaluate the gate for the just-completed step.
        let gate_failed = match step.gate {
            Gate::Always => false,
            Gate::Verdict => {
                let verdict = crate::tools::review_verdict::load_verdict(&self.config, &self.session.id);
                workflows::verdict_gate_failed(verdict.as_ref())
            }
        };

        if gate_failed {
            let Some(loop_label) = step.loop_to.clone() else {
                self.terminate_workflow(&wf, "gate failed and the step has no `loop_to` target").await;
                return true;
            };
            let max_iter = wf.effective_max_iterations(self.config.app.workflow_max_iterations);
            if self.session.workflow.iteration >= max_iter {
                self.terminate_workflow(
                    &wf,
                    &format!("gate still failing after {max_iter} iteration(s)"),
                )
                .await;
                return true;
            }
            let Some(target_idx) = wf
                .steps
                .iter()
                .position(|s| s.label.eq_ignore_ascii_case(&loop_label))
            else {
                self.terminate_workflow(&wf, &format!("`loop_to` target '{loop_label}' not found"))
                    .await;
                return true;
            };

            self.session.workflow.iteration += 1;
            self.session.workflow.step_index = target_idx;
            info!(
                "Workflow '{}' gate failed at step '{}'; looping back to '{}' (iteration {}/{}).",
                wf.name,
                step.label,
                loop_label,
                self.session.workflow.iteration,
                max_iter
            );
            let reported = prompt_tokens.saturating_add(eval_tokens);
            if reported > 0 {
                self.emit_exact_token_usage(reported);
            }
            self.start_workflow_step(&wf, target_idx).await;
            return true;
        }

        // Gate passed (or no gate): advance to the next step.
        let next_idx = step_idx + 1;
        if next_idx >= wf.steps.len() {
            self.complete_workflow(&wf).await;
            return true;
        }
        self.session.workflow.step_index = next_idx;
        info!(
            "Workflow '{}' advancing from step '{}' to '{}'.",
            wf.name,
            step.label,
            wf.steps[next_idx].label
        );
        let reported = prompt_tokens.saturating_add(eval_tokens);
        if reported > 0 {
            self.emit_exact_token_usage(reported);
        }
        self.start_workflow_step(&wf, next_idx).await;
        true
    }

    /// Marks the workflow complete and clears its state.
    async fn complete_workflow(&mut self, wf: &WorkflowDefinition) {
        let iterations = self.session.workflow.iteration;
        self.session.workflow.clear();
        info!("Workflow '{}' completed ({} loop iteration(s)).", wf.name, iterations);
        let _ = self.tx.send(EngineEvent::WorkflowCompleted {
            name: wf.name.clone(),
            iterations,
        });
    }

    /// Terminates the workflow early, surfacing a reason to the user.
    async fn terminate_workflow(&mut self, wf: &WorkflowDefinition, reason: &str) {
        self.session.workflow.clear();
        warn!("Workflow '{}' terminated: {reason}", wf.name);
        let msg = format!(
            "Workflow '{}' stopped: {reason}. Review the conversation and continue manually if needed.",
            wf.name
        );
        self.session.messages.push(ChatMessage::new("error", msg.clone()));
        self.save_and_emit_chat(Vec::new()).await;
        let _ = self.tx.send(EngineEvent::WorkflowFailed {
            name: wf.name.clone(),
            reason: msg,
        });
    }

    /// Aborts an in-flight workflow (e.g. on a stream error) so it does not stall.
    pub(super) fn abort_workflow_if_active(&mut self, reason: &str) {
        if !self.session.workflow.is_active() {
            return;
        }
        let name = self.session.workflow.name.clone().unwrap_or_default();
        self.session.workflow.clear();
        warn!("Workflow '{name}' aborted: {reason}");
        let _ = self.tx.send(EngineEvent::WorkflowFailed {
            name,
            reason: format!("aborted: {reason}"),
        });
    }

    fn last_assistant_text(&self) -> String {
        self.session
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "assistant" && !m.content.trim().is_empty())
            .map(|m| m.content.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::io::Write as _;

    /// Builds a temp config whose `workflows_dir` holds one workflow defined by
    /// `workflow_md`, plus a ready engine and its event receiver.
    fn setup(
        workflow_md: &str,
    ) -> (
        tempfile::TempDir,
        Config,
        CoreEngine,
        tokio::sync::mpsc::UnboundedReceiver<EngineEvent>,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let wf_dir = tmp.path().join("workflows");
        let wf_file_dir = wf_dir.join("wf");
        std::fs::create_dir_all(&wf_file_dir).unwrap();
        let mut f = std::fs::File::create(wf_file_dir.join("WORKFLOW.md")).unwrap();
        f.write_all(workflow_md.as_bytes()).unwrap();

        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("history").to_string_lossy().into_owned();
        cfg.app.workflows_dir = wf_dir.to_string_lossy().into_owned();
        // Populate the discovered workflows (normally done in `Config::load`).
        cfg.workflows = crate::workflows::discover_workflows(&cfg.app.workflows_dir);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let engine = CoreEngine::new("qwen3.8:27b".into(), cfg.clone(), tx).unwrap();
        (tmp, cfg, engine, rx)
    }

    fn drain(rx: &mut tokio::sync::mpsc::UnboundedReceiver<EngineEvent>) -> Vec<EngineEvent> {
        let mut evs = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            evs.push(ev);
        }
        evs
    }

    fn activate(engine: &mut CoreEngine, step_index: usize, iteration: usize) {
        engine.session.workflow.name = Some("wf".into());
        engine.session.workflow.step_index = step_index;
        engine.session.workflow.iteration = iteration;
        engine.session.workflow.task = "add a feature".into();
    }

    #[tokio::test]
    async fn gate_failed_without_loop_to_terminates() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 0);
        // No verdict recorded → the gate must fail and terminate (no `loop_to`).
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(continued, "workflow should report it handled the turn");
        assert!(!engine.session.workflow.is_active(), "state must be cleared");
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(e, EngineEvent::WorkflowFailed { name, .. } if name == "wf")),
            "expected a WorkflowFailed event, got {evs:?}"
        );
    }

    #[tokio::test]
    async fn gate_failed_at_max_iterations_terminates() {
        let md = r#"+++
name = "wf"
command = "wf"
max_iterations = 2

[[steps]]
label = "implement"
skill = "coder"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "implement"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        // Already at the cap (2 iterations used) → must terminate, not loop again.
        activate(&mut engine, 1, 2);
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(continued);
        assert!(!engine.session.workflow.is_active());
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(e, EngineEvent::WorkflowFailed { name, reason, .. } if name == "wf" && reason.contains("iteration"))),
            "expected a max-iterations WorkflowFailed event, got {evs:?}"
        );
    }

    #[tokio::test]
    async fn last_step_passing_gate_completes() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"

[[steps]]
label = "commit"
skill = "git-commit"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        // On the final (Always-gated) step → completing the workflow.
        activate(&mut engine, 1, 0);
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(continued);
        assert!(!engine.session.workflow.is_active());
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(e, EngineEvent::WorkflowCompleted { name, .. } if name == "wf")),
            "expected a WorkflowCompleted event, got {evs:?}"
        );
    }

    #[tokio::test]
    async fn inactive_workflow_is_a_noop() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "commit"
skill = "git-commit"
+++"#;
        let (_tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);
        // No workflow active → must not touch state or emit anything.
        assert!(!engine.session.workflow.is_active());
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(
            !continued,
            "no active workflow → should report it did not handle the turn"
        );
    }

    #[tokio::test]
    async fn cancel_clears_active_workflow_state() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "implement"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 0);
        assert!(engine.session.workflow.is_active(), "precondition: workflow active");

        // Cancelling the in-flight step must abort the workflow so its state
        // doesn't dangle and "resume" (advance/loop) on the next turn.
        engine.handle_cancel_stream().await;

        assert!(!engine.session.workflow.is_active(), "cancel must clear workflow state");
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(e, EngineEvent::WorkflowFailed { name, .. } if name == "wf")),
            "expected a WorkflowFailed event on cancel, got {evs:?}"
        );

        // A subsequent turn-end must be a no-op (no spurious advancement).
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(!continued, "no active workflow → should not handle the turn");
    }
}
