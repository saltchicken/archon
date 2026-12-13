//! Engine-side driver for multi-step skills (skills declaring `[[steps]]`).
//!
//! A multi-step skill is an ordered list of leaf-skill steps with gates. This
//! module owns the control flow: launching each step as its own skill turn,
//! evaluating the gate after a step completes, and deciding whether to advance,
//! hold for the plan autoloop, loop back, or terminate. It reuses the same
//! "auto-spawn the next model turn" pattern as the plan autoloop (see
//! [`super::turns`]), generalized to switch the active skill per step and to
//! enforce a deterministic gate + iteration cap.

use super::{CoreEngine, EngineEvent, PlanTaskItem, PlanUpdateKind, TurnConfig};
use crate::config::Config;
use crate::provider::Provider;
use crate::session::ChatMessage;
use crate::skills::{self, Gate, SkillDefinition, StepContext};
use crate::tools::review_verdict::ReviewVerdict;
use std::collections::HashSet;
use tracing::{info, warn};

const VERDICT_EXTRACTION_SYSTEM_PROMPT: &str = "You extract structured severity counts from a code review report. \
Respond with ONLY a single JSON object containing integer counts for: \
{\"critical\":0,\"high\":0,\"medium\":0,\"low\":0,\"nit\":0}. \
Do not include markdown, prose, or extra keys. Count only findings reported in the review text.";

/// Parses a `ReviewVerdict` from a `gate_model` response, tolerating optional
/// markdown code fences or surrounding prose around the JSON object.
///
/// Requires at least one of the five known severity keys (`critical`, `high`,
/// `medium`, `low`, `nit`) with an integer value so empty `{}` or unrelated
/// error JSON objects are never misclassified as a clean 0-finding pass.
fn parse_verdict_json(raw: &str) -> Option<ReviewVerdict> {
    let trimmed = raw.trim();
    let candidate = if let Some(start) = trimmed.find('{')
        && let Some(end) = trimmed.rfind('}')
        && start <= end
    {
        &trimmed[start..=end]
    } else {
        trimmed
    };
    let obj: serde_json::Map<String, serde_json::Value> = serde_json::from_str(candidate).ok()?;
    let has_known_key = ["critical", "high", "medium", "low", "nit"]
        .iter()
        .any(|k| obj.get(*k).and_then(serde_json::Value::as_i64).is_some());
    if !has_known_key {
        return None;
    }
    let count = |key: &str| -> Option<i64> {
        match obj.get(key) {
            None => Some(0),
            Some(v) => v.as_i64().map(|n| n.max(0)),
        }
    };
    Some(ReviewVerdict {
        critical: count("critical")?,
        high: count("high")?,
        medium: count("medium")?,
        low: count("low")?,
        nit: count("nit")?,
    })
}

async fn evaluate_verdict_with_model(
    config: &Config,
    session_id: &str,
    gate_model: &str,
    review_text: &str,
) -> Result<ReviewVerdict, String> {
    if review_text.trim().is_empty() {
        return Err("review step produced no text for gate_model evaluation".into());
    }
    let provider = Provider::from_model(gate_model);
    let client = provider
        .build_client(config)
        .map_err(|e| format!("failed to build client for gate_model '{gate_model}': {e}"))?;
    let num_ctx = config.context_for_model(gate_model);
    let prompt = format!(
        "Extract the finding counts by severity from this code review report:\n\n{review_text}"
    );
    let (raw, _, _) = provider
        .complete_oneshot(
            client,
            gate_model.to_string(),
            config.clone(),
            num_ctx,
            VERDICT_EXTRACTION_SYSTEM_PROMPT,
            prompt,
        )
        .await
        .map_err(|e| format!("gate_model '{gate_model}' verdict evaluation failed: {e}"))?;
    let Some(verdict) = parse_verdict_json(&raw) else {
        warn!("gate_model '{gate_model}' returned unparseable verdict JSON: {raw}");
        return Err(format!(
            "gate_model '{gate_model}' returned unparseable verdict JSON"
        ));
    };
    let cfg_clone = config.clone();
    let sid = session_id.to_string();
    let _ = tokio::task::spawn_blocking(move || {
        crate::tools::review_verdict::store_verdict(&cfg_clone, &sid, &verdict)
    })
    .await;
    Ok(verdict)
}

/// Handoff metadata when the active workflow is currently on a `Gate::Always`
/// step that has a subsequent step waiting to run.
pub(super) struct WorkflowAlwaysHandoff {
    pub wf_name: String,
    pub step_label: String,
    pub step_index: usize,
    pub total_steps: usize,
    pub next_label: String,
    pub next_skill: String,
}

impl CoreEngine {
    /// Starts a multi-step skill run: validates every step's skill up-front,
    /// initializes the session's workflow state, and launches step 0.
    pub(super) async fn handle_run_workflow(
        &mut self,
        name: String,
        args: String,
        turn: TurnConfig,
    ) {
        if self.is_busy() {
            self.emit_error(
                "A turn or tool approval is already in progress; wait for it to finish before starting a multi-step skill.",
            )
            .await;
            return;
        }
        if !turn.enable_tools {
            self.emit_error(
                "Multi-step skills require tools to be enabled (press ^T or drop --no-tools).",
            )
            .await;
            return;
        }

        self.refresh_skills();
        let Some(wf) = skills::find_skill(&self.config, &name).cloned() else {
            self.emit_error(format!("Skill '@{name}' not found.")).await;
            return;
        };
        if !wf.is_multi_step() {
            self.emit_error(format!("Skill '{}' has no steps.", wf.name))
                .await;
            return;
        }
        if !wf.resolution_errors.is_empty() {
            self.emit_error(format!(
                "Multi-step skill '{}' has invalid configuration: {}",
                wf.name,
                wf.resolution_errors.join("; ")
            ))
            .await;
            return;
        }

        // Fail fast: every step's skill must be a valid, non-nested leaf skill
        // before we commit to a run.
        for step in &wf.steps {
            if let Err(e) = skills::check_skill_activation(&step.skill, true, &self.config) {
                self.emit_error(format!(
                    "Multi-step skill '{}' step '{}' cannot activate skill '@{}': {e}",
                    wf.name, step.label, step.skill
                ))
                .await;
                return;
            }
            if let Some(target) = skills::find_skill(&self.config, &step.skill)
                && target.is_multi_step()
            {
                self.emit_error(format!(
                    "Multi-step skill '{}' step '{}' cannot invoke another multi-step skill '@{}'.",
                    wf.name, step.label, target.name
                ))
                .await;
                return;
            }
        }

        // Fail fast: validate gate prerequisites up-front so a run cannot
        // proceed for many turns only to stall or loop endlessly on a disabled
        // gate tool (`plan` for `plan` gates, `review_verdict` for `verdict` gates).
        for step in &wf.steps {
            match step.gate {
                Gate::Always => {}
                Gate::Plan => {
                    if !self.config.app.plan_autoloop {
                        self.emit_error(format!(
                            "Multi-step skill '{}' step '{}' uses gate = \"plan\", which requires `app.plan_autoloop = true` in config.toml (otherwise the step would hold forever). Enable it and retry.",
                            wf.name, step.label
                        ))
                        .await;
                        return;
                    }
                    if let Some(skill) = skills::find_skill(&self.config, &step.skill)
                        && !skill.allows_tool("plan")
                    {
                        self.emit_error(format!(
                            "Multi-step skill '{}' step '{}' uses gate = \"plan\", but skill '@{}' does not allow the `plan` tool (add it to the skill's `tools`).",
                            wf.name, step.label, step.skill
                        ))
                        .await;
                        return;
                    }
                    if !crate::tools::is_tool_enabled_for_turn(
                        "plan",
                        &self.config,
                        &self.session.tools,
                        Some(&step.skill),
                    ) {
                        self.emit_error(format!(
                            "Multi-step skill '{}' step '{}' uses gate = \"plan\", but the `plan` tool is disabled in config.toml or via `/tools`.",
                            wf.name, step.label
                        ))
                        .await;
                        return;
                    }
                }
                Gate::Verdict => {
                    if step.gate_model.is_none() {
                        if let Some(skill) = skills::find_skill(&self.config, &step.skill)
                            && !skill.allows_tool("review_verdict")
                        {
                            self.emit_error(format!(
                                "Multi-step skill '{}' step '{}' uses gate = \"verdict\", but skill '@{}' does not allow the `review_verdict` tool (add it to the skill's `tools` or set `gate_model`).",
                                wf.name, step.label, step.skill
                            ))
                            .await;
                            return;
                        }
                        if !crate::tools::is_tool_enabled_for_turn(
                            "review_verdict",
                            &self.config,
                            &self.session.tools,
                            Some(&step.skill),
                        ) {
                            self.emit_error(format!(
                                "Multi-step skill '{}' step '{}' uses gate = \"verdict\", but the `review_verdict` tool is disabled in config.toml or via `/tools`.",
                                wf.name, step.label
                            ))
                            .await;
                            return;
                        }
                    }
                }
            }
        }

        // Fail fast: preflight every distinct model referenced by the workflow
        // (step overrides, leaf-skill defaults, and gate models) before step 0.
        let mut models_to_preflight: HashSet<String> = HashSet::new();
        for step in &wf.steps {
            if let Some(ref m) = step.model {
                models_to_preflight.insert(m.clone());
            } else if let Some(target) = skills::find_skill(&self.config, &step.skill)
                && let Some(ref m) = target.model
            {
                models_to_preflight.insert(m.clone());
            }
            if let Some(ref gm) = step.gate_model {
                models_to_preflight.insert(gm.clone());
            }
        }
        for model in models_to_preflight {
            if model == self.model {
                continue;
            }
            let provider = Provider::from_model(&model);
            if let Err(e) = provider.run_preflight(&model, &self.config).await {
                self.emit_error(format!(
                    "Multi-step skill '{}' model '{model}' failed preflight: {e}",
                    wf.name
                ))
                .await;
                return;
            }
        }

        self.turn = turn;
        self.session.workflow = super::WorkflowState {
            name: Some(wf.name.clone()),
            step_index: 0,
            iteration: 0,
            task: args,
            original_model: Some(self.model.clone()),
            context_start_idx: None,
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

    /// Resolves the model to use for `step`: `step.model` -> `target_skill.model`
    /// -> `workflow.original_model` -> current `self.model`.
    fn resolve_step_model(&self, step: &skills::SkillStep) -> String {
        step.model
            .clone()
            .or_else(|| skills::find_skill(&self.config, &step.skill).and_then(|s| s.model.clone()))
            .or_else(|| self.session.workflow.original_model.clone())
            .unwrap_or_else(|| self.model.clone())
    }

    fn restore_workflow_model(&mut self, original_model: Option<String>) {
        if let Some(orig) = original_model
            && orig != self.model
            && let Err(e) = self.switch_model_internal(&orig)
        {
            warn!("Failed to restore workflow original model '{orig}': {e}");
        }
    }

    /// Launches a single step as a leaf-skill turn.
    pub(super) async fn start_workflow_step(&mut self, wf: &SkillDefinition, step_idx: usize) {
        let step = &wf.steps[step_idx];
        let total = wf.steps.len();
        let iteration = self.session.workflow.iteration;

        self.inflight.flags.restore_model_after_turn = None;
        let desired_model = self.resolve_step_model(step);
        if desired_model != self.model
            && let Err(e) = self.switch_model_internal(&desired_model)
        {
            self.terminate_workflow(
                wf,
                &format!(
                    "step '{}' failed to switch to model '{desired_model}': {e}",
                    step.label
                ),
            )
            .await;
            return;
        }

        let mut turn = self.turn.clone();
        turn.enable_tools = true;

        // Each workflow step is a fresh unit of work: reset the plan-autoloop
        // budget so a long previous step can't starve this one (e.g. a
        // review→implement loop-back re-entering a `plan`-gated step).
        self.session.auto_plan_turns = 0;

        self.flush_save_task().await;

        // Render the step's args template before starting the turn (reads from
        // full history so `{{last_response}}` works even for isolated steps).
        let last_response = self.last_assistant_text();
        let rendered =
            skills::render_step_args(&step.args, &self.session.workflow.task, &last_response);
        let rendered = rendered.trim();
        let step_directive = match step.gate {
            Gate::Verdict => {
                if step.gate_model.is_some() {
                    String::new()
                } else {
                    skills::VERDICT_DIRECTIVE.to_string()
                }
            }
            Gate::Plan => skills::PLAN_GATE_DIRECTIVE.to_string(),
            Gate::Always => skills::format_always_step_directive(
                &wf.name,
                step,
                step_idx + 1,
                total,
                wf.steps.get(step_idx + 1),
            ),
        };

        match skills::activate_skill_for_turn(&step.skill, rendered, &[], &mut turn, &self.config) {
            Ok(prompt) => {
                self.turn = turn.clone();
                self.session.workflow.context_start_idx = match step.context {
                    StepContext::Isolated => Some(self.session.messages.len()),
                    StepContext::Shared => None,
                };
                let mut user_text = if prompt.trim().is_empty() {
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
                user_text.push_str(&step_directive);
                let banner = skills::format_step_banner(
                    &wf.name,
                    &step.label,
                    step_idx + 1,
                    total,
                    iteration,
                );
                self.session.messages.push(ChatMessage {
                    include_in_context: false,
                    tool_name: Some("workflow".into()),
                    ..ChatMessage::new("local", banner)
                });
                self.session
                    .messages
                    .push(ChatMessage::new("user", user_text));
                self.save_and_emit_chat(Vec::new()).await;

                let _ = self.tx.send(EngineEvent::WorkflowStep {
                    name: wf.name.clone(),
                    label: step.label.clone(),
                    skill: step.skill.clone(),
                    index: step_idx + 1,
                    total,
                    iteration,
                });

                match step.gate {
                    Gate::Verdict => {
                        let cfg = self.config.clone();
                        let sid = self.session.id.clone();
                        let _ = tokio::task::spawn_blocking(move || {
                            crate::tools::review_verdict::clear_verdict(&cfg, &sid)
                        })
                        .await;
                    }
                    Gate::Plan => {
                        // Seed a baseline plan task when empty so the step has autoloop
                        // fuel from turn one (without clobbering a premade `--plan`).
                        self.seed_plan_gate_baseline(&step.label).await;
                    }
                    Gate::Always => {}
                }

                self.emit_estimated_token_usage();
                self.start_user_turn(&turn).await;
            }
            Err(e) => {
                self.terminate_workflow(wf, &format!("step '{}' failed to start: {e}", step.label))
                    .await;
            }
        }
    }

    /// Seeds a single baseline task into the session plan for a `plan`-gated
    /// step — but ONLY when no plan exists yet. This guarantees the autoloop has
    /// something to loop on from turn one (and an empty-plan "done" signal can't
    /// be faked by doing nothing) without clobbering a plan the user or model
    /// already provided (e.g. via `/plan` or `--plan`), and also handles
    /// loop-backs or empty-task workflow runs.
    async fn seed_plan_gate_baseline(&mut self, step_label: &str) {
        // Respect an author-provided plan: only seed a baseline when empty.
        let cfg = self.config.clone();
        let sid = self.session.id.clone();
        if tokio::task::spawn_blocking(move || crate::tools::plan::should_autoloop(&cfg, &sid))
            .await
            .unwrap_or(false)
        {
            return;
        }

        let task = self.session.workflow.task.trim();
        let (title, notes) = if self.session.workflow.iteration > 0 {
            let t = if task.is_empty() {
                "Address review findings".to_string()
            } else {
                format!("Address review findings: {task}")
            };
            (
                t,
                "Seeded by the workflow's plan gate after a failed review gate. Break down the findings if needed, fix each one, and remove tasks as you complete them.",
            )
        } else {
            let t = if task.is_empty() {
                format!("Complete workflow step: {step_label}")
            } else {
                format!("Implement: {task}")
            };
            (
                t,
                "Seeded by the workflow's plan gate. Refine or replace it with a concrete breakdown, then work through it top-to-bottom.",
            )
        };
        let cfg = self.config.clone();
        let sid = self.session.id.clone();
        let seeded_tasks = tokio::task::spawn_blocking(move || {
            let res = crate::tools::tasks::execute(
                &cfg,
                crate::tools::tasks::ExecParams {
                    kind: crate::tools::tasks::TaskKind::Plan,
                    scope_key: sid.clone(),
                    action: crate::tools::tasks::Action::Add,
                    id: None,
                    title: Some(title),
                    tasks: Vec::new(),
                    status: None,
                    priority: None,
                    notes: Some(notes.into()),
                    show_priority: false,
                    show_status: false,
                    header_label: "Session plan",
                    empty_message: "No active tasks in this session plan.",
                    noun: "task",
                },
            );
            if res.is_ok() {
                crate::tools::plan::fetch_session_plan(&cfg, &sid)
                    .into_iter()
                    .map(PlanTaskItem::from)
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            }
        })
        .await
        .unwrap_or_default();
        if !seeded_tasks.is_empty() {
            let _ = self.tx.send(EngineEvent::PlanUpdated {
                kind: PlanUpdateKind::Seeded,
                tasks: seeded_tasks,
            });
        }
    }

    /// After a step's turn completes with no pending tool calls, evaluate its gate
    /// and advance / loop back / terminate. Returns `true` when the workflow
    /// continued or terminated (so the caller skips normal end-of-turn handling).
    pub(super) async fn maybe_continue_workflow(
        &mut self,
        prompt_tokens: u64,
        eval_tokens: u64,
    ) -> bool {
        let Some(wf_name) = self.session.workflow.name.clone() else {
            return false;
        };
        // Never auto-continue over a queued user interjection.
        if !self.inflight.queued_interjections.is_empty() {
            return false;
        }
        let Some(wf) = skills::find_skill(&self.config, &wf_name)
            .filter(|s| s.is_multi_step())
            .cloned()
        else {
            let original_model = self.session.workflow.original_model.take();
            self.session.workflow.clear();
            self.restore_workflow_model(original_model);
            self.emit_estimated_token_usage();
            return false;
        };

        let step_idx = self.session.workflow.step_index;
        if step_idx >= wf.steps.len() {
            let original_model = self.session.workflow.original_model.take();
            self.session.workflow.clear();
            self.restore_workflow_model(original_model);
            self.emit_estimated_token_usage();
            return false;
        }
        let step = &wf.steps[step_idx];

        self.flush_save_task().await;

        // A `plan`-gated step is "done" only when the session plan is empty.
        // While tasks remain, HOLD (return false) so the caller's plan autoloop
        // re-prompts this same step to keep working — we deliberately do NOT
        // loop/terminate here (that's what a `verdict` gate does).
        if step.gate == Gate::Plan {
            let cfg = self.config.clone();
            let sid = self.session.id.clone();
            let has_tasks =
                tokio::task::spawn_blocking(move || skills::plan_gate_failed(&cfg, &sid))
                    .await
                    .unwrap_or(false);
            if has_tasks {
                info!(
                    "Workflow '{}' step '{}' is plan-gated and tasks remain; holding for the plan autoloop.",
                    wf.name, step.label
                );
                return false;
            }
        }

        // Evaluate the gate for the just-completed step.
        let gate_failed = match step.gate {
            Gate::Always | Gate::Plan => false,
            Gate::Verdict => {
                let cfg = self.config.clone();
                let sid = self.session.id.clone();
                let mut verdict = tokio::task::spawn_blocking(move || {
                    crate::tools::review_verdict::load_verdict(&cfg, &sid)
                })
                .await
                .unwrap_or(None);

                if verdict.is_none()
                    && let Some(ref gate_model) = step.gate_model
                {
                    let _ = self.tx.send(EngineEvent::ToolStarted {
                        summary: format!("evaluating verdict ({gate_model})"),
                        label: None,
                        index: 1,
                        total: 1,
                    });
                    let review_text = self.last_assistant_text();
                    let eval_res = evaluate_verdict_with_model(
                        &self.config,
                        &self.session.id,
                        gate_model,
                        &review_text,
                    )
                    .await;
                    let _ = self.tx.send(EngineEvent::ToolCompleted);
                    match eval_res {
                        Ok(v) => verdict = Some(v),
                        Err(reason) => {
                            let reported = prompt_tokens.saturating_add(eval_tokens);
                            if reported > 0 {
                                self.emit_exact_token_usage(reported);
                            }
                            self.terminate_workflow(&wf, &reason).await;
                            return true;
                        }
                    }
                }

                skills::verdict_gate_failed(verdict.as_ref())
            }
        };

        if gate_failed {
            let Some(loop_label) = step.loop_to.clone() else {
                self.terminate_workflow(&wf, "gate failed and the step has no `loop_to` target")
                    .await;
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
                wf.name, step.label, loop_label, self.session.workflow.iteration, max_iter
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
        let reported = prompt_tokens.saturating_add(eval_tokens);
        if reported > 0 {
            self.emit_exact_token_usage(reported);
        }
        if next_idx >= wf.steps.len() {
            self.complete_workflow(&wf).await;
            return true;
        }
        self.session.workflow.step_index = next_idx;
        info!(
            "Workflow '{}' advancing from step '{}' to '{}'.",
            wf.name, step.label, wf.steps[next_idx].label
        );
        self.start_workflow_step(&wf, next_idx).await;
        true
    }

    /// Terminates an active workflow when a `plan`-gated step held for the
    /// plan autoloop, but the autoloop could not continue (e.g. turn cap hit,
    /// tool declined, or `plan` disabled). Prevents `self.session.workflow`
    /// from remaining dangling across future turns.
    pub(super) async fn terminate_stalled_plan_workflow(&mut self) {
        let Some(wf_name) = self.session.workflow.name.clone() else {
            return;
        };
        let Some(wf) = skills::find_skill(&self.config, &wf_name)
            .filter(|s| s.is_multi_step())
            .cloned()
        else {
            self.abort_workflow_if_active("multi-step skill definition no longer available")
                .await;
            return;
        };

        let max_turns = self.config.app.plan_autoloop_max_turns;
        let reason = if self.inflight.flags.user_declined_tool_in_turn {
            "tool execution was declined while plan tasks remain".to_string()
        } else if !self.config.app.plan_autoloop {
            "`app.plan_autoloop` is disabled while plan tasks remain".to_string()
        } else if !crate::tools::is_tool_enabled_for_turn(
            "plan",
            &self.config,
            &self.session.tools,
            self.active_turn_skill(),
        ) {
            "`plan` tool is disabled while plan tasks remain".to_string()
        } else if self.session.auto_plan_turns >= max_turns {
            format!("plan gate still has remaining tasks after {max_turns} autoloop turn(s)")
        } else {
            "plan autoloop stopped while plan tasks remain".to_string()
        };

        self.terminate_workflow(&wf, &reason).await;
    }

    /// Returns handoff metadata when an active workflow is currently on a
    /// `Gate::Always` step with a subsequent step waiting to run.
    pub(super) fn active_workflow_always_handoff(&self) -> Option<WorkflowAlwaysHandoff> {
        let wf_name = self.session.workflow.name.as_deref()?;
        let wf = skills::find_skill(&self.config, wf_name).filter(|s| s.is_multi_step())?;
        let idx = self.session.workflow.step_index;
        let step = wf.steps.get(idx)?;
        if step.gate != Gate::Always {
            return None;
        }
        let next = wf.steps.get(idx + 1)?;
        Some(WorkflowAlwaysHandoff {
            wf_name: wf.name.clone(),
            step_label: step.label.clone(),
            step_index: idx + 1,
            total_steps: wf.steps.len(),
            next_label: next.label.clone(),
            next_skill: next.skill.clone(),
        })
    }

    /// Marks the workflow complete and clears its state.
    async fn complete_workflow(&mut self, wf: &SkillDefinition) {
        let iterations = self.session.workflow.iteration;
        let original_model = self.session.workflow.original_model.take();
        self.session.workflow.clear();
        self.restore_workflow_model(original_model);
        self.session.auto_plan_turns = 0;
        self.inflight.flags.user_declined_tool_in_turn = false;
        info!(
            "Workflow '{}' completed ({} loop iteration(s)).",
            wf.name, iterations
        );
        let banner = skills::format_completed_banner(&wf.name, iterations);
        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("workflow".into()),
            ..ChatMessage::new("local", banner)
        });
        self.save_and_emit_chat(Vec::new()).await;
        self.emit_estimated_token_usage();
        let _ = self.tx.send(EngineEvent::WorkflowCompleted {
            name: wf.name.clone(),
            iterations,
        });
    }

    /// Terminates the workflow early, surfacing a reason to the user.
    async fn terminate_workflow(&mut self, wf: &SkillDefinition, reason: &str) {
        let original_model = self.session.workflow.original_model.take();
        self.session.workflow.clear();
        self.restore_workflow_model(original_model);
        self.session.auto_plan_turns = 0;
        self.inflight.flags.user_declined_tool_in_turn = false;
        warn!("Workflow '{}' terminated: {reason}", wf.name);
        let msg = format!(
            "Workflow '{}' stopped: {reason}. Review the conversation and continue manually if needed.",
            wf.name
        );
        self.session
            .messages
            .push(ChatMessage::new("error", msg.clone()));
        self.save_and_emit_chat(Vec::new()).await;
        self.emit_estimated_token_usage();
        let _ = self.tx.send(EngineEvent::WorkflowFailed {
            name: wf.name.clone(),
            reason: msg,
        });
    }

    /// Aborts an in-flight workflow (e.g. on cancel, stream error, or empty
    /// response) so it does not stall or dangle across future turns.
    pub(super) async fn abort_workflow_if_active(&mut self, reason: &str) {
        if !self.session.workflow.is_active() {
            return;
        }
        let name = self.session.workflow.name.clone().unwrap_or_default();
        let original_model = self.session.workflow.original_model.take();
        self.session.workflow.clear();
        self.restore_workflow_model(original_model);
        self.session.auto_plan_turns = 0;
        self.inflight.flags.user_declined_tool_in_turn = false;
        warn!("Workflow '{name}' aborted: {reason}");
        let msg = format!("Workflow '{name}' aborted: {reason}.");
        self.session.messages.push(ChatMessage::new("error", msg));
        self.save_and_emit_chat(Vec::new()).await;
        self.emit_estimated_token_usage();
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
            .map_or_default(|m| m.content.clone())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use std::io::Write as _;

    /// Builds a temp config whose `skills_dir` holds one multi-step skill
    /// defined by `skill_md`, plus a ready engine and its event receiver.
    fn setup(
        skill_md: &str,
    ) -> (
        tempfile::TempDir,
        Config,
        CoreEngine,
        tokio::sync::mpsc::UnboundedReceiver<EngineEvent>,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let skills_dir = tmp.path().join("skills");
        let wf_file_dir = skills_dir.join("wf");
        std::fs::create_dir_all(&wf_file_dir).unwrap();
        let mut f = std::fs::File::create(wf_file_dir.join("SKILL.md")).unwrap();
        f.write_all(skill_md.as_bytes()).unwrap();

        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("history").to_string_lossy().into_owned();
        cfg.app.skills_dir = skills_dir.to_string_lossy().into_owned();
        // Populate the discovered skills (normally done in `Config::load`).
        cfg.skills =
            crate::skills::discover_skills_with_groups(&cfg.app.skills_dir, &cfg.tool_groups);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let engine = CoreEngine::new("qwen3.8:27b".into(), cfg.clone(), tx).unwrap();
        (tmp, cfg, engine, rx)
    }

    fn write_test_skill(tmp: &tempfile::TempDir, name: &str, body: &str) {
        let dir = tmp.path().join("skills").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("SKILL.md"), body).unwrap();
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
        assert!(
            !engine.session.workflow.is_active(),
            "state must be cleared"
        );
        let evs = drain(&mut rx);
        assert!(
            evs.iter()
                .any(|e| matches!(e, EngineEvent::WorkflowFailed { name, .. } if name == "wf")),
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
            evs.iter()
                .any(|e| matches!(e, EngineEvent::WorkflowCompleted { name, .. } if name == "wf")),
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
        assert!(
            engine.session.workflow.is_active(),
            "precondition: workflow active"
        );

        // Cancelling the in-flight step must abort the workflow so its state
        // doesn't dangle and "resume" (advance/loop) on the next turn.
        engine.handle_cancel_stream().await;

        assert!(
            !engine.session.workflow.is_active(),
            "cancel must clear workflow state"
        );
        let evs = drain(&mut rx);
        assert!(
            evs.iter()
                .any(|e| matches!(e, EngineEvent::WorkflowFailed { name, .. } if name == "wf")),
            "expected a WorkflowFailed event on cancel, got {evs:?}"
        );

        // A subsequent turn-end must be a no-op (no spurious advancement).
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(
            !continued,
            "no active workflow → should not handle the turn"
        );
    }

    #[tokio::test]
    async fn plan_gate_holds_while_tasks_remain() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (_tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 0);
        // Seed an active plan task → the plan gate must HOLD (return false).
        crate::tools::tasks::execute(
            &engine.config,
            crate::tools::tasks::ExecParams {
                kind: crate::tools::tasks::TaskKind::Plan,
                scope_key: engine.session.id.clone(),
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
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(!continued, "plan-gated step with tasks remaining must hold");
        assert!(
            engine.session.workflow.is_active(),
            "workflow stays active while holding"
        );
    }

    #[tokio::test]
    async fn plan_gate_completes_when_plan_drained_on_last_step() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 0);
        // No active plan tasks → the (last) plan-gated step is done → complete.
        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(
            continued,
            "drained plan gate on the last step should complete"
        );
        assert!(!engine.session.workflow.is_active());
        let evs = drain(&mut rx);
        assert!(
            evs.iter()
                .any(|e| matches!(e, EngineEvent::WorkflowCompleted { name, .. } if name == "wf")),
            "expected a WorkflowCompleted event, got {evs:?}"
        );
    }

    #[tokio::test]
    async fn handle_run_workflow_rejects_plan_gate_without_autoloop_or_plan_tool_or_invalid_loop_to()
     {
        let coder_md = "+++\nname = \"coder\"\ncommand = \"coder\"\ntools = [\"*\"]\n+++\nCoder";
        let review_md = "+++\nname = \"review\"\ncommand = \"review\"\ntools = [\"git\", \"review_verdict\"]\n+++\nReview";
        let review_no_verdict_md = "+++\nname = \"review-noverdict\"\ncommand = \"review-noverdict\"\ntools = [\"git\"]\n+++\nReview";

        // 1. `plan_autoloop = false` -> rejected up-front.
        let md_plan = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (tmp, _cfg, mut engine, mut rx) = setup(md_plan);
        engine.set_save_session(false);
        write_test_skill(&tmp, "coder", coder_md);
        write_test_skill(&tmp, "review", review_md);
        let default_turn = engine.turn.clone();
        engine.config.app.plan_autoloop = false;
        engine
            .handle_run_workflow("wf".into(), "task".into(), default_turn.clone())
            .await;
        assert!(!engine.session.workflow.is_active());
        assert!(drain(&mut rx).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("plan_autoloop")
        )));

        // 2. `plan` disabled in session tools -> rejected up-front even with `tools = ["*"]`.
        engine.config.app.plan_autoloop = true;
        engine.session.tools.disable_tools(&["plan".into()]);
        engine
            .handle_run_workflow("wf".into(), "task".into(), default_turn.clone())
            .await;
        assert!(!engine.session.workflow.is_active());
        assert!(drain(&mut rx).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("plan")
        )));

        // 3. `loop_to` typo (`resolution_errors`) -> rejected up-front.
        let md_bad_loop = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
loop_to = "missing"
+++"#;
        let (tmp2, _cfg2, mut engine2, mut rx2) = setup(md_bad_loop);
        engine2.set_save_session(false);
        write_test_skill(&tmp2, "coder", coder_md);
        write_test_skill(&tmp2, "review", review_md);
        let default_turn2 = engine2.turn.clone();
        engine2
            .handle_run_workflow("wf".into(), "".into(), default_turn2.clone())
            .await;
        assert!(!engine2.session.workflow.is_active());
        assert!(drain(&mut rx2).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("missing")
        )));

        // 4. `--no-tools` (`turn.enable_tools = false`) -> rejected up-front.
        let mut no_tools_turn = default_turn2;
        no_tools_turn.enable_tools = false;
        engine2
            .handle_run_workflow("wf".into(), "".into(), no_tools_turn)
            .await;
        assert!(!engine2.session.workflow.is_active());
        assert!(drain(&mut rx2).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("require tools")
        )));

        // 5. `verdict` gate when skill does not allow `review_verdict` -> rejected up-front.
        let md_no_verdict_skill = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "review"
skill = "review-noverdict"
gate = "verdict"
+++"#;
        let (tmp3, _cfg3, mut engine3, mut rx3) = setup(md_no_verdict_skill);
        engine3.set_save_session(false);
        write_test_skill(&tmp3, "review-noverdict", review_no_verdict_md);
        let default_turn3 = engine3.turn.clone();
        engine3
            .handle_run_workflow("wf".into(), "".into(), default_turn3)
            .await;
        assert!(!engine3.session.workflow.is_active());
        assert!(drain(&mut rx3).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("review_verdict")
        )));

        // 6. `verdict` gate when `review_verdict` disabled in session tools -> rejected up-front.
        let md_verdict = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
+++"#;
        let (tmp4, _cfg4, mut engine4, mut rx4) = setup(md_verdict);
        engine4.set_save_session(false);
        write_test_skill(&tmp4, "review", review_md);
        engine4
            .session
            .tools
            .disable_tools(&["review_verdict".into()]);
        let default_turn4 = engine4.turn.clone();
        engine4
            .handle_run_workflow("wf".into(), "".into(), default_turn4)
            .await;
        assert!(!engine4.session.workflow.is_active());
        assert!(drain(&mut rx4).iter().any(|e| matches!(
            e,
            EngineEvent::Error(msg) if msg.contains("review_verdict")
        )));
    }

    #[tokio::test]
    async fn seed_plan_gate_baseline_seeds_when_empty_and_preserves_premade_plan() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (_tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);

        // Case 1: empty plan + task -> seeds "Implement: <task>".
        activate(&mut engine, 0, 0);
        engine.seed_plan_gate_baseline("implement").await;
        let prompt1 = crate::tools::plan::format_active_plan_for_prompt(
            &engine.config,
            &engine.session.id,
            false,
        )
        .expect("baseline task should be seeded");
        assert!(
            prompt1.contains("Implement: add a feature"),
            "got {prompt1}"
        );

        // Case 2: premade plan already exists -> must NOT be overwritten or duplicated.
        engine.session.workflow.task = "different task".into();
        engine.seed_plan_gate_baseline("implement").await;
        let prompt2 = crate::tools::plan::format_active_plan_for_prompt(
            &engine.config,
            &engine.session.id,
            false,
        )
        .expect("premade plan remains");
        assert!(prompt2.contains("Implement: add a feature"));
        assert!(!prompt2.contains("different task"));

        // Clear plan, then test Case 3: loop-back (`iteration > 0`) with empty task (e.g. `--plan` run).
        crate::tools::tasks::execute(
            &engine.config,
            crate::tools::tasks::ExecParams {
                kind: crate::tools::tasks::TaskKind::Plan,
                scope_key: engine.session.id.clone(),
                action: crate::tools::tasks::Action::Clear,
                id: None,
                title: None,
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
        engine.session.workflow.task.clear();
        engine.session.workflow.iteration = 1;
        engine.seed_plan_gate_baseline("implement").await;
        let prompt3 = crate::tools::plan::format_active_plan_for_prompt(
            &engine.config,
            &engine.session.id,
            false,
        )
        .expect("loop-back baseline should be seeded even with empty task");
        assert!(prompt3.contains("Address review findings"), "got {prompt3}");
    }

    #[tokio::test]
    async fn stalled_plan_gate_at_max_turns_or_declined_tool_terminates_cleanly() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        engine.config.app.plan_autoloop = true;
        engine.config.app.plan_autoloop_max_turns = 2;
        activate(&mut engine, 0, 0);
        engine.seed_plan_gate_baseline("implement").await;
        engine.session.auto_plan_turns = 2;

        // Simulate a stream completion where plan tasks remain but autoloop cap is hit.
        engine.inflight.buffers.stream_buffer = "Still working...".into();
        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 10,
                    eval_tokens: 5,
                    tool_calls: Vec::new(),
                    thoughts: Vec::new(),
                },
                10,
                5,
                Vec::new(),
                Vec::new(),
            )
            .await;

        assert!(
            !engine.session.workflow.is_active(),
            "stalled plan-gated workflow must clear its state instead of dangling"
        );
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowFailed { name, reason }
                    if name == "wf" && reason.contains("2 autoloop turn")
            )),
            "expected WorkflowFailed for autoloop cap, got {evs:?}"
        );
        assert!(
            !evs.iter()
                .any(|e| matches!(e, EngineEvent::StreamDone { .. })),
            "StreamDone must not precede WorkflowFailed (CLI would exit 0 early)"
        );

        // Also test user declining a tool while plan tasks remain.
        activate(&mut engine, 0, 0);
        engine.session.auto_plan_turns = 0;
        engine.inflight.flags.user_declined_tool_in_turn = true;
        engine.inflight.buffers.stream_buffer = "Ok, stopping.".into();
        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 10,
                    eval_tokens: 5,
                    tool_calls: Vec::new(),
                    thoughts: Vec::new(),
                },
                10,
                5,
                Vec::new(),
                Vec::new(),
            )
            .await;

        assert!(!engine.session.workflow.is_active());
        let evs2 = drain(&mut rx);
        assert!(
            evs2.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowFailed { name, reason }
                    if name == "wf" && reason.contains("declined")
            )),
            "expected WorkflowFailed for declined tool, got {evs2:?}"
        );
    }

    #[tokio::test]
    async fn empty_step_response_emits_workflow_failed_without_stream_done() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "commit"
skill = "git-commit"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 0);

        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 10,
                    eval_tokens: 0,
                    tool_calls: Vec::new(),
                    thoughts: Vec::new(),
                },
                10,
                0,
                Vec::new(),
                Vec::new(),
            )
            .await;

        assert!(!engine.session.workflow.is_active());
        let evs = drain(&mut rx);
        assert!(
            evs.iter()
                .any(|e| matches!(e, EngineEvent::WorkflowFailed { name, .. } if name == "wf")),
            "expected WorkflowFailed on empty response, got {evs:?}"
        );
        assert!(
            !evs.iter()
                .any(|e| matches!(e, EngineEvent::StreamDone { .. })),
            "StreamDone must not precede WorkflowFailed (CLI would exit 0 early)"
        );
    }

    #[tokio::test]
    async fn thoughts_only_in_workflow_retries_without_plan_tool_and_aborts_when_exhausted() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "commit"
skill = "git-commit"
+++"#;
        let (tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        write_test_skill(
            &tmp,
            "git-commit",
            "+++\nname = \"git-commit\"\ncommand = \"commit\"\ntools = [\"git\"]\n+++\nCommit",
        );
        engine.refresh_skills();
        engine.config.app.plan_autoloop = true;
        engine.config.app.plan_autoloop_max_turns = 2;
        engine.turn.skill.name = Some("git-commit".into());
        activate(&mut engine, 0, 0);

        let thoughts = vec![crate::session::ThoughtPart {
            text: Some("Thinking about git status...".into()),
            thought_signature: None,
        }];

        // Case 1: thoughts-only on a skill WITHOUT `plan` tool -> must retry,
        // NOT falsely complete `gate = "always"`.
        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 20,
                    eval_tokens: 10,
                    tool_calls: Vec::new(),
                    thoughts: thoughts.clone(),
                },
                20,
                10,
                Vec::new(),
                thoughts.clone(),
            )
            .await;
        engine.finish_active_task();

        assert!(
            engine.session.workflow.is_active(),
            "thoughts-only turn must retry rather than complete `gate = always`"
        );
        assert_eq!(engine.session.auto_plan_turns, 1);
        let evs1 = drain(&mut rx);
        assert!(
            !evs1
                .iter()
                .any(|e| matches!(e, EngineEvent::WorkflowCompleted { .. })),
            "must not complete workflow on thoughts-only turn"
        );

        // Case 2: once retry budget is exhausted, thoughts-only must abort the
        // workflow cleanly (never advance `gate = "always"` or emit StreamDone).
        engine.session.auto_plan_turns = 2;
        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 20,
                    eval_tokens: 10,
                    tool_calls: Vec::new(),
                    thoughts: thoughts.clone(),
                },
                20,
                10,
                Vec::new(),
                thoughts,
            )
            .await;

        assert!(!engine.session.workflow.is_active());
        let evs2 = drain(&mut rx);
        assert!(
            evs2.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowFailed { name, reason }
                    if name == "wf" && reason.contains("internal thoughts")
            )),
            "expected WorkflowFailed when thoughts-only retries are exhausted, got {evs2:?}"
        );
        assert!(
            !evs2.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowCompleted { .. } | EngineEvent::StreamDone { .. }
            )),
            "must not complete or emit StreamDone on exhausted thoughts-only step"
        );
    }

    #[tokio::test]
    async fn queued_interjection_preserves_active_workflow_step_skill() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "review"
skill = "review"
gate = "verdict"
+++"#;
        let (tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);
        write_test_skill(
            &tmp,
            "review",
            "+++\nname = \"review\"\ncommand = \"review\"\ntools = [\"git\", \"review_verdict\"]\n+++\nReview",
        );
        engine.refresh_skills();
        engine.turn.skill.name = Some("review".into());
        activate(&mut engine, 0, 0);

        // Queue a plain user interjection (no `@skill` prefix) mid-workflow.
        engine
            .inflight
            .queued_interjections
            .push(crate::engine::turns::QueuedInterjection {
                msg: ChatMessage::new("user", "focus on concurrency"),
                new_images: Vec::new(),
                turn: TurnConfig {
                    system_prompt: String::new(),
                    num_ctx: 32_768,
                    enable_tools: true,
                    skill: crate::engine::SkillState::default(),
                },
            });

        let flushed = engine.flush_queued_interjections().await;
        engine.finish_active_task();
        assert!(flushed);
        assert_eq!(
            engine.turn.skill.name.as_deref(),
            Some("review"),
            "workflow step's active skill must be preserved across a plain user interjection"
        );
    }

    #[tokio::test]
    async fn completed_workflow_persists_non_context_local_banner() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "commit"
skill = "git-commit"
+++"#;
        let (_tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);
        activate(&mut engine, 0, 1);

        let continued = engine.maybe_continue_workflow(100, 20).await;
        assert!(continued);
        let banner = engine
            .session
            .messages
            .last()
            .expect("expected persisted completion banner");
        assert_eq!(banner.role, "local");
        assert!(!banner.include_in_context);
        assert_eq!(banner.tool_name.as_deref(), Some("workflow"));
        assert_eq!(
            banner.content,
            "✔ workflow `wf` completed after 1 iteration(s)"
        );
    }

    #[tokio::test]
    async fn send_prompt_dispatches_multi_step_skill_and_rejects_nested_multi_step() {
        let outer_md = r#"+++
name = "outer"
command = "outer"

[[steps]]
label = "run-inner"
skill = "inner"
+++"#;
        let inner_md = r#"+++
name = "inner"
command = "inner"

[[steps]]
label = "do-work"
skill = "coder"
+++"#;
        let coder_md = "+++\nname = \"coder\"\ncommand = \"coder\"\ntools = [\"*\"]\n+++\nCoder";

        let (tmp, _cfg, mut engine, mut rx) = setup(outer_md);
        engine.set_save_session(false);
        write_test_skill(&tmp, "inner", inner_md);
        write_test_skill(&tmp, "coder", coder_md);
        engine.refresh_skills();

        // Dispatching `outer` through `handle_send_prompt` (the unified `@name`
        // / `--skill` path) must route into the multi-step driver and reject the
        // nested multi-step step reference up-front.
        let mut turn = engine.turn.clone();
        turn.skill.name = Some("outer".into());
        turn.skill.args = Some("build thing".into());
        engine.handle_send_prompt("build thing".into(), turn).await;

        assert!(!engine.session.workflow.is_active());
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(
                e,
                EngineEvent::Error(msg) if msg.contains("another multi-step skill")
            )),
            "expected error rejecting nested multi-step skill, got {evs:?}"
        );

        // Also verify multi-step skills are rejected as compaction guides.
        let compact_res = engine.resolve_compact_instructions(Some("inner"), None, false);
        assert!(
            compact_res
                .as_ref()
                .is_err_and(|e| e.contains("multi-step skill")),
            "expected multi-step skill to be rejected for compaction, got {compact_res:?}"
        );
    }

    #[tokio::test]
    async fn always_step_emits_handoff_directive_and_workflow_aware_thoughts_nudge() {
        let md = r#"+++
name = "ship"
command = "ship"

[[steps]]
label = "branch"
skill = "git-branch"
args = "Ensure feature branch. {{task}}"

[[steps]]
label = "implement"
skill = "coder"
gate = "plan"
+++"#;
        let (tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);
        write_test_skill(
            &tmp,
            "git-branch",
            "+++\nname = \"git-branch\"\ncommand = \"branch\"\ntools = [\"git\"]\n+++\nBranch",
        );
        write_test_skill(
            &tmp,
            "coder",
            "+++\nname = \"coder\"\ncommand = \"coder\"\ntools = [\"edit_file\", \"plan\"]\n+++\nCoder",
        );
        engine.refresh_skills();
        engine.config.app.plan_autoloop = true;

        let wf = skills::find_skill(&engine.config, "ship").unwrap().clone();
        engine.session.workflow = super::super::WorkflowState {
            name: Some("ship".into()),
            step_index: 0,
            iteration: 0,
            task: "Implement this".into(),
            ..Default::default()
        };

        engine.start_workflow_step(&wf, 0).await;
        engine.finish_active_task();

        let step_user_msg = engine
            .session
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .expect("expected step 1 user message");
        assert!(
            step_user_msg
                .content
                .contains("WORKFLOW STEP 1/2: `branch` in `ship`"),
            "expected step boundary directive, got: {}",
            step_user_msg.content
        );
        assert!(
            step_user_msg
                .content
                .contains("step 2/2 (`implement`, `@coder`)"),
            "expected next-step handoff hint, got: {}",
            step_user_msg.content
        );

        // If the model returns thoughts-only on step 1, the retry nudge must tell
        // it to summarize and hand off rather than "take the next action".
        let thoughts = vec![crate::session::ThoughtPart {
            text: Some("Created branch.".into()),
            thought_signature: None,
        }];
        engine
            .on_stream_done(
                EngineEvent::StreamDone {
                    prompt_tokens: 20,
                    eval_tokens: 10,
                    tool_calls: Vec::new(),
                    thoughts: thoughts.clone(),
                },
                20,
                10,
                Vec::new(),
                thoughts,
            )
            .await;
        engine.finish_active_task();

        let nudge_msg = engine
            .session
            .messages
            .last()
            .expect("expected thoughts-only nudge message");
        assert_eq!(nudge_msg.role, "user");
        assert!(
            nudge_msg
                .content
                .contains("workflow step 'branch' (1/2) is complete"),
            "expected workflow-aware nudge, got: {}",
            nudge_msg.content
        );
        assert!(
            nudge_msg
                .content
                .contains("advances to the next step ('implement')"),
            "expected next step name in nudge, got: {}",
            nudge_msg.content
        );
        assert!(
            !nudge_msg.content.contains("take the next action"),
            "generic nudge should not be used on a Gate::Always handoff step: {}",
            nudge_msg.content
        );
    }

    #[test]
    fn parse_verdict_json_handles_raw_fenced_and_invalid() {
        let raw = r#"{"critical":0,"high":1,"medium":2,"low":3,"nit":4}"#;
        let v = parse_verdict_json(raw).expect("raw json");
        assert_eq!(v.high, 1);
        assert_eq!(v.medium, 2);
        assert!(!v.is_clean());

        let fenced = "```json\n{\"critical\":0,\"high\":0,\"medium\":0,\"low\":1,\"nit\":0}\n```";
        let v2 = parse_verdict_json(fenced).expect("fenced json");
        assert!(v2.is_clean());
        assert_eq!(v2.low, 1);

        // Extra keys (common in LLM output) must not break parsing — only the
        // five known counts matter.
        let extra =
            r#"{"critical":0,"high":1,"medium":0,"low":0,"nit":0,"summary":"1 high finding"}"#;
        let v3 = parse_verdict_json(extra).expect("extra keys tolerated");
        assert_eq!(v3.high, 1);
        assert!(!v3.is_clean());

        assert!(parse_verdict_json("not json at all").is_none());
        assert!(parse_verdict_json("{}").is_none());
        assert!(parse_verdict_json(r#"{"error":"failed to parse"}"#).is_none());
        assert!(parse_verdict_json(r#"{"critical":"zero"}"#).is_none());

        // Partial verdict with only one known severity key is accepted.
        let partial = parse_verdict_json(r#"{"high":2}"#).expect("partial verdict");
        assert_eq!(partial.high, 2);
        assert_eq!(partial.critical, 0);
        assert!(!partial.is_clean());
    }

    #[test]
    fn active_context_messages_slices_for_isolated_steps() {
        let (_tmp, _cfg, mut engine, _rx) = setup(
            r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "s"
skill = "coder"
context = "isolated"
+++"#,
        );

        // Seed some shared history.
        engine
            .session
            .messages
            .push(ChatMessage::new("user", "earlier question"));
        engine
            .session
            .messages
            .push(ChatMessage::new("assistant", "earlier answer"));

        // No isolation → the full history is visible.
        engine.session.workflow.context_start_idx = None;
        assert_eq!(engine.active_context_messages().len(), 2);

        // Isolated from index 1 → only the trailing message is exposed.
        engine.session.workflow.context_start_idx = Some(1);
        let sliced = engine.active_context_messages();
        assert_eq!(sliced.len(), 1);
        assert_eq!(sliced[0].content, "earlier answer");

        // An index beyond the end clamps to an empty slice (no panic).
        engine.session.workflow.context_start_idx = Some(99);
        assert!(engine.active_context_messages().is_empty());
    }

    #[test]
    fn switch_model_internal_and_restore_roundtrip() {
        let (_tmp, _cfg, mut engine, _rx) = setup(
            r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "s"
skill = "coder"
+++"#,
        );

        let original = engine.model.clone();

        // Switch to a different (cross-provider) model.
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());
        assert_eq!(engine.model, "gemini-4-carbon");

        // Restore via the turn flag (standalone leaf-skill path).
        engine.inflight.flags.restore_model_after_turn = Some(original.clone());
        engine.restore_turn_model_if_needed();
        assert_eq!(engine.model, original);
        assert!(engine.inflight.flags.restore_model_after_turn.is_none());

        // Switching to the already-active model is a no-op.
        assert!(engine.switch_model_internal(&original).is_ok());
        assert_eq!(engine.model, original);
    }

    #[tokio::test]
    async fn resolve_step_model_precedence_isolation_and_exit_restoration() {
        let md = r#"+++
name = "wf"
command = "wf"

[[steps]]
label = "step0"
skill = "plain"
model = "step-model"
context = "isolated"

[[steps]]
label = "step1"
skill = "leaf"
context = "shared"

[[steps]]
label = "step2"
skill = "plain"
context = "isolated"
+++"#;
        let (tmp, _cfg, mut engine, _rx) = setup(md);
        engine.set_save_session(false);

        write_test_skill(&tmp, "plain", "+++\nname = \"plain\"\n+++\nPlain.");
        write_test_skill(
            &tmp,
            "leaf",
            "+++\nname = \"leaf\"\nmodel = \"gemini-4-carbon\"\n+++\nLeaf.",
        );
        engine.refresh_skills();

        // Seed shared conversation prior to the workflow.
        engine
            .session
            .messages
            .push(ChatMessage::new("user", "prior shared prompt"));
        engine
            .session
            .messages
            .push(ChatMessage::new("assistant", "prior shared reply"));

        let wf = crate::skills::find_skill(&engine.config, "wf")
            .cloned()
            .unwrap();
        engine.session.workflow = crate::engine::WorkflowState {
            name: Some("wf".into()),
            step_index: 0,
            iteration: 0,
            task: "test task".into(),
            original_model: Some("qwen3.8:27b".into()),
            context_start_idx: None,
        };

        // Precedence check: step.model > leaf.model > original_model.
        assert_eq!(engine.resolve_step_model(&wf.steps[0]), "step-model");
        assert_eq!(engine.resolve_step_model(&wf.steps[1]), "gemini-4-carbon");
        assert_eq!(engine.resolve_step_model(&wf.steps[2]), "qwen3.8:27b");

        // Start step 0 (isolated + step-model).
        engine.start_workflow_step(&wf, 0).await;
        assert_eq!(engine.model, "step-model");
        assert_eq!(engine.session.workflow.context_start_idx, Some(2));
        assert!(
            engine
                .active_context_messages()
                .iter()
                .all(|m| m.content != "prior shared prompt")
        );
        engine.finish_active_task();

        // Start step 1 (shared + leaf model gemini-4-carbon).
        engine.session.workflow.step_index = 1;
        engine.start_workflow_step(&wf, 1).await;
        assert_eq!(engine.model, "gemini-4-carbon");
        assert_eq!(engine.session.workflow.context_start_idx, None);
        assert!(
            engine
                .active_context_messages()
                .iter()
                .any(|m| m.content == "prior shared prompt")
        );
        engine.finish_active_task();

        // Start step 2 (isolated + falls back to original_model qwen3.8:27b).
        engine.session.workflow.step_index = 2;
        engine.start_workflow_step(&wf, 2).await;
        assert_eq!(engine.model, "qwen3.8:27b");
        assert!(engine.session.workflow.context_start_idx.is_some());
        engine.finish_active_task();

        // Switch away again to ensure abort_workflow_if_active restores original_model and clears isolation.
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());
        engine.abort_workflow_if_active("test abort").await;
        assert_eq!(engine.model, "qwen3.8:27b");
        assert_eq!(engine.session.workflow.context_start_idx, None);
        assert!(!engine.session.workflow.is_active());
    }

    #[tokio::test]
    async fn gate_model_failure_terminates_workflow_instead_of_looping() {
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
gate_model = "gemini-4-carbon"
loop_to = "implement"
+++"#;
        let (_tmp, _cfg, mut engine, mut rx) = setup(md);
        engine.set_save_session(false);
        engine.session.workflow = crate::engine::WorkflowState {
            name: Some("wf".into()),
            step_index: 1,
            iteration: 0,
            task: "fix bug".into(),
            original_model: Some("qwen3.8:27b".into()),
            context_start_idx: None,
        };
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());

        // No assistant text at all → evaluate_verdict_with_model returns Err rather
        // than silently looping back to `implement`.
        let handled = engine.maybe_continue_workflow(50, 10).await;
        assert!(handled);
        assert!(!engine.session.workflow.is_active());
        assert_eq!(engine.model, "qwen3.8:27b");
        let evs = drain(&mut rx);
        assert!(
            evs.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowFailed { reason, .. } if reason.contains("gate_model")
            )),
            "expected WorkflowFailed mentioning gate_model, got {evs:?}"
        );
    }
}
