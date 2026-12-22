use super::{ActiveSessionState, CoreEngine, EngineEvent};
use crate::config::{self, Config};
use crate::provider::Provider;
use crate::session::{ChatMessage, SessionManager};
use reqwest::Client;
use std::{fmt::Write as _, path::PathBuf, sync::Arc};
use tracing::{error, info, warn};

/// Builds the user-facing status message after a workspace switch.
fn build_switch_status(
    target_dir: &std::path::Path,
    workspace_name: Option<&str>,
    newly_registered: Option<&str>,
    model_changed: bool,
    model: &str,
    config_err: Option<&String>,
    model_err: Option<&String>,
) -> String {
    let display_path = config::format_tilde_path(target_dir);
    let mut status = match workspace_name {
        Some(name) => format!("Switched workspace to {name} ({display_path})"),
        None => format!("Switched workspace to {display_path}"),
    };
    if let Some(reg_key) = newly_registered {
        let _ = write!(
            status,
            "\nRegistered new workspace '{reg_key}' in workspaces.toml."
        );
    }
    if model_changed {
        let _ = write!(status, "\nModel: {model}");
    }
    if let Some(err) = config_err {
        warn!("{err}");
        let _ = write!(status, "\nWarning: {err}");
    }
    if let Some(err) = model_err {
        let _ = write!(status, "\nWarning: {err}");
    }
    status
}

impl CoreEngine {
    /// Resolves which model to use after a workspace switch based on
    /// precedence rules (CLI override > workspace config > previous model).
    fn resolve_desired_model(&self, new_config: &mut Config) -> String {
        if self.config.cli_model_override {
            new_config.set_cli_model_override();
            return self.model.clone();
        }
        let prev_was_ws = self.config.default_model_from_workspace;
        let new_has_ws = new_config.default_model_from_workspace;
        if new_has_ws || (prev_was_ws && self.model == self.config.startup_model()) {
            new_config.startup_model()
        } else {
            self.model.clone()
        }
    }

    /// Builds an HTTP client for `desired_model`, falling back to the current
    /// model/provider if the desired one fails. Returns a warning message when
    /// the fallback path is taken; returns `Err` when both attempts fail.
    async fn build_client_with_fallback(
        &self,
        desired_model: &str,
        new_config: &Config,
    ) -> Result<(String, Provider, Client, Option<String>), String> {
        let desired_provider = new_config.provider_for(desired_model);
        match desired_provider.build_client(new_config) {
            Ok(client) => Ok((desired_model.to_string(), desired_provider, client, None)),
            Err(e) => {
                let msg = format!("Failed to build HTTP client for model '{desired_model}': {e}");
                error!("{msg}");
                if desired_model == self.model {
                    return Err(msg);
                }
                match self.provider.build_client(new_config) {
                    Ok(fallback_client) => Ok((
                        self.model.clone(),
                        self.provider,
                        fallback_client,
                        Some(msg),
                    )),
                    Err(_) => Err(msg),
                }
            }
        }
    }

    /// Emits all events the UI needs after a workspace switch.
    async fn emit_workspace_switched_events(&mut self) {
        let _ = self.tx.send(EngineEvent::WorkspaceSwitched {
            config: Box::new(self.config.clone()),
            model: self.model.clone(),
            num_ctx: self.turn.num_ctx,
            max_tool_output_size: self.active_max_tool_output_size,
        });
        let _ = self.tx.send(EngineEvent::MemoryUpdated {
            global_memory: self.config.global_memory.clone(),
            workspace_memory: self.config.workspace_memory.clone(),
        });
        let _ = self
            .tx
            .send(EngineEvent::SkillsUpdated(self.config.skills.clone()));
        self.emit_model_config();
        let _ = self
            .tx
            .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(Vec::new()));
        self.emit_sessions(None).await;
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_switch_workspace(&mut self, target: String) {
        if self.is_busy() {
            self.emit_error(
                "Cannot switch workspaces while a turn, tool approval, or queued message is active.",
            )
            .await;
            return;
        }

        let current_ws = {
            let key = self.config.workspace_key();
            if key.is_empty() {
                std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
            } else {
                PathBuf::from(key)
            }
        };

        let target_dir = match config::resolve_workspace_target_from(
            &self.workspaces_path,
            &target,
            &current_ws,
        ) {
            Ok(dir) => dir,
            Err(e) => {
                self.emit_error(format!("Failed to switch workspace: {e}"))
                    .await;
                return;
            }
        };

        info!("Switching workspace to '{}'", target_dir.display());

        let newly_registered =
            match config::register_workspace_if_missing(&self.workspaces_path, &target_dir) {
                Ok(Some(key)) => Some(key),
                Ok(None) => None,
                Err(e) => {
                    warn!("Failed to register workspace in workspaces.toml: {e}");
                    None
                }
            };

        self.flush_save_task().await;

        config::load_dotenv(target_dir.join(".env"));
        let (mut new_config, config_err) = config::Config::load_with_profile(
            &self.config_path,
            &self.workspaces_path,
            &target_dir,
            self.profile_path.as_deref(),
        );

        if let Some(ref cli_allowed) = self.config.cli_allowed_tools {
            new_config.restrict_enabled_tools(cli_allowed);
        }

        let desired_model = self.resolve_desired_model(&mut new_config);

        let new_sessions =
            match SessionManager::new(&new_config.app.history_dir, new_config.workspace.as_deref())
            {
                Ok(sm) => Arc::new(sm),
                Err(e) => {
                    let msg = format!(
                        "Failed to initialize sessions for workspace '{}': {e}",
                        target_dir.display()
                    );
                    error!("{msg}");
                    self.emit_error(msg).await;
                    return;
                }
            };

        let (final_model, final_provider, new_client, model_err) = match self
            .build_client_with_fallback(&desired_model, &new_config)
            .await
        {
            Ok(result) => result,
            Err(msg) => {
                self.emit_error(msg).await;
                return;
            }
        };

        if let Err(e) = std::env::set_current_dir(&target_dir) {
            let msg = format!(
                "Failed to change working directory to '{}': {e}",
                target_dir.display()
            );
            error!("{msg}");
            self.emit_error(msg).await;
            return;
        }

        if let Err(e) = crate::processes::ProcessRegistry::global().set_root(target_dir.clone()) {
            warn!("Failed to update ProcessRegistry root: {e}");
        }

        self.abort_active_state();
        self.clear_attachments().await;

        let model_changed = final_model != self.model;
        self.default_knowledge = new_config.knowledge.clone();
        self.config = new_config;
        self.sessions = new_sessions;
        self.session = ActiveSessionState::new();
        self.model = final_model;
        self.provider = final_provider;
        self.client = new_client;
        if model_changed {
            self.token_calibration.reset();
        }
        self.turn.skill.clear();
        self.turn.num_ctx = self.config.context_for_model(&self.model);
        self.active_max_tool_output_size = self.config.max_tool_output_for_model(&self.model);
        self.sync_active_tool_playbook_budget();

        let status = build_switch_status(
            &target_dir,
            self.config.workspace_name.as_deref(),
            newly_registered.as_deref(),
            model_changed,
            &self.model,
            config_err.as_ref(),
            model_err.as_ref(),
        );

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/workspace".into()),
            ..ChatMessage::new("local", status)
        });

        self.emit_workspace_switched_events().await;
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::{ToolCall, ToolFunction};
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn handle_switch_workspace_rejects_when_tool_approval_pending() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        engine.set_save_session(false);
        engine.inflight.tools.pending_tools.push_back(ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({ "file_path": "Cargo.toml" }),
            },
            thought_signature: None,
        });

        engine
            .handle_switch_workspace(tmp.path().to_string_lossy().into_owned())
            .await;

        let ev = ev_rx.try_recv().expect("expected error event");
        match ev {
            EngineEvent::Error(msg) => {
                assert!(
                    msg.contains("Cannot switch workspaces"),
                    "unexpected error message: {msg}"
                );
            }
            other => panic!("expected EngineEvent::Error, got {other:?}"),
        }
    }
}
