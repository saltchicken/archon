use super::{CoreEngine, EngineEvent};
use crate::config;
use crate::session::ChatMessage;
use std::path::PathBuf;
use tracing::{error, info, warn};

impl CoreEngine {
    /// Lightweight working-directory switcher (`/cd <path>`): updates the
    /// process CWD, `ProcessRegistry` root, and `config.workspace` without
    /// reloading config, resetting chat history, or switching models.
    pub(super) async fn handle_change_dir(&mut self, target: String) {
        if self.is_busy() {
            self.emit_error(
                "Cannot change directory while a turn, tool approval, or queued message is active.",
            )
            .await;
            return;
        }

        let current_dir = self
            .config
            .workspace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));

        let target_dir = match config::resolve_cd_target(&target, &current_dir) {
            Ok(dir) => dir,
            Err(e) => {
                self.emit_error(format!("Failed to change directory: {e}"))
                    .await;
                return;
            }
        };

        info!("Changing working directory to '{}'", target_dir.display());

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

        let target_str = target_dir.to_string_lossy().into_owned();
        self.config.workspace = Some(target_str.clone());

        let display_path = config::format_tilde_path(&target_dir);
        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/cd".into()),
            ..ChatMessage::new("local", format!("Changed directory to {display_path}"))
        });

        let _ = self.tx.send(EngineEvent::CwdChanged(target_str));
        self.emit_chat();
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
    async fn handle_change_dir_rejects_when_tool_approval_pending() {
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
            .handle_change_dir(tmp.path().to_string_lossy().into_owned())
            .await;

        let ev = ev_rx.try_recv().expect("expected error event");
        match ev {
            EngineEvent::Error(msg) => {
                assert!(
                    msg.contains("Cannot change directory"),
                    "unexpected error message: {msg}"
                );
            }
            other => panic!("expected EngineEvent::Error, got {other:?}"),
        }
    }
}
