#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::config::{Config, Memory, MemoryScope, save_scoped_memory};
use archon::engine::{CoreEngine, EngineCommand, EngineEvent};
use archon::session::{ChatMessage, SessionManager};
use std::path::PathBuf;
use std::sync::OnceLock;
use tokio::sync::{Mutex, mpsc};

/// Serialize tests in this binary that mutate process-global CWD.
fn cwd_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct CwdGuard(PathBuf);

impl CwdGuard {
    fn capture() -> Self {
        Self(std::env::current_dir().unwrap())
    }
}

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.0);
    }
}

async fn drain_until_token_usage(
    ev_rx: &mut mpsc::UnboundedReceiver<EngineEvent>,
) -> Vec<EngineEvent> {
    let mut events = Vec::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, ev_rx.recv()).await {
        let done = matches!(ev, EngineEvent::TokenUsageUpdated { .. });
        events.push(ev);
        if done {
            break;
        }
    }
    events
}

#[tokio::test]
async fn switch_workspace_by_name_reloads_config_memory_skills_sessions_and_cwd() {
    let _lock = cwd_lock().lock().await;
    let _cwd_guard = CwdGuard::capture();

    let tmp = tempfile::tempdir().unwrap();
    let ws_a = tmp.path().join("proj-a");
    let ws_b = tmp.path().join("proj-b");
    let sub_b = ws_b.join("nested");
    let history_dir = tmp.path().join("sessions");
    let skills_a = tmp.path().join("skills-a");
    let skills_b = tmp.path().join("skills-b");
    std::fs::create_dir_all(&ws_a).unwrap();
    std::fs::create_dir_all(&sub_b).unwrap();
    std::fs::create_dir_all(&history_dir).unwrap();
    std::fs::create_dir_all(skills_a.join("skill-a")).unwrap();
    std::fs::create_dir_all(skills_b.join("skill-b")).unwrap();

    std::fs::write(
        skills_a.join("skill-a/SKILL.md"),
        "---\nname: skill-a\ndescription: Skill A\n---\nBody A\n",
    )
    .unwrap();
    std::fs::write(
        skills_b.join("skill-b/SKILL.md"),
        "---\nname: skill-b\ndescription: Skill B\n---\nBody B\n",
    )
    .unwrap();

    let canon_a = dunce::canonicalize(&ws_a).unwrap();
    let canon_b = dunce::canonicalize(&ws_b).unwrap();
    let canon_sub_b = dunce::canonicalize(&sub_b).unwrap();

    let base_cfg_path = tmp.path().join("config.toml");
    let workspaces_path = tmp.path().join("workspaces.toml");

    std::fs::write(
        &base_cfg_path,
        format!(
            r#"
[app]
default_model = "qwen3.8:27b"
history_dir = "{}"
skills_dir = "{}"
allow_hidden = false

[[models]]
name = "qwen3.8:27b"
context = 32768
max_tool_output_size = 131072

[[models]]
name = "qwen3-ws-b:14b"
context = 65536
max_tool_output_size = 262144
"#,
            history_dir.display(),
            skills_a.display(),
        ),
    )
    .unwrap();

    std::fs::write(
        &workspaces_path,
        format!(
            r#"
[alpha]
workspace = "{}"

[beta]
workspace = "{}"

[beta.app]
default_model = "qwen3-ws-b:14b"
skills_dir = "{}"
allow_hidden = true
"#,
            canon_a.display(),
            canon_b.display(),
            skills_b.display(),
        ),
    )
    .unwrap();

    // Seed workspace-scoped memory and sessions for both workspaces.
    save_scoped_memory(
        MemoryScope::Workspace,
        &history_dir.to_string_lossy(),
        &canon_a.to_string_lossy(),
        &Memory::new(vec!["fact from alpha".into()], true),
    )
    .unwrap();
    save_scoped_memory(
        MemoryScope::Workspace,
        &history_dir.to_string_lossy(),
        &canon_b.to_string_lossy(),
        &Memory::new(vec!["fact from beta".into()], true),
    )
    .unwrap();

    let sm_a = SessionManager::new(
        &history_dir.to_string_lossy(),
        Some(&canon_a.to_string_lossy()),
    )
    .unwrap();
    sm_a.save(
        "sess_a",
        Some("Alpha Session"),
        "qwen3.8:27b",
        "",
        32768,
        &[ChatMessage::new("user", "hello alpha")],
        &[],
        false,
        false,
    )
    .unwrap();
    let sm_b = SessionManager::new(
        &history_dir.to_string_lossy(),
        Some(&canon_b.to_string_lossy()),
    )
    .unwrap();
    sm_b.save(
        "sess_b",
        Some("Beta Session"),
        "qwen3-ws-b:14b",
        "",
        65536,
        &[ChatMessage::new("user", "hello beta")],
        &[],
        false,
        false,
    )
    .unwrap();

    std::env::set_current_dir(&canon_a).unwrap();
    let (cfg_a, cfg_err) = Config::load(&base_cfg_path, &workspaces_path, &canon_a);
    assert!(cfg_err.is_none(), "{cfg_err:?}");
    assert_eq!(cfg_a.workspace_name.as_deref(), Some("alpha"));
    assert_eq!(cfg_a.workspace_memory.items, vec!["fact from alpha"]);

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let mut engine = CoreEngine::new(cfg_a.startup_model(), cfg_a, ev_tx).unwrap();
    engine.set_config_paths(base_cfg_path.clone(), workspaces_path.clone());
    let handle = tokio::spawn(engine.run(cmd_rx));

    // Drain initial TokenUsageUpdated from engine startup.
    let _ = drain_until_token_usage(&mut ev_rx).await;

    // 1. Switch by workspace name ("beta").
    cmd_tx
        .send(EngineCommand::SwitchWorkspace("beta".into()))
        .unwrap();
    let events = drain_until_token_usage(&mut ev_rx).await;

    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_b
    );

    let ws_ev = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::WorkspaceSwitched {
                config,
                model,
                num_ctx,
                max_tool_output_size,
            } => Some((config, model, *num_ctx, *max_tool_output_size)),
            _ => None,
        })
        .expect("expected WorkspaceSwitched event");
    assert_eq!(ws_ev.0.workspace_name.as_deref(), Some("beta"));
    assert_eq!(
        ws_ev.0.workspace.as_deref(),
        Some(canon_b.to_str().unwrap())
    );
    assert!(ws_ev.0.app.allow_hidden);
    assert_eq!(ws_ev.1, "qwen3-ws-b:14b");
    assert_eq!(ws_ev.2, 65536);
    assert_eq!(ws_ev.3, 262144);

    let mem_ev = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::MemoryUpdated {
                workspace_memory, ..
            } => Some(workspace_memory),
            _ => None,
        })
        .expect("expected MemoryUpdated event");
    assert_eq!(mem_ev.items, vec!["fact from beta"]);

    let skills_ev = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::SkillsUpdated(s) => Some(s),
            _ => None,
        })
        .expect("expected SkillsUpdated event");
    assert!(skills_ev.iter().any(|s| s.name == "skill-b"));
    assert!(!skills_ev.iter().any(|s| s.name == "skill-a"));

    let sessions_ev = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::SessionsListed(list) => Some(list),
            _ => None,
        })
        .expect("expected SessionsListed event");
    assert_eq!(sessions_ev.len(), 1);
    assert_eq!(sessions_ev[0].id, "sess_b");

    let chat_ev = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::ChatUpdated { messages, .. } => Some(messages),
            _ => None,
        })
        .expect("expected ChatUpdated event");
    assert_eq!(chat_ev.len(), 1);
    assert_eq!(chat_ev[0].role, "local");
    assert!(!chat_ev[0].include_in_context);
    assert!(chat_ev[0].content.contains("Switched workspace to beta"));

    // 2. Switch by relative path ("nested") from beta.
    cmd_tx
        .send(EngineCommand::SwitchWorkspace("nested".into()))
        .unwrap();
    let rel_events = drain_until_token_usage(&mut ev_rx).await;
    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_sub_b
    );
    let rel_ws = rel_events
        .iter()
        .find_map(|e| match e {
            EngineEvent::WorkspaceSwitched { config, model, .. } => Some((config, model)),
            _ => None,
        })
        .expect("expected WorkspaceSwitched for relative path");
    assert_eq!(rel_ws.0.workspace_name.as_deref(), Some("nested"));
    assert_eq!(
        rel_ws.0.workspace.as_deref(),
        Some(canon_sub_b.to_str().unwrap())
    );
    // Leaving beta (which had a workspace model override) restores the global default model.
    assert_eq!(rel_ws.1, "qwen3.8:27b");

    // 3. Reject non-existent target without changing CWD.
    cmd_tx
        .send(EngineCommand::SwitchWorkspace("does-not-exist".into()))
        .unwrap();
    let err_ev = tokio::time::timeout(std::time::Duration::from_secs(5), ev_rx.recv())
        .await
        .unwrap()
        .unwrap();
    match err_ev {
        EngineEvent::Error(msg) => {
            assert!(msg.contains("Failed to switch workspace"), "{msg}");
        }
        other => panic!("expected Error event, got {other:?}"),
    }
    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_sub_b
    );

    drop(cmd_tx);
    handle.await.unwrap();

    // 4. Verify an active profile persists across runtime workspace switches.
    let profile_path = tmp.path().join("profiles").join("work.toml");
    std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
    std::fs::write(
        &profile_path,
        "[app]\ndefault_model = \"qwen3-prof:8b\"\nmax_files = 321\n",
    )
    .unwrap();

    let (prof_cfg_a, prof_err) = Config::load_with_profile(
        &base_cfg_path,
        &workspaces_path,
        &canon_a,
        Some(&profile_path),
    );
    assert!(prof_err.is_none(), "{prof_err:?}");
    assert_eq!(prof_cfg_a.profile_name.as_deref(), Some("work"));
    assert_eq!(prof_cfg_a.app.default_model, "qwen3-prof:8b");

    let (cmd_tx2, cmd_rx2) = mpsc::unbounded_channel();
    let (ev_tx2, mut ev_rx2) = mpsc::unbounded_channel();
    let mut engine2 = CoreEngine::new(prof_cfg_a.startup_model(), prof_cfg_a, ev_tx2).unwrap();
    engine2.set_config_paths(base_cfg_path, workspaces_path);
    engine2.set_profile_path(Some(profile_path));
    let handle2 = tokio::spawn(engine2.run(cmd_rx2));
    let _ = drain_until_token_usage(&mut ev_rx2).await;

    cmd_tx2
        .send(EngineCommand::SwitchWorkspace("beta".into()))
        .unwrap();
    let beta_events = drain_until_token_usage(&mut ev_rx2).await;
    let beta_ws = beta_events
        .iter()
        .find_map(|e| match e {
            EngineEvent::WorkspaceSwitched { config, model, .. } => Some((config, model)),
            _ => None,
        })
        .expect("expected WorkspaceSwitched for beta with profile");
    assert_eq!(beta_ws.0.profile_name.as_deref(), Some("work"));
    assert_eq!(beta_ws.0.app.max_files, 321);
    assert_eq!(beta_ws.1, "qwen3-ws-b:14b"); // workspace model override wins over profile

    cmd_tx2
        .send(EngineCommand::SwitchWorkspace("nested".into()))
        .unwrap();
    let nested_events = drain_until_token_usage(&mut ev_rx2).await;
    let nested_ws = nested_events
        .iter()
        .find_map(|e| match e {
            EngineEvent::WorkspaceSwitched { config, model, .. } => Some((config, model)),
            _ => None,
        })
        .expect("expected WorkspaceSwitched for nested with profile");
    assert_eq!(nested_ws.0.profile_name.as_deref(), Some("work"));
    assert_eq!(nested_ws.0.app.max_files, 321);
    assert_eq!(nested_ws.1, "qwen3-prof:8b"); // leaving beta restores profile model

    drop(cmd_tx2);
    handle2.await.unwrap();
}
