#![allow(clippy::unwrap_used, clippy::expect_used)]
use archon::config::Config;
use archon::engine::{CoreEngine, EngineCommand, EngineEvent};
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

async fn recv_until<F>(
    ev_rx: &mut mpsc::UnboundedReceiver<EngineEvent>,
    mut pred: F,
) -> Vec<EngineEvent>
where
    F: FnMut(&EngineEvent) -> bool,
{
    let mut events = Vec::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, ev_rx.recv()).await {
        let done = pred(&ev);
        events.push(ev);
        if done {
            break;
        }
    }
    events
}

#[tokio::test]
async fn change_dir_updates_cwd_lightweight_without_resetting_chat() {
    let _lock = cwd_lock().lock().await;
    let _cwd_guard = CwdGuard::capture();

    let tmp = tempfile::tempdir().unwrap();
    let dir_a = tmp.path().join("proj-a");
    let dir_b = tmp.path().join("proj-b");
    let sub_b = dir_b.join("nested");
    let history_dir = tmp.path().join("sessions");
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&sub_b).unwrap();
    std::fs::create_dir_all(&history_dir).unwrap();

    let canon_a = dunce::canonicalize(&dir_a).unwrap();
    let canon_b = dunce::canonicalize(&dir_b).unwrap();
    let canon_sub_b = dunce::canonicalize(&sub_b).unwrap();

    std::env::set_current_dir(&canon_a).unwrap();
    let mut cfg = Config::default();
    cfg.app.history_dir = history_dir.to_string_lossy().into_owned();
    cfg.workspace = Some(canon_a.to_string_lossy().into_owned());

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
    engine.set_save_session(false);
    let handle = tokio::spawn(engine.run(cmd_rx));

    // Drain initial TokenUsageUpdated from engine startup.
    let _ = recv_until(&mut ev_rx, |e| {
        matches!(e, EngineEvent::TokenUsageUpdated { .. })
    })
    .await;

    // 1. Absolute /cd to proj-b.
    cmd_tx
        .send(EngineCommand::ChangeDir(
            canon_b.to_string_lossy().into_owned(),
        ))
        .unwrap();
    let events = recv_until(&mut ev_rx, |e| matches!(e, EngineEvent::ChatUpdated { .. })).await;
    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_b
    );
    assert!(events.iter().any(|e| matches!(
        e,
        EngineEvent::CwdChanged(p) if p == canon_b.to_string_lossy().as_ref()
    )));

    // 2. Relative /cd to nested subdir preserves previous local message in chat.
    cmd_tx
        .send(EngineCommand::ChangeDir("nested".into()))
        .unwrap();
    let events = recv_until(&mut ev_rx, |e| matches!(e, EngineEvent::ChatUpdated { .. })).await;
    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_sub_b
    );
    let chat_msgs = events
        .iter()
        .find_map(|e| match e {
            EngineEvent::ChatUpdated { messages, .. } => Some(messages),
            _ => None,
        })
        .expect("expected ChatUpdated");
    assert_eq!(chat_msgs.len(), 2, "lightweight /cd must keep chat history");

    // 3. Nonexistent path emits an error and leaves CWD unchanged.
    cmd_tx
        .send(EngineCommand::ChangeDir("does-not-exist".into()))
        .unwrap();
    let events = recv_until(&mut ev_rx, |e| matches!(e, EngineEvent::Error(_))).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, EngineEvent::Error(m) if m.contains("does not exist")))
    );
    assert_eq!(
        dunce::canonicalize(std::env::current_dir().unwrap()).unwrap(),
        canon_sub_b
    );

    drop(cmd_tx);
    handle.await.unwrap();
}
