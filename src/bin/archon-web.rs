//! `archon-web` — serve the Archon engine behind a browser-based web UI.
//!
//! Boot sequence mirrors `src/main.rs` (config load, provider preflight, engine
//! spawn) but replaces the TUI/CLI event loop with an axum HTTP + WebSocket
//! server that bridges to the engine's command/event channels.

use anyhow::{Context, Result, bail};
use archon::config::{
    Config, WorkspaceEnsureOutcome, archon_config_root, ensure_workspace_config, load_dotenv,
    workspaces_config_path,
};
use archon::engine::CoreEngine;
use archon::processes::ProcessRegistry;
use archon::tools::{canonicalize_workspace_dir, workspace_root_from_config};
use archon::web::server::{
    WebState, WebStateSnapshot, build_router, generate_auth_token, spawn_event_broadcaster,
    validate_auth_token,
};
use clap::Parser;
use std::env;
use std::sync::Arc;
use tokio::sync::{RwLock, broadcast, mpsc, oneshot, watch};
use tracing::{error, info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "archon-web",
    version,
    about = "Archon web UI — serve the engine behind a browser-based interface"
)]
struct WebArgs {
    /// Run in a specific workspace directory (alias: -C)
    #[arg(
        short = 'w',
        long = "workspace",
        short_alias = 'C',
        conflicts_with = "scratch"
    )]
    workspace: Option<std::path::PathBuf>,

    /// Run in an isolated scratch directory under `$TMPDIR`.
    #[arg(long = "scratch", conflicts_with = "workspace")]
    scratch: bool,

    /// Use a named config profile layered on top of the base `config.toml`.
    #[arg(short = 'P', long = "profile")]
    profile: Option<String>,

    /// Model name to use
    #[arg(short = 'm', long = "model")]
    model: Option<String>,

    /// Host to bind the web server (default: 127.0.0.1)
    #[arg(long = "host", default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on (default: 3000)
    #[arg(short = 'p', long = "port", default_value_t = 3000)]
    port: u16,

    /// Explicit access token for authenticating web/WebSocket clients
    /// (defaults to `ARCHON_WEB_TOKEN` or a random per-launch 256-bit token).
    #[arg(long = "token")]
    token: Option<String>,

    /// Increase log verbosity (-v = debug, -vv = trace)
    #[arg(short = 'v', action = clap::ArgAction::Count)]
    verbose: u8,

    /// Reduce log output to errors only
    #[arg(long = "quiet")]
    quiet: bool,

    /// Do not persist the session to archon.db
    #[arg(long = "no-save", visible_alias = "ephemeral")]
    no_save: bool,

    /// Restrict enabled tools (names or @groups, comma-separated)
    #[arg(long = "allowed-tools", visible_alias = "tools")]
    allowed_tools: Option<String>,
}

/// Waits for either SIGINT (Ctrl+C) or SIGTERM (on Unix).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = WebArgs::parse();

    // ── Resolve working directory ──────────────────────────────────────────
    let initial_cwd = env::current_dir()?;
    let cwd = if args.scratch {
        let canon = archon::cli::resolve_scratch_dir()?;
        env::set_current_dir(&canon)
            .with_context(|| format!("Failed to chdir to '{}'", canon.display()))?;
        eprintln!("Scratch workspace: {}", canon.display());
        canon
    } else if let Some(raw) = args.workspace.as_deref() {
        let canon = canonicalize_workspace_dir(&raw.to_string_lossy())?;
        env::set_current_dir(&canon)
            .with_context(|| format!("Failed to chdir to '{}'", canon.display()))?;
        canon
    } else {
        dunce::canonicalize(initial_cwd)?
    };

    // ── Load config ────────────────────────────────────────────────────────
    let config_root = archon_config_root();
    let base_config_path = config_root.join("config.toml");
    let workspaces_path = workspaces_config_path();

    load_dotenv(".env");
    load_dotenv(config_root.join(".env"));

    let profile_name = args
        .profile
        .clone()
        .or_else(|| env::var("ARCHON_PROFILE").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let profile_path = match profile_name.as_deref() {
        Some(name) => {
            let path = archon::config::profile_config_path(name)?;
            if path.is_dir() {
                bail!(
                    "Profile '{name}' at {} is a directory, not a file.",
                    path.display()
                );
            }
            if !path.is_file() {
                let available = archon::config::list_profiles();
                let hint = if available.is_empty() {
                    format!(
                        "no profiles defined yet (create one in {})",
                        archon::config::profiles_dir().display()
                    )
                } else {
                    format!("available profiles: {}", available.join(", "))
                };
                bail!("Profile '{name}' not found at {}. {}", path.display(), hint);
            }
            Some(path)
        }
        None => None,
    };

    if !args.scratch {
        match ensure_workspace_config(&workspaces_path, &cwd)? {
            WorkspaceEnsureOutcome::Configured => {}
            WorkspaceEnsureOutcome::Declined => {
                eprintln!("Exiting Archon Web.");
                std::process::exit(0);
            }
            WorkspaceEnsureOutcome::NoInteractiveTerminal => {
                std::process::exit(1);
            }
        }
    }

    let (mut config, config_err) = Config::load_with_profile(
        &base_config_path,
        &workspaces_path,
        &cwd,
        profile_path.as_deref(),
    );
    if profile_path.is_some() && config.profile_name.is_none() {
        bail!(
            "{}",
            config_err.unwrap_or_else(|| "Failed to load requested profile.".to_string())
        );
    }
    if args.scratch {
        config.workspace = Some(cwd.to_string_lossy().into_owned());
    }

    // ── Resolve auth token ─────────────────────────────────────────────────
    let auth_token = match args
        .token
        .clone()
        .or_else(|| env::var("ARCHON_WEB_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(tok) => {
            validate_auth_token(&tok)?;
            tok
        }
        None => generate_auth_token()?,
    };

    // ── Init infrastructure ────────────────────────────────────────────────
    let registry_root = workspace_root_from_config(&config).unwrap_or_else(|_| cwd.clone());
    ProcessRegistry::global().init_root(registry_root)?;

    if let Some(ref allowed) = args.allowed_tools {
        let list: Vec<String> = allowed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        config.validate_allowed_tools(&list)?;
        config.restrict_enabled_tools(&list);
    }

    if args.model.is_some() {
        config.set_cli_model_override();
    }

    let log_filter = match (args.quiet, args.verbose) {
        (true, _) => Some("error"),
        (false, 0) => None,
        (false, 1) => Some("debug"),
        _ => Some("trace"),
    };
    let guard = archon::logger::init(&config.app.history_dir, log_filter);

    if let Some(ref err) = config_err {
        warn!("{err}");
    } else {
        info!("Archon Web starting up. Config loaded successfully.");
    }

    // ── Provider preflight ─────────────────────────────────────────────────
    let target_model = args.model.clone().unwrap_or_else(|| config.startup_model());
    let provider = config.provider_for(&target_model);

    info!(
        "Targeting model: {} (Provider: {:?})",
        target_model, provider
    );

    if let Err(e) = provider.run_preflight(&target_model, &config).await {
        error!("Preflight failed: {e}");
        eprintln!("{e}");
        drop(guard);
        std::process::exit(1);
    }

    // ── Bind listener early so port/host errors fail before spawning engine ─
    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port))
        .await
        .with_context(|| format!("Failed to bind web server on {}:{}", args.host, args.port))?;
    let addr = listener.local_addr()?;

    if !addr.ip().is_loopback() {
        warn!(
            "Binding to non-loopback address {addr}: HTTP/WS traffic is unencrypted unless fronted by TLS."
        );
        eprintln!(
            "Warning: listening on non-loopback address {addr} without TLS. Keep the access token secret."
        );
    }

    // ── Create engine + channels ───────────────────────────────────────────
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();

    let mut engine = CoreEngine::new(target_model.clone(), config.clone(), ev_tx)?;
    engine.set_profile_path(profile_path.clone());
    if args.no_save {
        engine.set_save_session(false);
    }
    let (engine_done_tx, mut engine_done_rx) = oneshot::channel::<()>();
    let engine_handle = tokio::spawn(async move {
        engine.run(cmd_rx).await;
        let _ = engine_done_tx.send(());
    });

    // ── Build web server ───────────────────────────────────────────────────
    let (event_broadcast, _) = broadcast::channel::<archon::web::protocol::WireEvent>(256);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let snapshot = Arc::new(RwLock::new(WebStateSnapshot::new(
        config.clone(),
        target_model.clone(),
    )));
    let broadcaster_handle =
        spawn_event_broadcaster(ev_rx, event_broadcast.clone(), Arc::clone(&snapshot));

    let state = WebState {
        cmd_tx,
        event_broadcast,
        snapshot,
        auth_token: Arc::from(auth_token.as_str()),
        shutdown: shutdown_rx,
    };
    let app = build_router(state);

    info!("Web server listening on http://{addr}");
    eprintln!("Archon Web UI: http://{addr}/?token={auth_token}");

    // ── Run the server ─────────────────────────────────────────────────────
    let shutdown_tx_for_signal = shutdown_tx.clone();
    let serve_result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                () = shutdown_signal() => {
                    info!("Received shutdown signal, closing web server");
                }
                _ = &mut engine_done_rx => {
                    info!("Engine exited, closing web server");
                }
            }
            let _ = shutdown_tx_for_signal.send(true);
        })
        .await
        .context("Server error");

    // Signal all active WebSocket handlers to disconnect and drop their
    // `cmd_tx` clones so `CoreEngine::run` receives EOF and runs full cleanup.
    let _ = shutdown_tx.send(true);

    if let Err(e) = engine_handle.await {
        error!("Engine task panicked: {e}");
    }
    let _ = broadcaster_handle.await;
    drop(guard);
    serve_result
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_definition_has_no_flag_collisions() {
        WebArgs::command().debug_assert();
    }

    #[test]
    fn cli_parses_defaults_and_ipv6_host() {
        let defaults = WebArgs::try_parse_from(["archon-web"]).unwrap();
        assert_eq!(defaults.host, "127.0.0.1");
        assert_eq!(defaults.port, 3000);
        assert!(!defaults.scratch);
        assert!(defaults.token.is_none());

        let custom = WebArgs::try_parse_from([
            "archon-web",
            "--host",
            "::1",
            "-p",
            "8080",
            "--token",
            "my-secret-token",
            "--scratch",
            "--no-save",
        ])
        .unwrap();
        assert_eq!(custom.host, "::1");
        assert_eq!(custom.port, 8080);
        assert_eq!(custom.token.as_deref(), Some("my-secret-token"));
        assert!(custom.scratch);
        assert!(custom.no_save);
    }

    #[test]
    fn cli_rejects_scratch_with_workspace() {
        let res = WebArgs::try_parse_from(["archon-web", "--scratch", "-w", "/tmp"]);
        assert!(res.is_err());
    }
}
