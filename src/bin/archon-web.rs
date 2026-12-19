//! `archon-web` — serve the Archon engine behind a browser-based web UI.
//!
//! Boot sequence mirrors `src/main.rs` (config load, provider preflight, engine
//! spawn) but replaces the TUI/CLI event loop with an axum HTTP + WebSocket
//! server that bridges to the engine's command/event channels.

use anyhow::{Context, Result};
use archon::config::{
    Config, WorkspaceEnsureOutcome, archon_config_root, ensure_workspace_config, load_dotenv,
    workspaces_config_path,
};
use archon::engine::CoreEngine;
use archon::processes::ProcessRegistry;
use archon::tools::{canonicalize_workspace_dir, workspace_root_from_config};
use archon::web::server::{WebState, build_router, spawn_event_broadcaster};
use clap::Parser;
use std::env;
use std::net::SocketAddr;
use tokio::sync::{broadcast, mpsc};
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
            if !path.is_file() {
                anyhow::bail!("Profile '{name}' not found at {}", path.display());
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
    if args.scratch {
        config.workspace = Some(cwd.to_string_lossy().into_owned());
    }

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

    // ── Create engine + channels ───────────────────────────────────────────
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();

    let mut engine = CoreEngine::new(target_model.clone(), config.clone(), ev_tx)?;
    engine.set_profile_path(profile_path.clone());
    if args.no_save {
        engine.set_save_session(false);
    }
    let engine_handle = tokio::spawn(engine.run(cmd_rx));

    // ── Build web server ───────────────────────────────────────────────────
    let (event_broadcast, _) = broadcast::channel::<archon::web::protocol::WireEvent>(256);
    let broadcaster_handle = spawn_event_broadcaster(ev_rx, event_broadcast.clone());

    let state = WebState {
        cmd_tx,
        event_broadcast,
    };
    let app = build_router(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!("Web server listening on http://{addr}");
    eprintln!("Archon Web UI: http://{addr}");

    // ── Run the server ─────────────────────────────────────────────────────
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            // Wait for Ctrl+C or engine exit.
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    info!("Received Ctrl+C, shutting down");
                }
                res = engine_handle => {
                    if let Err(e) = res {
                        error!("Engine task panicked: {e}");
                    }
                }
            }
        })
        .await
        .context("Server error")?;

    let _ = broadcaster_handle.await;
    drop(guard);
    Ok(())
}
