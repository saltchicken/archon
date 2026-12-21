use anyhow::{Context, Result, bail};
use archon::cli::{CliApp, CliArgs, resolve_scratch_dir};
use archon::config::{
    Config, WorkspaceEnsureOutcome, archon_config_root, ensure_workspace_config, load_dotenv,
    workspaces_config_path,
};
use archon::engine::{CoreEngine, PlanSource};
use archon::processes::ProcessRegistry;
use archon::tools::{canonicalize_workspace_dir, workspace_root_from_config};
use archon::ui::TuiApp;
use std::env;
use std::io::Read as _;
use tokio::sync::mpsc;
use tracing::{error, info, warn};

#[tokio::main]
async fn main() -> Result<()> {
    let mut cli_args = CliArgs::parse()?;

    let initial_cwd = env::current_dir()?;
    // Resolve relative image/plan paths against the original CWD before we chdir.
    if cli_args.scratch || cli_args.workspace.is_some() {
        for img in &mut cli_args.images {
            if !img.is_absolute() {
                *img = initial_cwd.join(&*img);
            }
        }
        if let Some(PlanSource::File(path)) = cli_args.plan.as_mut()
            && !path.is_absolute()
        {
            *path = initial_cwd.join(path.clone());
        }
    }
    let cwd = if cli_args.scratch {
        // Isolated scratch workspace under $TMPDIR (falls back to /tmp).
        let canon = resolve_scratch_dir()?;
        env::set_current_dir(&canon).with_context(|| {
            format!(
                "Failed to change working directory to '{}'",
                canon.display()
            )
        })?;
        eprintln!("Scratch workspace: {}", canon.display());
        canon
    } else if let Some(raw) = cli_args.workspace.as_deref() {
        let canon = canonicalize_workspace_dir(&raw.to_string_lossy())?;
        env::set_current_dir(&canon).with_context(|| {
            format!(
                "Failed to change working directory to '{}'",
                canon.display()
            )
        })?;
        canon
    } else {
        dunce::canonicalize(initial_cwd)?
    };
    let config_root = archon_config_root();
    let base_config_path = config_root.join("config.toml");
    let workspaces_path = workspaces_config_path();

    // Load .env from the working directory or ~/.config/archon before resolving
    // the active profile or reading config.
    load_dotenv(".env");
    load_dotenv(config_root.join(".env"));

    // Resolve an optional named config profile from `--profile` or `ARCHON_PROFILE`.
    // A profile is a config file layered on top of the base `config.toml`; omitting
    // it (or passing an empty `--profile ""`) uses the base config as the default profile.
    let profile_name = cli_args
        .profile
        .clone()
        .or_else(|| std::env::var("ARCHON_PROFILE").ok())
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

    if let Some(command) = cli_args.command.clone() {
        let (config, config_err) = Config::load_with_profile(
            &base_config_path,
            &workspaces_path,
            &cwd,
            profile_path.as_deref(),
        );
        if let Some(cfg_err) = config_err {
            eprintln!("{cfg_err}");
            std::process::exit(1);
        }
        let result = match command {
            archon::cli::ArchonCommand::Skill(group) => {
                archon::skills::check::handle_command(group.command, &config)
            }
            archon::cli::ArchonCommand::Send(send_cmd) => {
                let text = if send_cmd.text.is_empty() {
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf)?;
                    buf.trim().to_string()
                } else {
                    send_cmd.text.join(" ")
                };

                if text.is_empty() {
                    anyhow::bail!("No text provided. Pass text as arguments or pipe via stdin.");
                }

                let host = send_cmd.host.as_deref().unwrap_or(&config.ipc.host);
                let port = send_cmd.port.unwrap_or(config.ipc.port);
                let reply = archon::ipc::send_to_archon(&text, send_cmd.submit, host, port).await?;
                println!("{reply}");
                Ok(())
            }
        };
        if let Err(e) = result {
            eprintln!("{e}");
            std::process::exit(1);
        }
        std::process::exit(0);
    }

    // A scratch workspace is disposable and should never be registered in
    // workspaces.toml, so skip the interactive "add workspace" prompt for it.
    if !cli_args.scratch {
        match ensure_workspace_config(&workspaces_path, &cwd)? {
            WorkspaceEnsureOutcome::Configured => {}
            WorkspaceEnsureOutcome::Declined => {
                eprintln!("Exiting Archon.");
                std::process::exit(0);
            }
            WorkspaceEnsureOutcome::NoInteractiveTerminal => {
                std::process::exit(1);
            }
        }
    }

    if !cli_args.headless {
        let original_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic_info| {
            archon::ui::restore_terminal(&mut std::io::stdout(), true);
            original_hook(panic_info);
        }));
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
    if cli_args.scratch {
        // `--scratch` must win over any global `app.workspace`, otherwise tools
        // would sandbox to the configured project instead of the isolated scratch dir.
        config.workspace = Some(cwd.to_string_lossy().into_owned());
    }
    if cli_args.listen {
        config.ipc.enabled = true;
    }
    let registry_root = workspace_root_from_config(&config).unwrap_or_else(|_| cwd.clone());
    ProcessRegistry::global().init_root(registry_root)?;
    if let Some(ref allowed) = cli_args.allowed_tools {
        config.validate_allowed_tools(allowed)?;
        config.restrict_enabled_tools(allowed);
    }
    if cli_args.model.is_some() {
        config.set_cli_model_override();
    }
    // Resolve the log level: an explicit CLI flag wins; otherwise `RUST_LOG`/default is honored.
    let log_filter = match (cli_args.quiet, cli_args.verbose) {
        (true, _) => Some("error"),
        (false, 0) => None,
        (false, 1) => Some("debug"),
        _ => Some("trace"),
    };
    let guard = archon::logger::init(&config.app.history_dir, log_filter);
    if let Some(ref err) = config_err {
        warn!("{err}");
    } else {
        info!("Archon starting up. Config loaded successfully.");
    }
    if cli_args.listen && cli_args.headless {
        warn!("--listen has no effect in headless mode; ignoring.");
    }

    // Atomically bind the loopback IPC listener before provider preflight or
    // entering raw terminal mode. This eliminates TOCTOU races between checking
    // and binding and guarantees any bind/single-instance error is printed
    // cleanly to stderr.
    let ipc_listener = if config.ipc.enabled && !cli_args.headless {
        match archon::ipc::bind_listener(&config.ipc.host, config.ipc.port).await {
            Ok((listener, addr)) => {
                info!("IPC listener bound at {addr}");
                Some(listener)
            }
            Err(bind_err) => {
                let addr_in_use = bind_err
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<std::io::Error>())
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::AddrInUse);
                let display_addr = archon::ipc::format_host_port(&config.ipc.host, config.ipc.port);
                if addr_in_use
                    && let Some(pid) =
                        archon::ipc::probe_running(&config.ipc.host, config.ipc.port).await
                {
                    eprintln!(
                        "error: another Archon is already listening (PID {pid}) on {display_addr}."
                    );
                    eprintln!("       Stop it first, or start this instance without --listen.");
                } else {
                    eprintln!("error: {bind_err}");
                }
                drop(guard);
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let unresolved = config.unresolved_group_refs();
    if !unresolved.is_empty() {
        warn!(
            "Unresolvable tool group(s) in enabled_tools/core_tools: {}. ",
            unresolved.join(", "),
        );
        warn!("Define them under [tool_groups] in your config or remove the references.");
    }

    let unresolved_kb_tools = config.unresolved_knowledge_tools();
    if !unresolved_kb_tools.is_empty() {
        warn!(
            "Unknown or unsupported tool(s) under [knowledge.tools.*]: {}.",
            unresolved_kb_tools.join(", "),
        );
        warn!(
            "Check tool names in config.toml / workspaces.toml (note: `knowledge` and `load_tools` cannot self-bind)."
        );
    }

    let target_model = cli_args
        .model
        .clone()
        .unwrap_or_else(|| config.startup_model());
    let provider = config.provider_for(&target_model);

    info!(
        "Targeting model: {} (Provider: {:?})",
        target_model, provider
    );

    if let Err(e) = provider.run_preflight(&target_model, &config).await {
        error!("Preflight failed: {}", e);
        if let Some(cfg_err) = config_err {
            eprintln!("Warning: {cfg_err}");
        }
        eprintln!("{e}");
        drop(guard);
        std::process::exit(1);
    }

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();

    let mut engine = CoreEngine::new(target_model.clone(), config.clone(), ev_tx)?;
    engine.set_profile_path(profile_path.clone());
    if cli_args.no_save {
        engine.set_save_session(false);
    }
    if cli_args.headless {
        engine.set_allow_background_tasks(false);
    }
    let engine_handle = tokio::spawn(engine.run(cmd_rx));

    let res = if cli_args.headless {
        CliApp::new(cli_args, target_model, config, cmd_tx)
            .run(ev_rx)
            .await
    } else {
        TuiApp::new(target_model, config, cmd_tx)
            .with_ipc_listener(ipc_listener)
            .run(ev_rx)
            .await
    };
    let _ = engine_handle.await;
    drop(guard);

    if let Err(e) = res {
        eprintln!("{e}");
        std::process::exit(1);
    }
    std::process::exit(0);
}
