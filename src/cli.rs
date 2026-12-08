use crate::config::Config;
use crate::engine::{
    EngineCommand, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind, SkillState,
    TruncatedToolAction, TurnConfig,
};
use crate::skills;
use crate::ui::markdown::AnsiMarkdownRenderer;
use anyhow::{Result, bail};
use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs::File,
    io::{self, BufRead, BufReader, IsTerminal, Read, Write},
    path::PathBuf,
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc::{UnboundedReceiver, UnboundedSender},
    time::{self, MissedTickBehavior},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleCommand {
    Sync {
        global: bool,
    },
    List {
        global: bool,
    },
    Run {
        name: String,
        global: bool,
    },
    Logs {
        name: Option<String>,
        lines: usize,
        global: bool,
    },
    Clean {
        global: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillCommand {
    Check {
        name: Option<String>,
        dir: Option<PathBuf>,
        strict: bool,
    },
    List {
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Default)]
pub struct CliArgs {
    pub model: Option<String>,
    pub workspace: Option<PathBuf>,
    pub prompt: Option<String>,
    pub system_prompt: Option<String>,
    pub skill: Option<String>,
    pub skill_args: Vec<(String, String)>,
    pub session_id: Option<String>,
    pub images: Vec<PathBuf>,
    pub plan: Option<PlanSource>,
    pub allowed_tools: Option<Vec<String>>,
    pub no_tools: bool,
    pub no_save: bool,
    pub auto_approve_all: bool,
    pub show_thoughts: bool,
    pub no_markdown: bool,
    pub headless: bool,
    pub schedule_cmd: Option<ScheduleCommand>,
    pub skill_cmd: Option<SkillCommand>,
}

impl CliArgs {
    pub fn parse() -> Result<Self> {
        let raw_args: Vec<String> = env::args().skip(1).collect();
        let is_subcommand = raw_args
            .first()
            .is_some_and(|a| a == "schedule" || a == "skill");
        let piped_stdin = if !is_subcommand && !io::stdin().is_terminal() {
            let mut piped = String::new();
            io::stdin().read_to_string(&mut piped)?;
            Some(piped)
        } else {
            None
        };
        Self::parse_from(raw_args, piped_stdin.as_deref())
    }

    pub fn parse_from<I>(args: I, piped_stdin: Option<&str>) -> Result<Self>
    where
        I: IntoIterator<Item = String>,
    {
        let mut cli = Self::default();
        let mut args = args.into_iter().peekable();

        if args.peek().is_some_and(|a| a == "schedule") {
            args.next();
            cli.schedule_cmd = Some(Self::parse_schedule_args(args)?);
            return Ok(cli);
        }

        if args.peek().is_some_and(|a| a == "skill") {
            args.next();
            cli.skill_cmd = Some(Self::parse_skill_args(args)?);
            return Ok(cli);
        }

        let mut positional = Vec::new();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    Self::print_help();
                    std::process::exit(0);
                }
                "-m" | "--model" => {
                    cli.model = Some(Self::require_value(&mut args, arg)?);
                }
                "-w" | "--workspace" | "-C" => {
                    cli.workspace = Some(PathBuf::from(Self::require_value(&mut args, arg)?));
                }
                "-p" | "--prompt" => {
                    cli.prompt = Some(Self::require_value(&mut args, arg)?);
                    cli.headless = true;
                }
                "-s" | "--system" => {
                    cli.system_prompt = Some(Self::require_value(&mut args, arg)?);
                }
                "--skill" => {
                    cli.skill = Some(Self::require_value(&mut args, arg)?);
                }
                "--arg" => {
                    let raw = args.next().ok_or_else(|| {
                        anyhow::anyhow!("Missing value for {arg} (expected KEY=VALUE)")
                    })?;
                    let Some((k, v)) = raw.split_once('=') else {
                        bail!("Invalid {arg} value '{raw}': expected KEY=VALUE");
                    };
                    let key = k.trim();
                    if key.is_empty() {
                        bail!("Invalid {arg} value '{raw}': argument name cannot be empty");
                    }
                    cli.skill_args.push((key.to_string(), v.to_string()));
                }
                "--session" => {
                    cli.session_id = Some(Self::require_value(&mut args, arg)?);
                }
                "-i" | "--image" => {
                    cli.images
                        .push(PathBuf::from(Self::require_value(&mut args, arg)?));
                }
                "--plan" => {
                    let val = Self::require_value(&mut args, arg)?;
                    cli.plan = Some(if val.eq_ignore_ascii_case("clipboard") {
                        PlanSource::Clipboard
                    } else {
                        PlanSource::File(PathBuf::from(val))
                    });
                }
                "--allowed-tools" | "--tools" => {
                    let raw = Self::require_value(&mut args, arg.as_str())?;
                    let list = cli.allowed_tools.get_or_insert_with(Vec::new);
                    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let is_group_syntax =
                            item.strip_prefix('@').is_some_and(|g| !g.trim().is_empty());
                        if item != "*"
                            && !is_group_syntax
                            && !crate::tools::ALL_TOOL_NAMES.contains(&item)
                        {
                            bail!(
                                "Unknown tool '{item}' in {arg}. {}",
                                crate::tools::format_valid_tools_and_groups(&BTreeMap::new())
                            );
                        }
                        if !list.iter().any(|existing| existing == item) {
                            list.push(item.to_string());
                        }
                    }
                }
                "--no-tools" => cli.no_tools = true,
                "--no-save" | "--ephemeral" => cli.no_save = true,
                "-y" | "--yes" | "--auto-approve" => cli.auto_approve_all = true,
                "--thoughts" => cli.show_thoughts = true,
                "--no-markdown" => cli.no_markdown = true,
                _ if arg.starts_with('-') => bail!("Unknown flag: {arg}"),
                _ => positional.push(arg),
            }
        }

        let stdin_is_tty = piped_stdin.is_none();

        // Backwards compatibility: if a single positional arg is passed with interactive stdin,
        // treat it as a prompt if it contains spaces or starts with `@`, otherwise treat as `<model>`.
        if cli.prompt.is_none() && !positional.is_empty() {
            if cli.model.is_none() && positional.len() == 1 && stdin_is_tty {
                if positional[0].contains(char::is_whitespace) || positional[0].starts_with('@') {
                    cli.prompt = Some(positional.remove(0));
                    cli.headless = true;
                } else {
                    cli.model = Some(positional.remove(0));
                }
            } else {
                cli.prompt = Some(positional.join(" "));
                cli.headless = true;
            }
        }

        // Read piped stdin if available
        if let Some(piped) = piped_stdin.map(str::trim).filter(|s| !s.is_empty()) {
            cli.prompt = Some(match cli.prompt.take() {
                Some(existing) => format!("{existing}\n\n{piped}"),
                None => piped.to_string(),
            });
            cli.headless = true;
        }

        Ok(cli)
    }

    fn require_value<I, F>(args: &mut I, flag: F) -> Result<String>
    where
        I: Iterator<Item = String>,
        F: AsRef<str>,
    {
        args.next()
            .ok_or_else(|| anyhow::anyhow!("Missing value for {}", flag.as_ref()))
    }

    pub fn parse_schedule_args<I>(mut args: I) -> Result<ScheduleCommand>
    where
        I: Iterator<Item = String>,
    {
        let Some(sub) = args.next() else {
            Self::print_schedule_help();
            std::process::exit(0);
        };

        if matches!(sub.as_str(), "-h" | "--help") {
            Self::print_schedule_help();
            std::process::exit(0);
        }

        let mut global = false;
        let mut lines = 50usize;
        let mut positional = Vec::new();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    Self::print_schedule_help();
                    std::process::exit(0);
                }
                "-g" | "--global" => global = true,
                "-n" | "--lines" => {
                    let val = Self::require_value(&mut args, arg.as_str())?;
                    lines = val
                        .parse()
                        .map_err(|_| anyhow::anyhow!("Invalid line count for {arg}: {val}"))?;
                }
                _ if arg.starts_with('-') => bail!("Unknown schedule flag: {arg}"),
                _ => positional.push(arg),
            }
        }

        match sub.as_str() {
            "sync" | "list" | "clean" => {
                if let Some(extra) = positional.first() {
                    bail!("Unexpected argument '{extra}' for `archon schedule {sub}`.");
                }
                match sub.as_str() {
                    "sync" => Ok(ScheduleCommand::Sync { global }),
                    "list" => Ok(ScheduleCommand::List { global }),
                    _ => Ok(ScheduleCommand::Clean { global }),
                }
            }
            "run" => {
                if positional.len() != 1 {
                    bail!("Usage: archon schedule run <NAME> [--global]");
                }
                Ok(ScheduleCommand::Run {
                    name: positional.remove(0),
                    global,
                })
            }
            "logs" => {
                if positional.len() > 1 {
                    bail!("Usage: archon schedule logs [NAME] [-n LINES] [--global]");
                }
                Ok(ScheduleCommand::Logs {
                    name: positional.pop(),
                    lines,
                    global,
                })
            }
            other => bail!("Unknown schedule subcommand: '{other}'. Run `archon schedule --help`."),
        }
    }

    pub fn parse_skill_args<I>(mut args: I) -> Result<SkillCommand>
    where
        I: Iterator<Item = String>,
    {
        let Some(sub) = args.next() else {
            Self::print_skill_help();
            std::process::exit(0);
        };

        if matches!(sub.as_str(), "-h" | "--help") {
            Self::print_skill_help();
            std::process::exit(0);
        }

        let mut dir: Option<PathBuf> = None;
        let mut strict = false;
        let mut positional = Vec::new();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    Self::print_skill_help();
                    std::process::exit(0);
                }
                "-d" | "--dir" => {
                    let val = Self::require_value(&mut args, arg)?;
                    dir = Some(PathBuf::from(val));
                }
                "--strict" => strict = true,
                _ if arg.starts_with('-') => bail!("Unknown skill flag: {arg}"),
                _ => positional.push(arg),
            }
        }

        match sub.as_str() {
            "check" => {
                if positional.len() > 1 {
                    bail!("Usage: archon skill check [NAME] [--dir PATH] [--strict]");
                }
                Ok(SkillCommand::Check {
                    name: positional.pop(),
                    dir,
                    strict,
                })
            }
            "list" => {
                if strict {
                    bail!("`--strict` is only valid with `archon skill check`.");
                }
                if let Some(extra) = positional.first() {
                    bail!("Unexpected argument '{extra}' for `archon skill list`.");
                }
                Ok(SkillCommand::List { dir })
            }
            other => bail!("Unknown skill subcommand: '{other}'. Run `archon skill --help`."),
        }
    }

    pub fn print_skill_help() {
        println!(
            "Usage: archon skill <COMMAND> [OPTIONS]\n\n\
             Commands:\n  \
               check [NAME]            Validate SKILL.md frontmatter, extends, tools, hook schemas, and args\n  \
               list                    List loaded skills with inheritance, typed args, tools, and hooks\n\n\
             Options:\n  \
               -d, --dir <PATH>        Validate or list skills from a specific directory\n  \
               --strict                Treat warnings as errors during `check`\n  \
               -h, --help              Print help"
        );
    }

    pub fn print_schedule_help() {
        println!(
            "Usage: archon schedule <COMMAND> [OPTIONS]\n\n\
             Commands:\n  \
               sync                    Generate and sync systemd user units from config.toml / workspaces.toml\n  \
               list                    List configured schedules and active systemd timers\n  \
               run <NAME>              Trigger a scheduled service immediately\n  \
               logs [NAME]             Show journalctl logs for a schedule (or all in scope)\n  \
               clean                   Disable and remove all managed units for this scope\n\n\
             Options:\n  \
               -g, --global            Operate on global ~/.config/archon/config.toml schedules\n  \
               -n, --lines <N>         Number of log lines for `logs` (default: 50)\n  \
               -h, --help              Print help"
        );
    }

    pub fn print_help() {
        println!(
            "Usage: archon [OPTIONS] [MODEL]\n       archon schedule <sync|list|run|logs|clean> [OPTIONS]\n       archon skill <check|list> [OPTIONS]\n\n\
             Options:\n  \
               -w, --workspace <PATH>  Run in a specific workspace directory (alias: -C)\n  \
               -p, --prompt <TEXT>     Run in headless CLI mode with the given prompt\n  \
               -m, --model <MODEL>     Model name to use\n  \
               -s, --system <PROMPT>   Custom base system prompt\n  \
               --skill <NAME>          Activate a skill for the turn\n  \
               --arg <KEY=VALUE>       Pass a typed skill argument (repeatable)\n  \
               --session <ID>          Resume an existing session ID\n  \
               -i, --image <PATH>      Attach an image file (repeatable)\n  \
               --plan <PATH|clipboard> Import a Markdown plan (file path or `clipboard`) into the session before the prompt\n  \
               -y, --yes               Auto-approve all tool executions in headless mode\n  \
               --allowed-tools <LIST>  Restrict enabled tools (names or @groups, comma-separated)\n  \
               --no-tools              Disable tool calls\n  \
               --no-save               Do not persist the session to archon.db\n  \
               --thoughts              Stream model thinking to stderr\n  \
               --no-markdown           Disable pretty Markdown rendering in headless mode (print raw text)\n  \
               -h, --help              Print help"
        );
    }
}

pub struct CliApp {
    args: CliArgs,
    model: String,
    config: Config,
    cmd_tx: UnboundedSender<EngineCommand>,
}

impl CliApp {
    pub fn new(
        args: CliArgs,
        model: String,
        config: Config,
        cmd_tx: UnboundedSender<EngineCommand>,
    ) -> Self {
        Self {
            args,
            model,
            config,
            cmd_tx,
        }
    }

    pub async fn run(mut self, mut ev_rx: UnboundedReceiver<EngineEvent>) -> Result<()> {
        let raw_prompt = self
            .args
            .prompt
            .take()
            .filter(|p| !p.trim().is_empty())
            .ok_or_else(|| anyhow::anyhow!("No prompt provided for headless CLI mode"))?;

        let enable_tools = !self.args.no_tools;
        let mut turn = TurnConfig {
            system_prompt: self.args.system_prompt.clone().unwrap_or_default(),
            num_ctx: self.config.context_for_model(&self.model),
            enable_tools,
            skill: SkillState::default(),
        };

        // Resolve explicit `--skill` or leading `@skill` in the prompt.
        // A workflow trigger takes precedence over a same-named skill.
        let mut workflow: Option<(String, String)> = None;
        let prompt = if let Some(ref explicit_skill) = self.args.skill {
            skills::activate_skill_for_turn(
                explicit_skill,
                &raw_prompt,
                &self.args.skill_args,
                &mut turn,
                &self.config,
            )
            .map_err(|e| anyhow::anyhow!(e))?
        } else if let Some((cmd_token, args_str)) = skills::parse_at_command(&raw_prompt) {
            self.config.workflows =
                crate::workflows::discover_workflows(&self.config.app.workflows_dir);
            if let Some(wf) = crate::workflows::find_workflow(&self.config, cmd_token) {
                workflow = Some((wf.name.clone(), args_str.to_string()));
                raw_prompt
            } else {
                let p = skills::activate_skill_for_turn(
                    cmd_token,
                    args_str,
                    &self.args.skill_args,
                    &mut turn,
                    &self.config,
                )
                .map_err(|e| anyhow::anyhow!(e))?;
                if args_str.is_empty() && self.args.skill_args.is_empty() {
                    raw_prompt.trim().to_string()
                } else {
                    p
                }
            }
        } else {
            if !self.args.skill_args.is_empty() {
                bail!("`--arg` requires `--skill <NAME>` or a leading `@skill` in the prompt.");
            }
            raw_prompt
        };

        let mut stdout = io::stdout();
        let mut stderr = io::stderr();
        let use_ansi = stderr.is_terminal();
        let workspace_label = format_workspace_label(&self.config);
        let resumed = self.args.session_id.is_some();
        let mut active_model = self.model.clone();
        let mut printed_session: Option<(String, String)> = None;
        let mut deferred_plan: Option<(PlanUpdateKind, Vec<PlanTaskItem>)> = None;

        // 1. Load existing session if requested
        if let Some(ref session_id) = self.args.session_id {
            self.cmd_tx
                .send(EngineCommand::LoadSession(session_id.clone()))?;
            let mut loaded_plan: Option<(PlanUpdateKind, Vec<PlanTaskItem>)> = None;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::ModelConfigUpdated { model, .. } => {
                        active_model = model;
                    }
                    EngineEvent::PlanUpdated { kind, tasks } => {
                        loaded_plan = Some((kind, tasks));
                    }
                    EngineEvent::ChatUpdated {
                        session_id,
                        session_title,
                        is_fork,
                        is_pinned,
                        ..
                    } => {
                        print_session_banner(
                            &mut stderr,
                            &SessionBanner {
                                session_id: &session_id,
                                session_title: &session_title,
                                model: &active_model,
                                workspace: workspace_label.as_deref(),
                                resumed,
                                is_fork,
                                is_pinned,
                                no_save: self.args.no_save,
                            },
                            use_ansi,
                        );
                        printed_session = Some((session_id, session_title));
                        if let Some((kind, tasks)) = loaded_plan.take() {
                            print_plan_update(&mut stderr, &kind, &tasks, use_ansi);
                        }
                        break;
                    }
                    EngineEvent::Error(e) => bail!("{e}"),
                    _ => {}
                }
            }
        }

        // 2. Stage any attached images before sending the prompt
        for img_path in &self.args.images {
            self.cmd_tx
                .send(EngineCommand::ImportFile(img_path.clone()))?;
            while let Some(ev) = ev_rx.recv().await {
                if matches!(ev, EngineEvent::AttachmentsUpdated(_)) {
                    break;
                }
            }
        }

        // 2b. Import a Markdown plan (file or clipboard) if requested so the <plan>
        //     block is present for the first turn, matching a model `plan` add.
        if let Some(ref source) = self.args.plan {
            self.cmd_tx.send(EngineCommand::ImportPlan {
                source: source.clone(),
                replace: false,
            })?;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::PlanUpdated { kind, tasks } => {
                        if printed_session.is_some() {
                            print_plan_update(&mut stderr, &kind, &tasks, use_ansi);
                        } else {
                            deferred_plan = Some((kind, tasks));
                        }
                    }
                    EngineEvent::ChatUpdated { .. } => break,
                    EngineEvent::Error(e) => bail!("{e}"),
                    _ => {}
                }
            }
        }

        // 3. Dispatch the user prompt (or a workflow run)
        if let Some((name, args)) = workflow {
            self.cmd_tx.send(EngineCommand::RunWorkflow {
                name,
                args,
                turn: turn.clone(),
            })?;
        } else {
            self.cmd_tx.send(EngineCommand::SendPrompt {
                prompt,
                turn: turn.clone(),
            })?;
        }

        let mut status = CliStatus::new(use_ansi);
        let mut printed_thoughts = false;
        let mut printed_text = false;

        // Render streamed Markdown the same way the TUI does when stdout is an
        // interactive terminal (and the user hasn't opted out). Piped output
        // stays raw so scripts can still consume the source text.
        let markdown_enabled = io::stdout().is_terminal() && !self.args.no_markdown;
        let ansi_colors = env::var_os("NO_COLOR").is_none();
        let mut renderer: Option<AnsiMarkdownRenderer> = if markdown_enabled {
            let width = crossterm::terminal::size()
                .map(|(w, _)| w as usize)
                .unwrap_or(80);
            Some(AnsiMarkdownRenderer::new(width, ansi_colors))
        } else {
            None
        };
        let mut streaming_text = String::new();

        let close_thoughts = |err: &mut io::Stderr, flag: &mut bool| {
            if *flag {
                let _ = writeln!(err, "\x1b[0m");
                *flag = false;
            }
        };

        let mut tick_interval = time::interval(Duration::from_millis(100));
        tick_interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

        // 4. Process engine events until the final StreamDone (with no pending tool calls)
        loop {
            let ev = tokio::select! {
                biased;
                maybe_ev = ev_rx.recv() => {
                    let Some(ev) = maybe_ev else {
                        status.clear(&mut stderr);
                        close_thoughts(&mut stderr, &mut printed_thoughts);
                        finalize_text_out(
                            &mut stdout,
                            &mut renderer,
                            &mut streaming_text,
                            &mut printed_text,
                        );
                        break;
                    };
                    ev
                }
                _ = tick_interval.tick(), if status.is_tty_active() => {
                    status.tick(&mut stderr);
                    continue;
                }
            };

            match ev {
                EngineEvent::StreamStarted => {
                    status.start_waiting(&mut stderr);
                }
                EngineEvent::StreamThoughtChunk(chunk) => {
                    if self.args.show_thoughts {
                        status.clear(&mut stderr);
                        if !printed_thoughts {
                            let _ = write!(stderr, "\x1b[2m[thinking] ");
                            printed_thoughts = true;
                        }
                        let _ = write!(stderr, "{chunk}");
                        let _ = stderr.flush();
                    } else {
                        status.enter_thinking(&mut stderr);
                    }
                }
                EngineEvent::StreamChunk(chunk) => {
                    if !chunk.is_empty() {
                        status.clear(&mut stderr);
                        close_thoughts(&mut stderr, &mut printed_thoughts);
                        if let Some(r) = renderer.as_mut() {
                            streaming_text.push_str(&chunk);
                            let delta = r.feed(&streaming_text);
                            if !delta.is_empty() {
                                let _ = stdout.write_all(delta.as_bytes());
                                let _ = stdout.flush();
                                printed_text = true;
                            }
                        } else {
                            let _ = write!(stdout, "{chunk}");
                            let _ = stdout.flush();
                            printed_text = true;
                        }
                    }
                }
                EngineEvent::ToolStarted {
                    summary,
                    label,
                    index: _,
                    total: _,
                } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    let label_suffix = label
                        .as_deref()
                        .map(|l| format!(" {l}"))
                        .unwrap_or_default();
                    let _ = writeln!(stderr, "\x1b[33m⚙ {summary}{label_suffix}\x1b[0m");
                    // In non-TTY mode the `⚙ ...` line above already serves as the
                    // single static status line for the running tool.
                    status.start_tool(&summary, &mut stderr);
                }
                EngineEvent::ToolCompleted
                | EngineEvent::ToolExecFinished(..)
                | EngineEvent::HookCompleted { .. }
                | EngineEvent::HooksFinished { .. }
                | EngineEvent::ToolCondensed(_)
                | EngineEvent::ChatCompacted { .. } => {
                    status.clear(&mut stderr);
                }
                EngineEvent::ToolApprovalRequested {
                    formatted_preview,
                    index,
                    total,
                } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);

                    let is_ask_user = formatted_preview.starts_with("Tool: ask_user");
                    if self.args.auto_approve_all || self.config.app.auto_approve_all {
                        if is_ask_user {
                            let _ = writeln!(
                                stderr,
                                "\x1b[33m⚠ Non-interactive auto-approve mode: skipping ask_user prompt ({index}/{total})\x1b[0m"
                            );
                        } else {
                            let _ = writeln!(
                                stderr,
                                "\x1b[32m✓ Auto-approved tool ({index}/{total})\x1b[0m"
                            );
                        }
                        self.cmd_tx.send(EngineCommand::ResolveTool {
                            approved: true,
                            always_approve: !is_ask_user,
                            feedback: String::new(),
                            turn: turn.clone(),
                        })?;
                    } else if is_ask_user {
                        match prompt_ask_user_tty(formatted_preview, index, total).await {
                            TtyApprovalDecision::CancelAll => {
                                let _ = writeln!(stderr, "\x1b[31m✗ Cancelled.\x1b[0m");
                                self.cmd_tx.send(EngineCommand::CancelStream)?;
                                break;
                            }
                            TtyApprovalDecision::Resolve {
                                approved,
                                always_approve,
                                feedback,
                            } => {
                                self.cmd_tx.send(EngineCommand::ResolveTool {
                                    approved,
                                    always_approve,
                                    feedback,
                                    turn: turn.clone(),
                                })?;
                            }
                        }
                    } else {
                        match prompt_tool_approval_tty(formatted_preview, index, total).await {
                            TtyApprovalDecision::CancelAll => {
                                let _ =
                                    writeln!(stderr, "\x1b[31m✗ Cancelled tool execution.\x1b[0m");
                                self.cmd_tx.send(EngineCommand::CancelStream)?;
                                break;
                            }
                            TtyApprovalDecision::Resolve {
                                approved,
                                always_approve,
                                feedback,
                            } => {
                                self.cmd_tx.send(EngineCommand::ResolveTool {
                                    approved,
                                    always_approve,
                                    feedback,
                                    turn: turn.clone(),
                                })?;
                            }
                        }
                    }
                }
                EngineEvent::TruncatedToolResolutionRequested {
                    summary,
                    raw_bytes,
                    max_size,
                    ..
                } => {
                    status.clear(&mut stderr);
                    let _ = writeln!(
                        stderr,
                        "\x1b[33m⚠ Output from '{summary}' ({raw_bytes} B) exceeded {max_size} B; proceeding with truncated output.\x1b[0m"
                    );
                    self.cmd_tx.send(EngineCommand::ResolveTruncatedTool {
                        action: TruncatedToolAction::ProceedTruncated,
                        guide_prompt: String::new(),
                        turn: turn.clone(),
                    })?;
                }
                EngineEvent::StreamDone { tool_calls, .. } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    // If the model requested tool calls, CoreEngine will automatically
                    // process them and start the next model turn. Only exit when done.
                    if tool_calls.is_empty() {
                        break;
                    }
                }
                EngineEvent::StreamError(err) | EngineEvent::Error(err) => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    bail!("{err}");
                }
                EngineEvent::ModelConfigUpdated { model, .. } => {
                    active_model = model;
                }
                EngineEvent::ChatUpdated {
                    session_id,
                    session_title,
                    is_fork,
                    is_pinned,
                    ..
                } => {
                    let needs_banner = printed_session
                        .as_ref()
                        .is_none_or(|(prev_id, _)| prev_id != &session_id);
                    if needs_banner {
                        status.clear(&mut stderr);
                        close_thoughts(&mut stderr, &mut printed_thoughts);
                        finalize_text_out(
                            &mut stdout,
                            &mut renderer,
                            &mut streaming_text,
                            &mut printed_text,
                        );
                        print_session_banner(
                            &mut stderr,
                            &SessionBanner {
                                session_id: &session_id,
                                session_title: &session_title,
                                model: &active_model,
                                workspace: workspace_label.as_deref(),
                                resumed,
                                is_fork,
                                is_pinned,
                                no_save: self.args.no_save,
                            },
                            use_ansi,
                        );
                        printed_session = Some((session_id, session_title));
                        if let Some((kind, tasks)) = deferred_plan.take() {
                            print_plan_update(&mut stderr, &kind, &tasks, use_ansi);
                        }
                    } else if let Some((prev_id, prev_title)) = printed_session.as_mut()
                        && prev_title != &session_title
                    {
                        status.clear(&mut stderr);
                        close_thoughts(&mut stderr, &mut printed_thoughts);
                        finalize_text_out(
                            &mut stdout,
                            &mut renderer,
                            &mut streaming_text,
                            &mut printed_text,
                        );
                        let rendered = format_session_renamed(prev_id, &session_title, use_ansi);
                        let _ = writeln!(stderr, "{rendered}");
                        let _ = stderr.flush();
                        *prev_title = session_title;
                    }
                }
                EngineEvent::PlanUpdated { kind, tasks } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    print_plan_update(&mut stderr, &kind, &tasks, use_ansi);
                }
                EngineEvent::WorkflowStep {
                    name,
                    label,
                    skill: _,
                    index,
                    total,
                    iteration,
                } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    let banner = crate::workflows::format_step_banner(
                        &name, &label, index, total, iteration,
                    );
                    let _ = writeln!(stderr, "\x1b[36m{banner}\x1b[0m");
                }
                EngineEvent::WorkflowCompleted { name, iterations } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    let banner = crate::workflows::format_completed_banner(&name, iterations);
                    let _ = writeln!(stderr, "\x1b[32m{banner}\x1b[0m");
                    break;
                }
                EngineEvent::WorkflowFailed { name, reason } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    bail!("workflow `{name}` failed: {reason}");
                }
                _ => {}
            }
        }

        // Dropping `self` drops `cmd_tx`, signaling `CoreEngine::run` to flush SQLite saves and exit.
        Ok(())
    }
}

struct SessionBanner<'a> {
    session_id: &'a str,
    session_title: &'a str,
    model: &'a str,
    workspace: Option<&'a str>,
    resumed: bool,
    is_fork: bool,
    is_pinned: bool,
    no_save: bool,
}

fn format_workspace_label(config: &Config) -> Option<String> {
    let raw_path = config
        .workspace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::config::expand_tilde)
        .or_else(|| env::current_dir().ok());
    let path_str = raw_path.map(|p| crate::config::format_tilde_path(&p));
    let name = config
        .workspace_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (name, path_str) {
        (Some(n), Some(p)) if n != p => Some(format!("{n} ({p})")),
        (Some(n), _) => Some(n.to_string()),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    }
}

fn format_session_banner(b: &SessionBanner<'_>, ansi: bool) -> String {
    let (cyan, dim, bold, yellow, reset) = if ansi {
        ("\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[33m", "\x1b[0m")
    } else {
        ("", "", "", "", "")
    };

    let display_title = crate::session::strip_fork_prefix(b.session_title);

    let mut tags = Vec::new();
    if b.resumed {
        tags.push("resumed");
    }
    if b.is_fork {
        tags.push("fork");
    }
    if b.is_pinned {
        tags.push("pinned");
    }
    if b.no_save {
        tags.push("unsaved");
    }
    let tag_suffix = if tags.is_empty() {
        String::new()
    } else {
        format!(" {yellow}[{}]{reset}", tags.join(", "))
    };

    let mut meta_parts = vec![format!("model: {}", b.model)];
    if let Some(ws) = b.workspace {
        meta_parts.push(format!("workspace: {ws}"));
    }
    if b.no_save {
        meta_parts.push("--no-save (not persisted)".to_string());
    } else {
        meta_parts.push(format!("resume: archon --session {}", b.session_id));
    }

    format!(
        "{cyan}💬 Session:{reset} {bold}{}{reset} — \"{display_title}\"{tag_suffix}\n   {dim}{}{reset}",
        b.session_id,
        meta_parts.join(" · ")
    )
}

fn format_session_renamed(session_id: &str, new_title: &str, ansi: bool) -> String {
    let display_title = crate::session::strip_fork_prefix(new_title);
    if ansi {
        format!(
            "\x1b[36m💬 Session renamed:\x1b[0m \"{display_title}\" \x1b[2m({session_id})\x1b[0m"
        )
    } else {
        format!("💬 Session renamed: \"{display_title}\" ({session_id})")
    }
}

fn print_session_banner(err: &mut impl Write, banner: &SessionBanner<'_>, ansi: bool) {
    let rendered = format_session_banner(banner, ansi);
    let _ = writeln!(err, "{rendered}");
    let _ = err.flush();
}

fn print_plan_update(
    err: &mut impl Write,
    kind: &PlanUpdateKind,
    tasks: &[PlanTaskItem],
    ansi: bool,
) {
    let rendered = format_plan_update(kind, tasks, ansi);
    let _ = writeln!(err, "{rendered}");
    let _ = err.flush();
}

/// Flush any pending Markdown-rendered tail to stdout, ensure a separating
/// newline if text was printed this turn, and reset the per-turn buffers.
fn finalize_text_out(
    out: &mut io::Stdout,
    renderer: &mut Option<AnsiMarkdownRenderer>,
    buf: &mut String,
    printed: &mut bool,
) {
    if let Some(r) = renderer.as_mut() {
        let tail = r.finish();
        if !tail.is_empty() {
            let _ = out.write_all(tail.as_bytes());
            *printed = true;
        }
    }
    if *printed {
        let _ = writeln!(out);
        let _ = out.flush();
        *printed = false;
    }
    buf.clear();
}

fn push_task_notes(out: &mut String, notes: &str, ansi: bool) {
    let trimmed = notes.trim();
    if trimmed.is_empty() {
        return;
    }
    for line in trimmed.lines() {
        if ansi {
            let _ = writeln!(out, "      \x1b[2m{}\x1b[0m", line.trim_end());
        } else {
            let _ = writeln!(out, "      {}", line.trim_end());
        }
    }
}

fn format_plan_update(kind: &PlanUpdateKind, tasks: &[PlanTaskItem], ansi: bool) -> String {
    let (cyan, green, yellow, red, dim, bold, reset) = if ansi {
        (
            "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[2m", "\x1b[1m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let total = tasks.len();

    let render_full_queue = |out: &mut String, show_notes: bool| {
        for (idx, t) in tasks.iter().enumerate() {
            if idx == 0 {
                let _ = writeln!(
                    out,
                    "  {cyan}{bold}▸ #{}{reset} {bold}{}{reset}",
                    t.id, t.title
                );
            } else {
                let _ = writeln!(out, "    #{} {}", t.id, t.title);
            }
            if show_notes {
                push_task_notes(out, &t.notes, ansi);
            }
        }
    };

    match kind {
        PlanUpdateKind::Imported {
            source,
            replaced,
            imported_count,
        } => {
            let replace_note = if *replaced {
                " (replaced existing)"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "{cyan}📋 Imported {imported_count} task(s) from {source}{replace_note} ({total} total):{reset}"
            );
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Loaded => {
            let _ = writeln!(out, "{cyan}📋 Resumed session plan ({total} total):{reset}");
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Seeded => {
            let _ = writeln!(
                out,
                "{cyan}📋 Seeded workflow plan gate ({total} total):{reset}"
            );
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Listed => {
            if tasks.is_empty() {
                let _ = writeln!(out, "{dim}📋 Plan (0 tasks){reset}");
            } else {
                let _ = writeln!(out, "{cyan}📋 Plan ({total} total):{reset}");
                render_full_queue(&mut out, true);
            }
        }
        PlanUpdateKind::Added { ids } => {
            let id_list = if ids.is_empty() {
                "tasks".to_string()
            } else {
                ids.iter()
                    .map(|id| format!("#{id}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                out,
                "{green}📋 Plan: Added {id_list} ({total} total):{reset}"
            );
            for (idx, t) in tasks.iter().enumerate() {
                let is_added = ids.contains(&t.id);
                if is_added {
                    let _ = writeln!(out, "  {green}+ #{} {}{reset}", t.id, t.title);
                    push_task_notes(&mut out, &t.notes, ansi);
                } else if idx == 0 {
                    let _ = writeln!(
                        out,
                        "  {cyan}{bold}▸ #{}{reset} {bold}{}{reset}",
                        t.id, t.title
                    );
                } else {
                    let _ = writeln!(out, "    #{} {}", t.id, t.title);
                }
            }
        }
        PlanUpdateKind::Updated { id } => {
            let _ = writeln!(
                out,
                "{yellow}📋 Plan: Updated #{id} ({total} total):{reset}"
            );
            for (idx, t) in tasks.iter().enumerate() {
                if t.id == *id {
                    let _ = writeln!(out, "  {yellow}~ #{} {}{reset}", t.id, t.title);
                    push_task_notes(&mut out, &t.notes, ansi);
                } else if idx == 0 {
                    let _ = writeln!(
                        out,
                        "  {cyan}{bold}▸ #{}{reset} {bold}{}{reset}",
                        t.id, t.title
                    );
                } else {
                    let _ = writeln!(out, "    #{} {}", t.id, t.title);
                }
            }
        }
        PlanUpdateKind::Removed { id, title } => {
            let what = if title.is_empty() {
                format!("#{id}")
            } else {
                format!("#{id} (\"{title}\")")
            };
            if tasks.is_empty() {
                let _ = writeln!(
                    out,
                    "{green}📋 Plan: Removed {what} — plan complete (0 remaining){reset}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{yellow}📋 Plan: Removed {what} ({total} remaining):{reset}"
                );
                render_full_queue(&mut out, false);
            }
        }
        PlanUpdateKind::Cleared { removed } => {
            let count = removed.len();
            if tasks.is_empty() {
                let _ = writeln!(
                    out,
                    "{yellow}📋 Plan: Cleared {count} task(s) (0 remaining){reset}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{yellow}📋 Plan: Cleared {count} task(s) ({total} remaining):{reset}"
                );
            }
            for (id, title) in removed {
                let _ = writeln!(out, "  {red}- #{id} {title}{reset}");
            }
            if !tasks.is_empty() {
                render_full_queue(&mut out, false);
            }
        }
    }

    out.trim_end().to_string()
}

enum TtyApprovalDecision {
    Resolve {
        approved: bool,
        always_approve: bool,
        feedback: String,
    },
    CancelAll,
}

async fn prompt_ask_user_tty(
    formatted_preview: String,
    index: usize,
    total: usize,
) -> TtyApprovalDecision {
    tokio::task::spawn_blocking(move || {
        let mut stderr = io::stderr();
        let _ = writeln!(
            stderr,
            "\n\x1b[36;1m? Input Requested ({index}/{total}):\x1b[0m\n{formatted_preview}\n"
        );

        let Ok(tty) = File::open("/dev/tty") else {
            let _ = writeln!(
                stderr,
                "\x1b[33mNo controlling terminal (/dev/tty) available; proceeding without user input.\x1b[0m"
            );
            return TtyApprovalDecision::Resolve {
                approved: true,
                always_approve: false,
                feedback: String::new(),
            };
        };

        let _ = write!(
            stderr,
            "\x1b[36mYour answer (Enter for default, or `/cancel` to abort): \x1b[0m"
        );
        let _ = stderr.flush();

        let mut reader = BufReader::new(tty);
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return TtyApprovalDecision::Resolve {
                approved: false,
                always_approve: false,
                feedback: String::new(),
            };
        }

        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("/cancel") {
            return TtyApprovalDecision::CancelAll;
        }

        TtyApprovalDecision::Resolve {
            approved: true,
            always_approve: false,
            feedback: trimmed.to_string(),
        }
    })
    .await
    .unwrap_or(TtyApprovalDecision::Resolve {
        approved: false,
        always_approve: false,
        feedback: String::new(),
    })
}

async fn prompt_tool_approval_tty(
    formatted_preview: String,
    index: usize,
    total: usize,
) -> TtyApprovalDecision {
    tokio::task::spawn_blocking(move || {
        let mut stderr = io::stderr();
        let _ = writeln!(
            stderr,
            "\n\x1b[33;1m⚠ Tool Execution Approval Required ({index}/{total}):\x1b[0m\n{formatted_preview}\n"
        );

        let Ok(tty) = File::open("/dev/tty") else {
            let _ = writeln!(
                stderr,
                "\x1b[31mNo controlling terminal (/dev/tty) available; declining tool call.\x1b[0m"
            );
            return TtyApprovalDecision::Resolve {
                approved: false,
                always_approve: false,
                feedback: String::new(),
            };
        };

        let _ = write!(
            stderr,
            "\x1b[33mApprove? [Y]es / [a]lways / [n]o / [c]ancel (optional `: <feedback>`): \x1b[0m"
        );
        let _ = stderr.flush();

        let mut reader = BufReader::new(tty);
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return TtyApprovalDecision::Resolve {
                approved: false,
                always_approve: false,
                feedback: String::new(),
            };
        }

        let trimmed = line.trim();
        let (choice, feedback) = match trimmed.split_once(':') {
            Some((c, fb)) => (c.trim().to_ascii_lowercase(), fb.trim().to_string()),
            None => (trimmed.to_ascii_lowercase(), String::new()),
        };

        match choice.as_str() {
            "" | "y" | "yes" => TtyApprovalDecision::Resolve {
                approved: true,
                always_approve: false,
                feedback,
            },
            "a" | "always" => TtyApprovalDecision::Resolve {
                approved: true,
                always_approve: true,
                feedback,
            },
            "c" | "cancel" => TtyApprovalDecision::CancelAll,
            _ => TtyApprovalDecision::Resolve {
                approved: false,
                always_approve: false,
                feedback,
            },
        }
    })
    .await
    .unwrap_or(TtyApprovalDecision::Resolve {
        approved: false,
        always_approve: false,
        feedback: String::new(),
    })
}

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const TOOL_SPINNER_LABEL_MAX_CHARS: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq)]
enum StatusPhase {
    WaitingForModel,
    Thinking,
    RunningTool(String),
}

struct CliStatus {
    is_tty: bool,
    phase: Option<StatusPhase>,
    started_at: Instant,
    tick_idx: usize,
    line_drawn: bool,
}

impl CliStatus {
    fn new(is_tty: bool) -> Self {
        Self {
            is_tty,
            phase: None,
            started_at: Instant::now(),
            tick_idx: 0,
            line_drawn: false,
        }
    }

    fn is_tty_active(&self) -> bool {
        self.is_tty && self.phase.is_some()
    }

    fn start_waiting(&mut self, err: &mut impl Write) {
        if matches!(self.phase, Some(StatusPhase::WaitingForModel)) {
            return;
        }
        self.phase = Some(StatusPhase::WaitingForModel);
        self.started_at = Instant::now();
        self.tick_idx = 0;
        if self.is_tty {
            self.render_tty_line(err);
        } else {
            let _ = writeln!(err, "Waiting for model...");
            let _ = err.flush();
        }
    }

    fn enter_thinking(&mut self, err: &mut impl Write) {
        if matches!(self.phase, Some(StatusPhase::Thinking)) {
            return;
        }
        if !matches!(self.phase, Some(StatusPhase::WaitingForModel)) {
            self.started_at = Instant::now();
            self.tick_idx = 0;
        }
        self.phase = Some(StatusPhase::Thinking);
        if self.is_tty {
            self.render_tty_line(err);
        } else {
            let _ = writeln!(err, "Thinking...");
            let _ = err.flush();
        }
    }

    fn start_tool(&mut self, summary: &str, err: &mut impl Write) {
        let label = truncate_status_label(summary, TOOL_SPINNER_LABEL_MAX_CHARS);
        self.phase = Some(StatusPhase::RunningTool(label));
        self.started_at = Instant::now();
        self.tick_idx = 0;
        if self.is_tty {
            self.render_tty_line(err);
        }
    }

    fn tick(&mut self, err: &mut impl Write) {
        if !self.is_tty_active() {
            return;
        }
        self.tick_idx = (self.tick_idx + 1) % SPINNER_FRAMES.len();
        self.render_tty_line(err);
    }

    fn clear(&mut self, err: &mut impl Write) {
        self.phase = None;
        if self.line_drawn {
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
            self.line_drawn = false;
        }
    }

    fn render_tty_line(&mut self, err: &mut impl Write) {
        let Some(ref phase) = self.phase else {
            return;
        };
        let frame = SPINNER_FRAMES[self.tick_idx % SPINNER_FRAMES.len()];
        let elapsed = format_elapsed(self.started_at.elapsed());
        let label = match phase {
            StatusPhase::WaitingForModel => format!("Waiting for model... ({elapsed})"),
            StatusPhase::Thinking => format!("Thinking... ({elapsed})"),
            StatusPhase::RunningTool(tool) => format!("Running {tool}... ({elapsed})"),
        };
        let _ = write!(err, "\r\x1b[2K\x1b[2m{frame} {label}\x1b[0m");
        let _ = err.flush();
        self.line_drawn = true;
    }
}

fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let total = elapsed.as_secs();
        format!("{}m{:02}s", total / 60, total % 60)
    }
}

fn truncate_status_label(raw: &str, max_chars: usize) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = collapsed.chars().count();
    if count <= max_chars {
        collapsed
    } else {
        let keep = max_chars.saturating_sub(1);
        let mut out: String = collapsed.chars().take(keep).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_elapsed_sub_minute_and_minute_plus() {
        assert_eq!(format_elapsed(Duration::from_millis(0)), "0.0s");
        assert_eq!(format_elapsed(Duration::from_millis(1250)), "1.2s");
        assert_eq!(format_elapsed(Duration::from_secs(65)), "1m05s");
        assert_eq!(format_elapsed(Duration::from_secs(130)), "2m10s");
    }

    #[test]
    fn truncate_status_label_collapses_whitespace_and_truncates() {
        assert_eq!(
            truncate_status_label("read_file(\"src/cli.rs\")", 40),
            "read_file(\"src/cli.rs\")"
        );
        assert_eq!(
            truncate_status_label("line1\n\tline2   line3", 40),
            "line1 line2 line3"
        );
        let long = "a_very_long_tool_signature_that_exceeds_limit";
        let truncated = truncate_status_label(long, 12);
        assert_eq!(truncated.chars().count(), 12);
        assert!(truncated.ends_with('…'));
    }

    #[test]
    fn cli_status_tty_animates_and_clears() {
        let mut buf = Vec::new();
        let mut status = CliStatus::new(true);
        assert!(!status.is_tty_active());

        status.start_waiting(&mut buf);
        assert!(status.is_tty_active());
        let first = String::from_utf8(std::mem::take(&mut buf)).unwrap();
        assert!(first.contains("⠋ Waiting for model..."));

        status.tick(&mut buf);
        let tick = String::from_utf8(std::mem::take(&mut buf)).unwrap();
        assert!(tick.contains("⠙ Waiting for model..."));

        status.enter_thinking(&mut buf);
        let thinking = String::from_utf8(std::mem::take(&mut buf)).unwrap();
        assert!(thinking.contains("Thinking..."));

        status.clear(&mut buf);
        assert!(!status.is_tty_active());
        let cleared = String::from_utf8(std::mem::take(&mut buf)).unwrap();
        assert_eq!(cleared, "\r\x1b[2K");

        status.start_tool("cargo(action=\"test\")", &mut buf);
        assert!(status.is_tty_active());
        let tool = String::from_utf8(std::mem::take(&mut buf)).unwrap();
        assert!(tool.contains("⠋ Running cargo(action=\"test\")..."));

        status.clear(&mut buf);
        assert!(!status.is_tty_active());
    }

    #[test]
    fn cli_status_non_tty_prints_single_static_lines() {
        let mut buf = Vec::new();
        let mut status = CliStatus::new(false);

        status.start_waiting(&mut buf);
        status.start_waiting(&mut buf);
        status.tick(&mut buf);
        status.enter_thinking(&mut buf);
        status.enter_thinking(&mut buf);
        status.clear(&mut buf);
        status.start_tool("read_file(\"src/cli.rs\")", &mut buf);
        status.clear(&mut buf);

        assert!(!status.is_tty_active());
        let out = String::from_utf8(buf).unwrap();
        assert_eq!(out, "Waiting for model...\nThinking...\n");
    }

    #[test]
    fn format_plan_update_renders_import_add_update_remove_and_clear() {
        let tasks = vec![
            PlanTaskItem {
                id: 1,
                title: "Fix parser".into(),
                notes: "Check empty input".into(),
            },
            PlanTaskItem {
                id: 2,
                title: "Add tests".into(),
                notes: String::new(),
            },
        ];

        let imported = format_plan_update(
            &PlanUpdateKind::Imported {
                source: "the clipboard".into(),
                replaced: false,
                imported_count: 2,
            },
            &tasks,
            false,
        );
        assert!(imported.contains("Imported 2 task(s) from the clipboard (2 total):"));
        assert!(imported.contains("▸ #1 Fix parser"));
        assert!(imported.contains("Check empty input"));
        assert!(imported.contains("#2 Add tests"));

        let added = format_plan_update(&PlanUpdateKind::Added { ids: vec![2] }, &tasks, false);
        assert!(added.contains("Plan: Added #2 (2 total):"));
        assert!(added.contains("▸ #1 Fix parser"));
        assert!(added.contains("+ #2 Add tests"));

        let updated = format_plan_update(&PlanUpdateKind::Updated { id: 2 }, &tasks, false);
        assert!(updated.contains("Plan: Updated #2 (2 total):"));
        assert!(updated.contains("~ #2 Add tests"));

        let removed_partial = format_plan_update(
            &PlanUpdateKind::Removed {
                id: 1,
                title: "Fix parser".into(),
            },
            &tasks[1..],
            false,
        );
        assert!(removed_partial.contains("Plan: Removed #1 (\"Fix parser\") (1 remaining):"));
        assert!(removed_partial.contains("▸ #2 Add tests"));

        let removed_done = format_plan_update(
            &PlanUpdateKind::Removed {
                id: 2,
                title: "Add tests".into(),
            },
            &[],
            false,
        );
        assert!(
            removed_done.contains("Plan: Removed #2 (\"Add tests\") — plan complete (0 remaining)")
        );

        let cleared = format_plan_update(
            &PlanUpdateKind::Cleared {
                removed: vec![(1, "Fix parser".into()), (2, "Add tests".into())],
            },
            &[],
            false,
        );
        assert!(cleared.contains("Plan: Cleared 2 task(s) (0 remaining)"));
        assert!(cleared.contains("- #1 Fix parser"));
        assert!(cleared.contains("- #2 Add tests"));
    }

    #[test]
    fn format_session_banner_includes_id_name_model_workspace_and_flags() {
        let normal = format_session_banner(
            &SessionBanner {
                session_id: "20261207_143012_123",
                session_title: "Fix parser bug",
                model: "gemini-2.5-pro",
                workspace: Some("archon (~/dev/archon)"),
                resumed: false,
                is_fork: false,
                is_pinned: false,
                no_save: false,
            },
            false,
        );
        assert_eq!(
            normal,
            "💬 Session: 20261207_143012_123 — \"Fix parser bug\"\n   model: gemini-2.5-pro · workspace: archon (~/dev/archon) · resume: archon --session 20261207_143012_123"
        );

        let resumed_unsaved = format_session_banner(
            &SessionBanner {
                session_id: "20261207_143012_456",
                session_title: "󰘬 Branched work",
                model: "qwen3:32b",
                workspace: None,
                resumed: true,
                is_fork: true,
                is_pinned: true,
                no_save: true,
            },
            false,
        );
        assert!(resumed_unsaved.contains(
            "💬 Session: 20261207_143012_456 — \"Branched work\" [resumed, fork, pinned, unsaved]"
        ));
        assert!(resumed_unsaved.contains("model: qwen3:32b · --no-save (not persisted)"));
        assert!(!resumed_unsaved.contains("resume: archon --session"));

        let renamed = format_session_renamed("20261207_143012_123", "Renamed session", false);
        assert_eq!(
            renamed,
            "💬 Session renamed: \"Renamed session\" (20261207_143012_123)"
        );
    }

    #[test]
    fn format_workspace_label_uses_name_and_tilde_path() {
        let mut cfg = Config {
            workspace: Some("/tmp/my-repo".into()),
            workspace_name: Some("my-repo".into()),
            ..Default::default()
        };
        assert_eq!(
            format_workspace_label(&cfg).as_deref(),
            Some("my-repo (/tmp/my-repo)")
        );

        cfg.workspace_name = None;
        assert_eq!(
            format_workspace_label(&cfg).as_deref(),
            Some("/tmp/my-repo")
        );
    }
}
