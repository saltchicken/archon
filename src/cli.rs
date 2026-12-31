use crate::config::Config;
use crate::engine::{
    EngineCommand, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind, SkillState,
    TruncatedToolAction, TurnConfig,
};
use crate::skills;
use crate::ui::markdown::AnsiMarkdownRenderer;
use anyhow::{Context, Result, bail};
use clap::{ArgAction, Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs::File,
    io::{self, BufRead, BufReader, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc::{UnboundedReceiver, UnboundedSender},
    time::{self, MissedTickBehavior},
};

/// Builds the scratch workspace directory path for a given PID under `$TMPDIR`
/// (which falls back to `/tmp`). Named by PID so it is easy to locate and clean up.
pub fn scratch_dir_for_pid(pid: u32) -> PathBuf {
    std::env::temp_dir().join(format!("archon-scratch-{pid}"))
}

/// Creates `dir` (and any missing parents) if needed and returns its canonicalized path.
pub fn resolve_scratch_dir_at(dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("Failed to create scratch directory '{}'", dir.display()))?;
    Ok(dunce::canonicalize(dir)?)
}

/// Creates and returns the canonicalized scratch workspace for the current process.
pub fn resolve_scratch_dir() -> Result<PathBuf> {
    resolve_scratch_dir_at(&scratch_dir_for_pid(std::process::id()))
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum SkillCommand {
    Check {
        name: Option<String>,
        #[arg(short = 'd', long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
    List {
        #[arg(short = 'd', long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct SkillGroup {
    #[command(subcommand)]
    pub command: SkillCommand,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct SendCommand {
    /// Text to inject (positional; if omitted, reads from stdin)
    pub text: Vec<String>,
    /// Submit immediately instead of staging in the prompt box
    #[arg(long)]
    pub submit: bool,
    /// Host to connect to (defaults to `ipc.host`, or 127.0.0.1)
    #[arg(long)]
    pub host: Option<String>,
    /// Port to connect to (defaults to `ipc.port`, or 47810)
    #[arg(long)]
    pub port: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum VoiceCommand {
    /// Capture from local microphone (one-shot by default; pass --loop for continuous)
    Mic {
        /// Keep listening after each utterance instead of stopping after the first transcript
        #[arg(name = "loop", long = "loop")]
        keep_listening: bool,
        /// Override `speaches` server URL (defaults to `[voice].server_url`)
        #[arg(long)]
        url: Option<String>,
        /// Override Whisper model ID (defaults to `[voice].model`)
        #[arg(short, long)]
        model: Option<String>,
        /// Override target language (BCP-47, e.g. "en", "de", or "auto")
        #[arg(short, long)]
        lang: Option<String>,
        /// Forward transcribed utterances to a running Archon instance via IPC
        #[arg(long)]
        inject: bool,
        /// Auto-submit injected text instead of staging in the prompt box (requires --inject)
        #[arg(long)]
        submit: bool,
        /// Prepend `@<NAME>` to injected transcripts (requires --inject)
        #[arg(long)]
        skill: Option<String>,
        /// Archon IPC host (defaults to `ipc.host`, or 127.0.0.1)
        #[arg(long)]
        host: Option<String>,
        /// Archon IPC port (defaults to `ipc.port`, or 47810)
        #[arg(long)]
        port: Option<u16>,
    },
    /// Transcribe an audio file via `speaches` and print (or inject) the transcript
    File {
        /// Path to audio file (WAV, MP3, OGG, FLAC, M4A, etc.)
        path: PathBuf,
        /// Override `speaches` server URL (defaults to `[voice].server_url`)
        #[arg(long)]
        url: Option<String>,
        /// Override Whisper model ID (defaults to `[voice].model`)
        #[arg(short, long)]
        model: Option<String>,
        /// Override target language (BCP-47, e.g. "en", "de", or "auto")
        #[arg(short, long)]
        lang: Option<String>,
        /// Forward transcript to a running Archon instance via IPC
        #[arg(long)]
        inject: bool,
        /// Auto-submit injected text instead of staging in the prompt box (requires --inject)
        #[arg(long)]
        submit: bool,
        /// Prepend `@<NAME>` to injected transcript (requires --inject)
        #[arg(long)]
        skill: Option<String>,
        /// Archon IPC host (defaults to `ipc.host`, or 127.0.0.1)
        #[arg(long)]
        host: Option<String>,
        /// Archon IPC port (defaults to `ipc.port`, or 47810)
        #[arg(long)]
        port: Option<u16>,
    },
    /// Verify default microphone availability and `speaches` server health
    Check {
        /// Override `speaches` server URL (defaults to `[voice].server_url`)
        #[arg(long)]
        url: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct VoiceGroup {
    #[command(subcommand)]
    pub command: VoiceCommand,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum ArchonCommand {
    Skill(SkillGroup),
    Send(SendCommand),
    Voice(VoiceGroup),
}

#[derive(Debug, Parser)]
#[command(
    name = "archon",
    version,
    about = "Archon — an AI coding assistant with a tool-driven engine"
)]
pub struct CliArgs {
    /// Run in a specific workspace directory (alias: -C)
    #[arg(
        short = 'w',
        long = "workspace",
        short_alias = 'C',
        conflicts_with = "scratch"
    )]
    pub workspace: Option<PathBuf>,

    /// Run in an isolated scratch directory under `$TMPDIR` (created automatically).
    /// All file operations are sandboxed to that directory instead of the current
    /// working directory. The directory persists until reboot or manual removal.
    /// Mutually exclusive with `--workspace`.
    #[arg(long = "scratch", conflicts_with = "workspace")]
    pub scratch: bool,

    /// Use a named config profile layered on top of the base `config.toml`
    /// (e.g. `--profile work`). Profiles live in `~/.config/archon/profiles/<name>.toml`.
    /// Tables merge key-by-key over the base config, while arrays (such as
    /// `[[models]]` or `app.enabled_tools`) replace the base
    /// value completely. Omitting this (or passing an empty string `--profile ""`
    /// to override `ARCHON_PROFILE`) uses the base config as the default profile.
    /// Also settable via the `ARCHON_PROFILE` environment variable.
    #[arg(short = 'P', long = "profile", global = true)]
    pub profile: Option<String>,

    /// Run in headless CLI mode with the given prompt
    #[arg(short = 'p', long = "prompt")]
    pub prompt: Option<String>,

    /// Model name to use
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,

    /// Custom base system prompt
    #[arg(short = 's', long = "system")]
    pub system_prompt: Option<String>,

    /// Activate a skill for the turn
    #[arg(long = "skill")]
    pub skill: Option<String>,

    /// Pass a typed skill argument as KEY=VALUE (repeatable)
    #[arg(long = "arg")]
    raw_skill_args: Vec<String>,

    /// Resume an existing session (optionally specify an ID; bare `--session` resumes the most recent)
    #[arg(long = "session", num_args = 0..=1)]
    pub session_id: Option<String>,

    /// Set when the `--session` flag was present at all (bare or with an ID).
    /// clap collapses a bare `--session` to `session_id == None`, so we track
    /// flag presence separately to distinguish "resume latest" from "no resume".
    #[arg(skip)]
    pub session_specified: bool,

    /// Attach an image file (repeatable)
    #[arg(short = 'i', long = "image")]
    pub images: Vec<PathBuf>,

    /// Import a Markdown plan (file path or `clipboard`) before the prompt
    #[arg(long = "plan")]
    raw_plan: Option<String>,

    /// Restrict enabled tools (names, @groups, or !negations, comma-separated)
    #[arg(long = "allowed-tools", visible_alias = "tools")]
    raw_allowed_tools: Option<String>,

    /// Disable tool calls
    #[arg(long = "no-tools")]
    pub no_tools: bool,

    /// Do not persist the session to archon.db (alias: --ephemeral)
    #[arg(long = "no-save", visible_alias = "ephemeral")]
    pub no_save: bool,

    /// Auto-approve all tool executions in headless mode (aliases: -y, --yes)
    #[arg(short = 'y', long = "auto-approve", visible_alias = "yes")]
    pub auto_approve_all: bool,

    /// Stream model thinking to stderr
    #[arg(long = "thoughts")]
    pub show_thoughts: bool,

    /// Disable pretty Markdown rendering in headless mode (print raw text)
    #[arg(long = "no-markdown")]
    pub no_markdown: bool,

    /// Maximum time in seconds to wait for the run to complete (headless only)
    #[arg(long = "timeout")]
    pub timeout: Option<u64>,

    /// Increase log verbosity (-v = debug, -vv = trace)
    #[arg(short = 'v', action = ArgAction::Count)]
    pub verbose: u8,

    /// Reduce log output to errors only
    #[arg(long = "quiet")]
    pub quiet: bool,

    /// Enable the loopback IPC listener for text injection (e.g. voice-to-text)
    #[arg(long)]
    pub listen: bool,

    /// Start TUI with built-in voice-to-text listening active
    #[arg(long)]
    pub voice: bool,

    /// Positional argument(s): always treated as the prompt (joined with spaces)
    pub positional: Vec<String>,

    /// Subcommand (`skill`, `send`, `voice`)
    #[command(subcommand)]
    pub command: Option<ArchonCommand>,

    // Transformed fields (populated by `parse`/`parse_from`; not parsed directly).
    #[arg(skip)]
    pub skill_args: Vec<(String, String)>,

    #[arg(skip)]
    pub plan: Option<PlanSource>,

    #[arg(skip)]
    pub allowed_tools: Option<Vec<String>>,

    #[arg(skip)]
    pub headless: bool,
}

impl CliArgs {
    pub fn parse() -> Result<Self> {
        Self::parse_with_stdin(env::args().skip(1), || {
            if io::stdin().is_terminal() {
                return Ok(None);
            }
            let mut piped = String::new();
            io::stdin().read_to_string(&mut piped)?;
            Ok(Some(piped))
        })
    }

    pub fn parse_from<I>(args: I, piped_stdin: Option<&str>) -> Result<Self>
    where
        I: IntoIterator<Item = String>,
    {
        Self::parse_with_stdin(args, || Ok(piped_stdin.map(str::to_string)))
    }

    fn parse_with_stdin<I, F>(args: I, read_stdin: F) -> Result<Self>
    where
        I: IntoIterator<Item = String>,
        F: FnOnce() -> Result<Option<String>>,
    {
        let full: Vec<String> = std::iter::once("archon".to_string()).chain(args).collect();
        // Parse via `ArgMatches` so we can detect whether `--session` was present at
        // all. clap collapses a bare `--session` (num_args 0..=1) to `session_id == None`,
        // which is indistinguishable from omitting the flag — `contains_id` recovers it.
        let matches = CliArgs::command()
            .try_get_matches_from(full)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let session_specified = matches.contains_id("session_id");
        let mut cli = CliArgs::from_arg_matches(&matches).map_err(|e| anyhow::anyhow!("{e}"))?;
        cli.session_specified = session_specified;

        // Only consume piped stdin when running the main prompt/TUI flow, never
        // when dispatching a subcommand (which may read stdin itself, e.g.
        // `echo hi | archon --profile work send`).
        if cli.command.is_none() {
            // Positional arguments are always treated as the prompt (joined with spaces),
            // so `archon "Tell me a story"` works without `-p`. Use `-m`/`--model` to
            // select a model explicitly.
            if cli.prompt.is_none() && !cli.positional.is_empty() {
                cli.prompt = Some(cli.positional.join(" "));
            }

            if let Some(piped) = read_stdin()?
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                cli.prompt = Some(match cli.prompt.take() {
                    Some(existing) => format!("{existing}\n\n{piped}"),
                    None => piped.to_string(),
                });
            }
        }

        // Headless mode is active whenever a prompt is present (from `-p`, a positional, or piped stdin).
        cli.headless = cli.prompt.is_some();

        cli.finish_transform()?;
        Ok(cli)
    }

    fn finish_transform(&mut self) -> Result<()> {
        // --arg KEY=VALUE
        let mut skill_args = Vec::new();
        for raw in std::mem::take(&mut self.raw_skill_args) {
            let Some((k, v)) = raw.split_once('=') else {
                bail!("Invalid --arg value '{raw}': expected KEY=VALUE");
            };
            let key = k.trim();
            if key.is_empty() {
                bail!("Invalid --arg value '{raw}': argument name cannot be empty");
            }
            skill_args.push((key.to_string(), v.to_string()));
        }
        self.skill_args = skill_args;

        // --plan <PATH|clipboard>
        if let Some(raw) = std::mem::take(&mut self.raw_plan) {
            self.plan = Some(if raw.eq_ignore_ascii_case("clipboard") {
                PlanSource::Clipboard
            } else {
                PlanSource::File(PathBuf::from(raw))
            });
        }

        // --allowed-tools <LIST>
        if let Some(raw) = std::mem::take(&mut self.raw_allowed_tools) {
            let mut list = Vec::new();
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let target = item.strip_prefix('!').map(str::trim).unwrap_or(item);
                let is_group_syntax = target
                    .strip_prefix('@')
                    .is_some_and(|g| !g.trim().is_empty());
                if target.is_empty()
                    || (target != "*"
                        && !is_group_syntax
                        && !crate::tools::ALL_TOOL_NAMES
                            .iter()
                            .any(|&name| name.eq_ignore_ascii_case(target)))
                {
                    bail!(
                        "Unknown tool '{item}' in --allowed-tools. {}",
                        crate::tools::format_valid_tools_and_groups(&BTreeMap::new())
                    );
                }
                list.push(item.to_string());
            }
            self.allowed_tools = Some(list);
        }

        Ok(())
    }

    pub fn parse_skill_args<I>(args: I) -> Result<SkillCommand>
    where
        I: IntoIterator<Item = String>,
    {
        let full: Vec<String> = ["archon", "skill"]
            .into_iter()
            .map(String::from)
            .chain(args)
            .collect();
        match CliArgs::try_parse_from(full)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .command
        {
            Some(ArchonCommand::Skill(group)) => Ok(group.command),
            _ => bail!("expected a `skill` subcommand"),
        }
    }

    pub fn parse_send_args<I>(args: I) -> Result<SendCommand>
    where
        I: IntoIterator<Item = String>,
    {
        let full: Vec<String> = ["archon", "send"]
            .into_iter()
            .map(String::from)
            .chain(args)
            .collect();
        match CliArgs::try_parse_from(full)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .command
        {
            Some(ArchonCommand::Send(cmd)) => Ok(cmd),
            _ => bail!("expected a `send` subcommand"),
        }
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

        // Resolve explicit `--skill` or leading `@skill` in the prompt (covers
        // both single-turn skills and multi-step skills declaring `[[steps]]`).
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
        } else {
            if !self.args.skill_args.is_empty() {
                bail!("`--arg` requires `--skill <NAME>` or a leading `@skill` in the prompt.");
            }
            raw_prompt
        };

        let mut stdout = io::stdout();
        let mut stderr = io::stderr();
        let use_ansi = stderr.is_terminal();
        let mut printed_session: Option<(String, String)> = None;
        let mut deferred_plan: Option<(PlanUpdateKind, Vec<PlanTaskItem>)> = None;

        // 1. Load existing session if requested
        let effective_session_id = match self.args.session_id.as_deref() {
            Some(id) if !id.is_empty() => id.to_string(),
            // `--session` present but no ID given: resume the most recent session.
            _ if self.args.session_specified => {
                let mgr = crate::session::SessionManager::new(&self.config.app.history_dir)
                    .map_err(|e| anyhow::anyhow!("Failed to open session database: {e}"))?;
                let sessions = mgr.list();
                match sessions.first() {
                    Some(s) => s.id.clone(),
                    None => bail!("No previous sessions found to resume."),
                }
            }
            _ => {
                // No --session flag at all; skip session loading.
                String::new()
            }
        };

        // Whether we actually resumed an existing session (drives the banner tag).
        let resumed = !effective_session_id.is_empty();

        if !effective_session_id.is_empty() {
            let session_id = effective_session_id;
            self.cmd_tx
                .send(EngineCommand::LoadSession(session_id.clone()))?;
            let mut loaded_plan: Option<(PlanUpdateKind, Vec<PlanTaskItem>)> = None;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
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
                    EngineEvent::ModelConfigUpdated { model, num_ctx, .. } => {
                        self.model = model;
                        turn.num_ctx = num_ctx;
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

        // 3. Dispatch the user prompt (multi-step skills are detected by CoreEngine)
        self.cmd_tx.send(EngineCommand::SendPrompt {
            prompt,
            turn: turn.clone(),
        })?;

        let mut status = CliStatus::new(use_ansi);
        let mut printed_thoughts = false;
        let mut printed_text = false;

        // Render streamed Markdown the same way the TUI does when stdout is an
        // interactive terminal (and the user hasn't opted out). Piped output
        // stays raw so scripts can still consume the source text.
        let markdown_enabled = io::stdout().is_terminal() && !self.args.no_markdown;
        let ansi_colors = env::var_os("NO_COLOR").is_none();
        let mut renderer: Option<AnsiMarkdownRenderer> = if markdown_enabled {
            let width = crossterm::terminal::size().map_or(80, |(w, _)| w as usize);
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

        // Optional overall deadline for headless runs (`--timeout`); `None` means no limit.
        let deadline_instant = self
            .args
            .timeout
            .map(|secs| time::Instant::now() + Duration::from_secs(secs));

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
                () = async {
                    match deadline_instant {
                        Some(instant) => time::sleep_until(instant).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    bail!(
                        "timed out after {}s waiting for the run to complete",
                        self.args.timeout.unwrap_or(0)
                    );
                }
            };

            match ev {
                EngineEvent::StreamStarted => {
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    streaming_text.clear();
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
                EngineEvent::ToolStarted { summary, label } => {
                    status.clear(&mut stderr);
                    close_thoughts(&mut stderr, &mut printed_thoughts);
                    finalize_text_out(
                        &mut stdout,
                        &mut renderer,
                        &mut streaming_text,
                        &mut printed_text,
                    );
                    let label_suffix = label.as_deref().map_or_default(|l| format!(" {l}"));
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
                    let banner = skills::format_step_banner(&name, &label, index, total, iteration);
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
                    let banner = skills::format_completed_banner(&name, iterations);
                    let _ = writeln!(stderr, "\x1b[32m{banner}\x1b[0m");
                    break;
                }
                EngineEvent::ModelConfigUpdated { model, num_ctx, .. } => {
                    self.model = model;
                    turn.num_ctx = num_ctx;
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
    resumed: bool,
    is_fork: bool,
    is_pinned: bool,
    no_save: bool,
}

fn format_session_banner(b: &SessionBanner<'_>, ansi: bool) -> String {
    let (cyan, bold, yellow, reset) = if ansi {
        ("\x1b[36m", "\x1b[1m", "\x1b[33m", "\x1b[0m")
    } else {
        ("", "", "", "")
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

    format!(
        "{cyan}Session:{reset} {bold}{}{reset} — \"{display_title}\"{tag_suffix}",
        b.session_id
    )
}

fn format_session_renamed(session_id: &str, new_title: &str, ansi: bool) -> String {
    let display_title = crate::session::strip_fork_prefix(new_title);
    if ansi {
        format!("\x1b[36mSession renamed:\x1b[0m \"{display_title}\" \x1b[2m({session_id})\x1b[0m")
    } else {
        format!("Session renamed: \"{display_title}\" ({session_id})")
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
                "{cyan}Imported {imported_count} task(s) from {source}{replace_note} ({total} total):{reset}"
            );
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Loaded => {
            let _ = writeln!(out, "{cyan}Resumed session plan ({total} total):{reset}");
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Seeded => {
            let _ = writeln!(
                out,
                "{cyan}Seeded workflow plan gate ({total} total):{reset}"
            );
            render_full_queue(&mut out, true);
        }
        PlanUpdateKind::Listed => {
            if tasks.is_empty() {
                let _ = writeln!(out, "{dim}Plan (0 tasks){reset}");
            } else {
                let _ = writeln!(out, "{cyan}Plan ({total} total):{reset}");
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
            let _ = writeln!(out, "{green}Plan: Added {id_list} ({total} total):{reset}");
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
            let _ = writeln!(out, "{yellow}Plan: Updated #{id} ({total} total):{reset}");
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
                    "{green}Plan: Removed {what} — plan complete (0 remaining){reset}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{yellow}Plan: Removed {what} ({total} remaining):{reset}"
                );
                render_full_queue(&mut out, false);
            }
        }
        PlanUpdateKind::Cleared { removed } => {
            let count = removed.len();
            if tasks.is_empty() {
                let _ = writeln!(
                    out,
                    "{yellow}Plan: Cleared {count} task(s) (0 remaining){reset}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{yellow}Plan: Cleared {count} task(s) ({total} remaining):{reset}"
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
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn session_flag_presence_is_distinguishable_from_absent() {
        // Bare `--session` must be distinguishable from omitting the flag entirely,
        // even though clap collapses both to `session_id == None`.
        let bare: Vec<String> = ["--session", "-p", "My prompt"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let cli = CliArgs::parse_from(bare, None).unwrap();
        assert_eq!(cli.session_id, None);
        assert!(
            cli.session_specified,
            "bare --session must set session_specified"
        );

        // `--session <id>` keeps the explicit ID and also marks the flag present.
        let with_id: Vec<String> = ["--session", "abc123", "-p", "My prompt"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let cli = CliArgs::parse_from(with_id, None).unwrap();
        assert_eq!(cli.session_id.as_deref(), Some("abc123"));
        assert!(cli.session_specified);

        // `--session=<id>` (equals form) also carries the ID.
        let equals: Vec<String> = ["--session=abc123", "-p", "My prompt"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let cli = CliArgs::parse_from(equals, None).unwrap();
        assert_eq!(cli.session_id.as_deref(), Some("abc123"));
        assert!(cli.session_specified);

        // No flag at all: neither ID nor presence.
        let none: Vec<String> = ["-p", "My prompt"].iter().map(|s| s.to_string()).collect();
        let cli = CliArgs::parse_from(none, None).unwrap();
        assert_eq!(cli.session_id, None);
        assert!(
            !cli.session_specified,
            "absence of --session must leave session_specified false"
        );
    }

    #[test]
    fn positional_args_are_always_treated_as_prompt() {
        // A single-word positional is a prompt, not a model name.
        let cli = CliArgs::parse_from(["hello"].iter().map(|s| s.to_string()), None).unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("hello"));
        assert!(cli.model.is_none());
        assert!(cli.headless);

        // Multi-word positionals are joined into a single prompt.
        let cli = CliArgs::parse_from(
            ["Tell", "me", "a", "story"].iter().map(|s| s.to_string()),
            None,
        )
        .unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("Tell me a story"));
        assert!(cli.model.is_none());
        assert!(cli.headless);

        // A leading `@skill` positional is still a prompt.
        let cli = CliArgs::parse_from(
            ["@coder", "fix the bug"].iter().map(|s| s.to_string()),
            None,
        )
        .unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("@coder fix the bug"));

        // `-m`/`--model` still selects the model while a positional is the prompt.
        let cli = CliArgs::parse_from(
            ["-m", "gpt-4o", "hello"].iter().map(|s| s.to_string()),
            None,
        )
        .unwrap();
        assert_eq!(cli.model.as_deref(), Some("gpt-4o"));
        assert_eq!(cli.prompt.as_deref(), Some("hello"));

        // An explicit `-p` prompt wins over any positional.
        let cli = CliArgs::parse_from(
            ["-p", "explicit", "ignored"].iter().map(|s| s.to_string()),
            None,
        )
        .unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("explicit"));
    }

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
        assert_eq!(out, "");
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
                resumed: false,
                is_fork: false,
                is_pinned: false,
                no_save: false,
            },
            false,
        );
        assert_eq!(normal, "Session: 20261207_143012_123 — \"Fix parser bug\"");

        let resumed_unsaved = format_session_banner(
            &SessionBanner {
                session_id: "20261207_143012_456",
                session_title: "󰘬 Branched work",
                resumed: true,
                is_fork: true,
                is_pinned: true,
                no_save: true,
            },
            false,
        );
        assert!(resumed_unsaved.contains(
            "Session: 20261207_143012_456 — \"Branched work\" [resumed, fork, pinned, unsaved]"
        ));

        let renamed = format_session_renamed("20261207_143012_123", "Renamed session", false);
        assert_eq!(
            renamed,
            "Session renamed: \"Renamed session\" (20261207_143012_123)"
        );
    }

    #[test]
    fn parse_with_stdin_does_not_read_stdin_for_subcommands() {
        for args in [
            vec!["send"],
            vec!["--profile", "work", "send"],
            vec!["send", "--profile", "work"],
            vec!["-P", "work", "skill", "list"],
            vec!["skill", "list", "-P", "work"],
            vec!["-w", "/tmp", "skill", "list"],
        ] {
            let mut called = false;
            let cli = CliArgs::parse_with_stdin(args.iter().map(|s| (*s).to_string()), || {
                called = true;
                Ok(Some("should not be consumed".to_string()))
            })
            .unwrap();
            assert!(!called, "stdin should not be read for subcommand: {args:?}");
            assert!(cli.command.is_some());
            assert!(cli.prompt.is_none());
            assert!(!cli.headless);
        }

        // Main prompt/TUI mode (no subcommand) DOES read piped stdin.
        let mut called = false;
        let cli =
            CliArgs::parse_with_stdin(["--profile", "work"].into_iter().map(String::from), || {
                called = true;
                Ok(Some("piped prompt".to_string()))
            })
            .unwrap();
        assert!(called, "stdin should be read when no subcommand is present");
        assert_eq!(cli.profile.as_deref(), Some("work"));
        assert_eq!(cli.prompt.as_deref(), Some("piped prompt"));
        assert!(cli.headless);
    }

    #[test]
    fn allowed_tools_parses_negations_and_rejects_invalid_entries() {
        let cli = CliArgs::parse_with_stdin(
            ["--allowed-tools", "*,!@media,image_ops,!browser"]
                .into_iter()
                .map(String::from),
            || Ok(None),
        )
        .unwrap();
        assert_eq!(
            cli.allowed_tools,
            Some(vec![
                "*".into(),
                "!@media".into(),
                "image_ops".into(),
                "!browser".into(),
            ])
        );

        assert!(
            CliArgs::parse_with_stdin(
                ["--allowed-tools", "!"].into_iter().map(String::from),
                || Ok(None)
            )
            .is_err()
        );
        assert!(
            CliArgs::parse_with_stdin(
                ["--allowed-tools", "!nonexistent_tool"]
                    .into_iter()
                    .map(String::from),
                || Ok(None),
            )
            .is_err()
        );
    }
}
