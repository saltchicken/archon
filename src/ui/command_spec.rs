//! Declarative registry of Archon's `/` app commands.
//!
//! This module is the single source of truth for slash-command metadata used by
//! command dispatch (`commands.rs`), interactive completion & parameter help
//! (`completion.rs`), and the `/help` modal (`modals.rs`).

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum SlashCommand {
    Attach,
    Audio,
    AutoApproveAll,
    Cd,
    Compact,
    Exit,
    Fork,
    Help,
    Images,
    Jobs,
    Knowledge,
    Logs,
    Memory,
    Model,
    Pin,
    Pins,
    Plan,
    Rename,
    Reset,
    Run,
    Save,
    Sessions,
    State,
    Tools,
    Unpin,
    Videos,
    Voice,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum CommandCategory {
    Session,
    Navigation,
    Context,
    Tools,
    System,
}

impl CommandCategory {
    pub const ALL: &[Self] = &[
        Self::Session,
        Self::Navigation,
        Self::Context,
        Self::Tools,
        Self::System,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Session => "Session",
            Self::Navigation => "Panels & Navigation",
            Self::Context => "Context & Memory",
            Self::Tools => "Tools & Automation",
            Self::System => "System",
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum ArgKind {
    /// Fixed choice list (e.g. `on`, `off`, `auto`, `--replace`).
    Choices(&'static [&'static str]),
    /// Filesystem path relative to workspace root (or absolute/`~`).
    Path { dirs_only: bool },
    /// Skill trigger (`@name`).
    Skill,
    /// Signed tool or `@group` token (`+<tool|@group>`, `-<tool|@group>`).
    SignedToolOrGroup,
    /// Signed tool/archon knowledge binding (`+<tool|archon>[=cols]`, `-<tool|archon>`).
    SignedKnowledgeTool,
    /// Configured model preset name (`[[models]]`).
    ModelPreset,
    /// Active background job ID or `all`.
    BackgroundJob,
    /// Pinned page ID, URL, or `all`.
    PinnedPage,
    /// Session video handle (`v#N`).
    VideoHandle,
    /// Session audio handle (`a#N`).
    AudioHandle,
    /// Any session media handle (`i#N`, `v#N`, or `a#N`).
    MediaHandle,
    /// Free-form text (no dropdown; rendered in the signature bar).
    FreeText,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ArgSpec {
    pub name: &'static str,
    pub kind: ArgKind,
    pub required: bool,
    pub repeatable: bool,
    pub description: &'static str,
}

impl ArgSpec {
    pub fn usage_token(&self) -> String {
        let inner = match self.kind {
            ArgKind::Choices(choices) if choices.len() <= 4 => choices.join("|"),
            ArgKind::Skill => format!("@{}", self.name),
            ArgKind::Path { .. } => format!("<{}>", self.name),
            _ => format!("<{}>", self.name),
        };
        if self.required {
            inner
        } else {
            format!("[{inner}]")
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SubcommandSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub args: &'static [ArgSpec],
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CommandSpec {
    pub command: SlashCommand,
    pub name: &'static str,
    pub category: CommandCategory,
    pub summary: &'static str,
    pub shortcut: Option<&'static str>,
    pub usage: &'static str,
    pub subcommands: &'static [SubcommandSpec],
    pub args: &'static [ArgSpec],
    /// Whether pressing Enter on a highlighted completion candidate may execute
    /// immediately without further arguments (true only for safe, non-destructive
    /// 0-arg commands such as opening panels or listing state).
    pub submit_on_enter: bool,
}

pub(super) const COMMAND_SPECS: &[CommandSpec] = &[
    CommandSpec {
        command: SlashCommand::Attach,
        name: "attach",
        category: CommandCategory::Context,
        summary: "Attach a local file, directory, or media asset to this session (ref by default)",
        shortcut: Some("^F"),
        usage: "/attach [path ...]",
        subcommands: &[],
        args: &[ArgSpec {
            name: "path",
            kind: ArgKind::Path { dirs_only: false },
            required: false,
            repeatable: true,
            description: "File or directory to attach (omit to list attached files)",
        }],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::AutoApproveAll,
        name: "auto_approve_all",
        category: CommandCategory::Tools,
        summary: "Toggle blanket tool approval for this session",
        shortcut: None,
        usage: "/auto_approve_all [on|off]",
        subcommands: &[],
        args: &[ArgSpec {
            name: "mode",
            kind: ArgKind::Choices(&["on", "off"]),
            required: false,
            repeatable: false,
            description: "Enable or disable (omit to toggle)",
        }],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Cd,
        name: "cd",
        category: CommandCategory::Navigation,
        summary: "Show or change the working directory",
        shortcut: None,
        usage: "/cd <path>",
        subcommands: &[],
        args: &[ArgSpec {
            name: "path",
            kind: ArgKind::Path { dirs_only: true },
            required: false,
            repeatable: false,
            description: "Target directory (omit to print current workspace)",
        }],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Compact,
        name: "compact",
        category: CommandCategory::Session,
        summary: "Compact conversation history",
        shortcut: None,
        usage: "/compact [@skill] [focus]",
        subcommands: &[],
        args: &[
            ArgSpec {
                name: "skill",
                kind: ArgKind::Skill,
                required: false,
                repeatable: false,
                description: "Optional compaction guide skill",
            },
            ArgSpec {
                name: "focus",
                kind: ArgKind::FreeText,
                required: false,
                repeatable: true,
                description: "Optional topic or preservation instructions",
            },
        ],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Exit,
        name: "exit",
        category: CommandCategory::System,
        summary: "Quit Archon",
        shortcut: Some("^Q"),
        usage: "/exit",
        subcommands: &[],
        args: &[],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Fork,
        name: "fork",
        category: CommandCategory::Session,
        summary: "Fork conversation from the last assistant message",
        shortcut: None,
        usage: "/fork",
        subcommands: &[],
        args: &[],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Help,
        name: "help",
        category: CommandCategory::System,
        summary: "Show keyboard shortcuts, sigils, and commands",
        shortcut: Some("^/"),
        usage: "/help",
        subcommands: &[],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Images,
        name: "images",
        category: CommandCategory::Navigation,
        summary: "Open the session images panel",
        shortcut: None,
        usage: "/images",
        subcommands: &[],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Jobs,
        name: "jobs",
        category: CommandCategory::Tools,
        summary: "List or cancel background tasks",
        shortcut: None,
        usage: "/jobs [list | cancel <id|all> | clear]",
        subcommands: &[
            SubcommandSpec {
                name: "list",
                summary: "List running and recent background jobs",
                args: &[],
            },
            SubcommandSpec {
                name: "cancel",
                summary: "Cancel a running background job (or all)",
                args: &[ArgSpec {
                    name: "id",
                    kind: ArgKind::BackgroundJob,
                    required: true,
                    repeatable: false,
                    description: "Job ID or 'all'",
                }],
            },
            SubcommandSpec {
                name: "clear",
                summary: "Cancel all background jobs",
                args: &[],
            },
        ],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Knowledge,
        name: "knowledge",
        category: CommandCategory::Context,
        summary: "Configure session working-knowledge hooks (use :knowledge for DB queries)",
        shortcut: None,
        usage: "/knowledge [status | on | off | +<tool>[=cols] | -<tool> | reload | reset]",
        subcommands: &[
            SubcommandSpec {
                name: "status",
                summary: "Show working-knowledge status and tool bindings",
                args: &[],
            },
            SubcommandSpec {
                name: "on",
                summary: "Enable tool working-knowledge hooks for this session",
                args: &[],
            },
            SubcommandSpec {
                name: "off",
                summary: "Disable tool working-knowledge hooks for this session",
                args: &[],
            },
            SubcommandSpec {
                name: "reload",
                summary: "Reload collection catalog from knowledge.db",
                args: &[],
            },
            SubcommandSpec {
                name: "reset",
                summary: "Reset working-knowledge bindings to config defaults",
                args: &[],
            },
        ],
        args: &[ArgSpec {
            name: "+tool|-tool",
            kind: ArgKind::SignedKnowledgeTool,
            required: false,
            repeatable: true,
            description: "Bind (+tool[=col1,col2]) or unbind (-tool) knowledge hooks",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Logs,
        name: "logs",
        category: CommandCategory::Tools,
        summary: "Open Notices & Runtime Logs viewer or change live verbosity",
        shortcut: Some("^L"),
        usage: "/logs [notices | runtime | errors | warn | level <lvl> | open | clear]",
        subcommands: &[
            SubcommandSpec {
                name: "notices",
                summary: "Open the Notices tab (program messages, warnings, errors)",
                args: &[],
            },
            SubcommandSpec {
                name: "runtime",
                summary: "Open the full Runtime Log tab",
                args: &[],
            },
            SubcommandSpec {
                name: "errors",
                summary: "Open Notices filtered to errors only",
                args: &[],
            },
            SubcommandSpec {
                name: "warn",
                summary: "Open Notices filtered to warnings and errors",
                args: &[],
            },
            SubcommandSpec {
                name: "level",
                summary: "Set live tracing verbosity (error, warn, info, debug, trace, or filter)",
                args: &[ArgSpec {
                    name: "level",
                    kind: ArgKind::Choices(&["error", "warn", "info", "debug", "trace"]),
                    required: false,
                    repeatable: false,
                    description: "Log level or EnvFilter directive (omit to show current)",
                }],
            },
            SubcommandSpec {
                name: "open",
                summary: "Open archon.log in the system default handler",
                args: &[],
            },
            SubcommandSpec {
                name: "clear",
                summary: "Clear in-memory log buffers (archon.log untouched)",
                args: &[],
            },
        ],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Memory,
        name: "memory",
        category: CommandCategory::Context,
        summary: "View, edit, or toggle persistent memory (use :memory for tool API)",
        shortcut: Some("^P"),
        usage: "/memory [add <fact> | clear | on | off]",
        subcommands: &[
            SubcommandSpec {
                name: "add",
                summary: "Append a fact to persistent memory",
                args: &[ArgSpec {
                    name: "fact",
                    kind: ArgKind::FreeText,
                    required: true,
                    repeatable: true,
                    description: "Fact text to store",
                }],
            },
            SubcommandSpec {
                name: "on",
                summary: "Enable persistent memory injection",
                args: &[],
            },
            SubcommandSpec {
                name: "off",
                summary: "Disable persistent memory injection",
                args: &[],
            },
            SubcommandSpec {
                name: "clear",
                summary: "Clear all persistent memory items",
                args: &[],
            },
        ],
        args: &[ArgSpec {
            name: "fact",
            kind: ArgKind::FreeText,
            required: false,
            repeatable: true,
            description: "Omit to open editor modal, or type a fact to append",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Model,
        name: "model",
        category: CommandCategory::Session,
        summary: "Open model selector or switch to a configured model preset",
        shortcut: Some("^N"),
        usage: "/model [preset]",
        subcommands: &[],
        args: &[ArgSpec {
            name: "preset",
            kind: ArgKind::ModelPreset,
            required: false,
            repeatable: false,
            description: "Model preset name (omit to open selector modal)",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Pin,
        name: "pin",
        category: CommandCategory::Context,
        summary: "Pin a browser page/URL into context or toggle session pin",
        shortcut: None,
        usage: "/pin [url|tab_id] [auto|selection|article|full] [selector=<css>] | /pin session",
        subcommands: &[SubcommandSpec {
            name: "session",
            summary: "Toggle pinned status of the current chat session",
            args: &[],
        }],
        args: &[
            ArgSpec {
                name: "url|tab_id",
                kind: ArgKind::FreeText,
                required: false,
                repeatable: false,
                description: "URL or Chrome tab ID (omit to capture active tab)",
            },
            ArgSpec {
                name: "mode",
                kind: ArgKind::Choices(&["auto", "selection", "article", "full"]),
                required: false,
                repeatable: false,
                description: "Page capture extraction mode",
            },
            ArgSpec {
                name: "selector",
                kind: ArgKind::FreeText,
                required: false,
                repeatable: false,
                description: "Optional CSS selector (selector=<css>)",
            },
        ],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Pins,
        name: "pins",
        category: CommandCategory::Context,
        summary: "List pinned pages in context",
        shortcut: None,
        usage: "/pins",
        subcommands: &[],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Plan,
        name: "plan",
        category: CommandCategory::Session,
        summary: "Show current plan or import tasks from Markdown/clipboard (use :plan for CRUD)",
        shortcut: None,
        usage: "/plan [import] <file.md|clipboard> [--replace]",
        subcommands: &[SubcommandSpec {
            name: "import",
            summary: "Import tasks from a Markdown file or clipboard",
            args: &[
                ArgSpec {
                    name: "file.md|clipboard",
                    kind: ArgKind::Path { dirs_only: false },
                    required: true,
                    repeatable: false,
                    description: "Markdown file path or 'clipboard'",
                },
                ArgSpec {
                    name: "--replace",
                    kind: ArgKind::Choices(&["--replace"]),
                    required: false,
                    repeatable: false,
                    description: "Replace existing plan tasks instead of appending",
                },
            ],
        }],
        args: &[
            ArgSpec {
                name: "file.md|clipboard",
                kind: ArgKind::Path { dirs_only: false },
                required: false,
                repeatable: false,
                description: "Markdown file path or 'clipboard' (omit to list plan)",
            },
            ArgSpec {
                name: "--replace",
                kind: ArgKind::Choices(&["--replace"]),
                required: false,
                repeatable: false,
                description: "Replace existing plan tasks instead of appending",
            },
        ],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Rename,
        name: "rename",
        category: CommandCategory::Session,
        summary: "Rename the current session",
        shortcut: None,
        usage: "/rename <new_title>",
        subcommands: &[],
        args: &[ArgSpec {
            name: "new_title",
            kind: ArgKind::FreeText,
            required: true,
            repeatable: true,
            description: "New session title",
        }],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Reset,
        name: "reset",
        category: CommandCategory::Session,
        summary: "Start a fresh chat session",
        shortcut: Some("^R"),
        usage: "/reset",
        subcommands: &[],
        args: &[],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Run,
        name: "run",
        category: CommandCategory::Tools,
        summary: "Run a shell command (-c for +CTX; shorthand: ! / !!)",
        shortcut: None,
        usage: "/run [-c] <command>",
        subcommands: &[],
        args: &[
            ArgSpec {
                name: "flag",
                kind: ArgKind::Choices(&["-c", "--context"]),
                required: false,
                repeatable: false,
                description: "Include command output in LLM context",
            },
            ArgSpec {
                name: "command",
                kind: ArgKind::FreeText,
                required: true,
                repeatable: true,
                description: "Shell command to execute in workspace root",
            },
        ],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Save,
        name: "save",
        category: CommandCategory::Context,
        summary: "Save a session image, video, or audio file to the persistent output folder",
        shortcut: None,
        usage: "/save [i#N | v#N | a#N] [name]",
        subcommands: &[],
        args: &[
            ArgSpec {
                name: "media",
                kind: ArgKind::MediaHandle,
                required: false,
                repeatable: false,
                description: "Media handle (i#N, v#N, a#N) — omit to save the latest session media",
            },
            ArgSpec {
                name: "name",
                kind: ArgKind::FreeText,
                required: false,
                repeatable: false,
                description: "Optional custom filename (extension preserved automatically)",
            },
        ],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Sessions,
        name: "sessions",
        category: CommandCategory::Session,
        summary: "Browse, switch, pin, or delete saved sessions",
        shortcut: Some("^S"),
        usage: "/sessions",
        subcommands: &[],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::State,
        name: "state",
        category: CommandCategory::Navigation,
        summary: "Open the state inspector (config, tools, context)",
        shortcut: Some("^B"),
        usage: "/state [config | tools [@skill] | context]",
        subcommands: &[
            SubcommandSpec {
                name: "config",
                summary: "Model, context usage, workspace, and memory overview",
                args: &[],
            },
            SubcommandSpec {
                name: "tools",
                summary: "Active, deferred, and disabled tools (optional @skill preview)",
                args: &[ArgSpec {
                    name: "skill",
                    kind: ArgKind::Skill,
                    required: false,
                    repeatable: false,
                    description: "Preview effective toolset for a skill",
                }],
            },
            SubcommandSpec {
                name: "context",
                summary: "Inspect pages, files, directories, images, videos, and audio in context",
                args: &[],
            },
            SubcommandSpec {
                name: "pinned",
                summary: "Alias for /state context",
                args: &[],
            },
            SubcommandSpec {
                name: "media",
                summary: "Alias for /state context",
                args: &[],
            },
            SubcommandSpec {
                name: "files",
                summary: "Alias for /state context",
                args: &[],
            },
            SubcommandSpec {
                name: "images",
                summary: "Alias for /state context",
                args: &[],
            },
            SubcommandSpec {
                name: "videos",
                summary: "Alias for /state context",
                args: &[],
            },
        ],
        args: &[],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Tools,
        name: "tools",
        category: CommandCategory::Tools,
        summary: "List, activate (+tool/@group), deactivate (-tool/@group), or reset tools",
        shortcut: None,
        usage: "/tools [list | +<name|@group> | -<name|@group> | reset]",
        subcommands: &[
            SubcommandSpec {
                name: "list",
                summary: "List active, deferred, and disabled tools",
                args: &[],
            },
            SubcommandSpec {
                name: "reset",
                summary: "Reset session tool overrides to defaults",
                args: &[],
            },
        ],
        args: &[ArgSpec {
            name: "+name|-name",
            kind: ArgKind::SignedToolOrGroup,
            required: false,
            repeatable: true,
            description: "Activate (+tool / +@group) or deactivate (-tool / -@group)",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Unpin,
        name: "unpin",
        category: CommandCategory::Context,
        summary: "Remove a pinned page from context",
        shortcut: None,
        usage: "/unpin [id | url | all]",
        subcommands: &[],
        args: &[ArgSpec {
            name: "target",
            kind: ArgKind::PinnedPage,
            required: false,
            repeatable: false,
            description: "Pinned page ID, URL, or 'all' (omit for most recent)",
        }],
        submit_on_enter: false,
    },
    CommandSpec {
        command: SlashCommand::Videos,
        name: "videos",
        category: CommandCategory::Navigation,
        summary: "List tracked session videos or open one in the media viewer",
        shortcut: None,
        usage: "/videos [list | v#N | open <v#N>]",
        subcommands: &[
            SubcommandSpec {
                name: "list",
                summary: "List tracked session videos with metadata",
                args: &[],
            },
            SubcommandSpec {
                name: "open",
                summary: "Open a session video in the system viewer",
                args: &[ArgSpec {
                    name: "video",
                    kind: ArgKind::VideoHandle,
                    required: true,
                    repeatable: false,
                    description: "Session video handle (e.g. v#1)",
                }],
            },
        ],
        args: &[ArgSpec {
            name: "v#N",
            kind: ArgKind::VideoHandle,
            required: false,
            repeatable: false,
            description: "Session video handle to open directly",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Audio,
        name: "audio",
        category: CommandCategory::Navigation,
        summary: "List tracked session audio files or play one in the media viewer",
        shortcut: None,
        usage: "/audio [list | a#N | open <a#N>]",
        subcommands: &[
            SubcommandSpec {
                name: "list",
                summary: "List tracked session audio files with metadata",
                args: &[],
            },
            SubcommandSpec {
                name: "open",
                summary: "Play a session audio file in the system viewer",
                args: &[ArgSpec {
                    name: "audio",
                    kind: ArgKind::AudioHandle,
                    required: true,
                    repeatable: false,
                    description: "Session audio handle (e.g. a#1)",
                }],
            },
        ],
        args: &[ArgSpec {
            name: "a#N",
            kind: ArgKind::AudioHandle,
            required: false,
            repeatable: false,
            description: "Session audio handle to play directly",
        }],
        submit_on_enter: true,
    },
    CommandSpec {
        command: SlashCommand::Voice,
        name: "voice",
        category: CommandCategory::Tools,
        summary: "Toggle or configure built-in voice-to-text capture (speaches STT)",
        shortcut: Some("^G"),
        usage: "/voice [on | off | loop | status | submit [on|off] | lang <code>]",
        subcommands: &[
            SubcommandSpec {
                name: "on",
                summary: "Start one-shot voice capture",
                args: &[],
            },
            SubcommandSpec {
                name: "off",
                summary: "Stop active voice capture and release microphone",
                args: &[],
            },
            SubcommandSpec {
                name: "loop",
                summary: "Start continuous listening across utterances",
                args: &[],
            },
            SubcommandSpec {
                name: "status",
                summary: "Show voice config, microphone device, and speaches server health",
                args: &[],
            },
            SubcommandSpec {
                name: "submit",
                summary: "Toggle or set auto-submit for voice transcripts",
                args: &[ArgSpec {
                    name: "mode",
                    kind: ArgKind::Choices(&["on", "off"]),
                    required: false,
                    repeatable: false,
                    description: "Enable or disable auto-submit (omit to toggle)",
                }],
            },
            SubcommandSpec {
                name: "lang",
                summary: "Show or set transcription language (BCP-47 or 'auto')",
                args: &[ArgSpec {
                    name: "code",
                    kind: ArgKind::FreeText,
                    required: false,
                    repeatable: false,
                    description: "Language code (e.g. en, de, auto)",
                }],
            },
        ],
        args: &[],
        submit_on_enter: true,
    },
];

impl SlashCommand {
    pub fn from_name(name: &str) -> Option<Self> {
        COMMAND_SPECS
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
            .map(|s| s.command)
    }

    pub fn spec_by_name(name: &str) -> Option<&'static CommandSpec> {
        COMMAND_SPECS
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
    }
}

/// Parses a leading `/` app-command prefix.
///
/// Rejects `//` (code comments / URLs) and whitespace immediately after `/`
/// so prose like `// note` or `/ something` passes through as normal text.
pub(super) fn parse_slash_command_prefix(raw_prompt: &str) -> Option<&str> {
    let trimmed = raw_prompt.trim();
    if trimmed.starts_with("//") {
        return None;
    }
    let rest = trimmed.strip_prefix('/')?;
    if !rest
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        return None;
    }
    Some(rest)
}
