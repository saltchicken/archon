pub(crate) mod ask_user;
mod audio_gen;
mod audio_ops;
pub(crate) mod birefnet;
pub(crate) mod browser;
mod cargo;
mod clipboard;
mod coerce;
mod comfyui;
pub(crate) use comfyui::create_media_temp_dir;
mod create_file;
mod curl;
pub mod display;
mod dotfiles;
mod edit_file;
pub(crate) mod executor;
mod face;
mod fetch_url;
pub mod fs;
mod git;
mod github_issues;
mod github_repo;
mod image_analyze;
mod image_gen;
mod image_ops;
mod image_ref;
pub mod knowledge;
pub mod loop_guard;
mod lua;
mod manual;
mod memory;
mod notify;
pub(crate) mod onnx;
pub mod plan;
mod process;
mod process_runner;
mod read_file;
mod repo_map;
pub mod review_verdict;
mod save_media;
mod search;
mod segment;
mod session;
mod skill;
mod sqlite;
mod subagent;
mod system;
pub mod tasks;
pub mod todo;
mod tts;
pub(crate) use tts::is_playback_active as is_tts_playback_active;
mod video_gen;
pub(crate) mod video_media;
mod video_ops;

pub use executor::approval::format_approval;
pub use executor::groups::{
    all_group_names, expand_tool_list, expand_tool_spec_checked, format_valid_tools_and_groups,
    is_known_tool_or_group, resolve_tool_group,
};
use executor::load_tools;
pub use executor::utils::path::{canonicalize_workspace_dir, workspace_root_from_config};
pub use manual::{ToolArgSpec, format_manual_tool_call, parse_manual_tool_call, tool_arg_specs};

pub const LOAD_TOOLS_NAME: &str = executor::load_tools::Tool::NAME;
pub const ASK_USER_NAME: &str = ask_user::Tool::NAME;

/// Opt-in tools excluded from `AppSettings::default().enabled_tools`.
/// These tools are only exposed to the model when explicitly added to
/// `enabled_tools` (config, workspace override, profile) or activated via
/// `/tools +<name>`.
pub const OPT_IN_TOOLS: &[&str] = &[process_runner::Tool::NAME];

use crate::attachments::ImageStaging;
use crate::config::{Config, expand_tilde};
use crate::engine::BackgroundTaskSpawner;
use anyhow::{Context, Result, bail};
use globset::GlobSet;
use ignore::{DirEntry, WalkBuilder};
use pathdiff::diff_paths;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use executor::utils::{
    fs::drain_capped,
    path::{
        build_ancestor_dir_globset, build_globset, ensure_ancestor_within_root,
        has_git_dir_component, has_hidden_component, partition_negated_patterns,
        resolve_existing_under, validate_relative_path,
    },
};
use std::{
    collections::HashSet,
    ffi::OsStr,
    fmt::Write as _,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{process::Command, time::timeout};
use tracing::{debug, error, info};

#[cfg(unix)]
use crate::processes::kill_process_group;

const COMMAND_TIMEOUT_SECS: u64 = 30;

struct ManagedChild {
    child: tokio::process::Child,
    #[cfg(unix)]
    pgid: Option<u32>,
}

impl ManagedChild {
    fn new(child: tokio::process::Child) -> Self {
        #[cfg(unix)]
        let pgid = child.id();
        Self {
            child,
            #[cfg(unix)]
            pgid,
        }
    }

    async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        let status = self.child.wait().await;
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            kill_process_group(pgid);
        }
        status
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            kill_process_group(pgid);
        }
    }
}

pub(super) async fn run_captured_command(
    mut cmd: Command,
    program: &str,
    cap: u64,
    timeout_secs: u64,
) -> Result<(Vec<u8>, Vec<u8>, std::process::ExitStatus)> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = ManagedChild::new(
        cmd.spawn()
            .with_context(|| format!("Error executing {program}"))?,
    );
    let stdout = child
        .child
        .stdout
        .take()
        .context("Failed to capture stdout")?;
    let stderr = child
        .child
        .stderr
        .take()
        .context("Failed to capture stderr")?;

    timeout(Duration::from_secs(timeout_secs), async {
        let (r1, r2) = tokio::join!(drain_capped(stdout, cap), drain_capped(stderr, cap));
        let status = child.wait().await?;
        Ok::<_, std::io::Error>((r1?, r2?, status))
    })
    .await
    .map_err(|_| anyhow::anyhow!("Command '{program}' timed out after {timeout_secs} seconds"))?
    .with_context(|| format!("Error reading output from {program}"))
}

const DEFAULT_EXCLUDE_PATTERNS: &[&str] = &[
    "**/.git/**",
    "**/*.venv/**",
    "**/node_modules/**",
    "**/target/**",
    "**/.env*",
    "**/*.pem",
    "**/*.key",
    "**/id_rsa*",
    "**/id_ed25519*",
    "**/secrets.json",
    "**/.ssh/**",
    "**/.gnupg/**",
    "**/.aws/**",
    "**/.kube/**",
    "**/.netrc",
    "**/gh/hosts.yml",
];

/// Shared metadata and display helpers for all tools (blocking and async).
pub trait ToolMeta {
    const NAME: &'static str;
    const DESCRIPTION: &'static str;
    const SUBACTIONS: &'static [&'static str] = &[];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "[key=value | JSON]";
    const SHORT_SUMMARY: &'static str;
    /// Whether unconfigured working-knowledge hooks default `nudge_on_recovery`
    /// to `true` for this tool. Defaults to `true` for domain/external tools
    /// whose error-recovery cycles tend to uncover reusable gotchas; routine
    /// local/plumbing tools override this to `false` to avoid noisy reminders.
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = true;
    type Args: DeserializeOwned + JsonSchema + Send + 'static;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        &[]
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, Value>) {
        if let Some(&k) = Self::positional_keys(token, map)
            .iter()
            .find(|&&k| !map.contains_key(k))
        {
            map.insert(k.into(), Value::String(token.to_string()));
        }
    }

    fn format_approval(
        out: &mut String,
        _args: &Value,
        obj: &serde_json::Map<String, Value>,
        _config: &Config,
        _active_skill: Option<&str>,
    ) {
        executor::approval::format_generic_approval(out, obj);
    }

    /// Extra label shown after the tool name in the conversation header.
    /// Returns `None` for no extra label (default).
    fn header_label(_args: &Value) -> Option<String> {
        None
    }

    /// Format the result body for display in the conversation window.
    /// `result` is already sanitized. Default: "Parameters:" dump + result.
    fn format_result(args: &Value, result: &str, _is_error: bool) -> String {
        display::default_format_result(args, result)
    }

    /// Whether a local-only manual invocation (`:<tool>`, where
    /// `include_in_context == false`) should route successful output to the
    /// Activity/Logs modal and `archon.log` instead of appending a message to
    /// the conversation window. Errors and in-context (`::<tool>`) calls still
    /// appear in the conversation window.
    fn quiet_manual_on_success(_args: &Value) -> bool {
        false
    }
}

pub trait BlockingTool: ToolMeta {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String>;
}

pub trait AsyncTool: ToolMeta {
    fn execute(
        args: Self::Args,
        ctx: &ToolContext,
    ) -> impl std::future::Future<Output = Result<String>> + Send;
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionToolState {
    /// Tools dynamically loaded during this session (via `load_tools` or `/tools +`),
    /// preserved in insertion order for prompt-cache stability and FIFO eviction.
    pub loaded: Vec<String>,
    /// Tools explicitly force-enabled for this session via `/tools +` even if disabled in config.
    pub force_enabled: Vec<String>,
    /// Tools explicitly unloaded/disabled for this session via `/tools -`.
    pub force_disabled: Vec<String>,
}

impl SessionToolState {
    #[cfg(test)]
    pub fn is_loaded(&self, name: &str) -> bool {
        self.loaded.iter().any(|t| t == name)
    }

    pub fn is_force_enabled(&self, name: &str) -> bool {
        self.force_enabled.iter().any(|t| t == name)
    }

    pub fn is_force_disabled(&self, name: &str) -> bool {
        self.force_disabled.iter().any(|t| t == name)
    }

    /// Appends `names` to `loaded` (preserving insertion order) and enforces
    /// `max_loaded_tools` via FIFO eviction of the oldest dynamically loaded
    /// tools. Returns any evicted tool names.
    pub fn apply_loaded(
        &mut self,
        names: &[String],
        core_count: usize,
        max_loaded_tools: usize,
    ) -> Vec<String> {
        for name in names {
            if !self.loaded.iter().any(|t| t == name) {
                self.loaded.push(name.clone());
            }
        }
        let mut evicted = Vec::new();
        if max_loaded_tools > 0 {
            let dynamic_cap = max_loaded_tools.saturating_sub(core_count).max(1);
            while self.loaded.len() > dynamic_cap {
                evicted.push(self.loaded.remove(0));
            }
        }
        evicted
    }

    /// Enables and loads `names` for the current session (via `/tools +`).
    pub fn enable_tools(&mut self, names: &[String], config: &Config) {
        for name in names {
            self.force_disabled.retain(|t| t != name);
            if !is_tool_enabled(name, config) && !self.force_enabled.iter().any(|t| t == name) {
                self.force_enabled.push(name.clone());
            }
            if !is_core_tool(name, config) && !self.loaded.iter().any(|t| t == name) {
                self.loaded.push(name.clone());
            }
        }
    }

    /// Unloads and disables `names` for the current session (via `/tools -`).
    pub fn disable_tools(&mut self, names: &[String]) {
        for name in names {
            self.loaded.retain(|t| t != name);
            self.force_enabled.retain(|t| t != name);
            if !self.force_disabled.iter().any(|t| t == name) {
                self.force_disabled.push(name.clone());
            }
        }
    }

    pub fn reset(&mut self) {
        self.loaded.clear();
        self.force_enabled.clear();
        self.force_disabled.clear();
    }
}

#[derive(Clone)]
pub struct ToolContext {
    pub root: PathBuf,
    pub max_output_size: usize,
    pub active_skill: Option<String>,
    pub session_id: Option<String>,
    pub session_tools: SessionToolState,
    pub config: Config,
    /// Optional handle to the active session's image staging area. Tools that
    /// consume attached images (e.g. `image_gen` edit) query paths lazily via
    /// [`Self::attachment_paths`] so non-image tools incur zero filesystem I/O.
    pub attachments: Option<Arc<ImageStaging>>,
    /// Optional spawner for engine-managed asynchronous background tasks.
    /// `Some` in interactive TUI sessions, `None` in headless CLI,
    /// subagents, hooks, and tests so tools fall back to synchronous execution.
    pub bg_tasks: Option<BackgroundTaskSpawner>,
}

impl ToolContext {
    fn new(
        config: &Config,
        active_skill: Option<&str>,
        session_id: Option<&str>,
        session_tools: &SessionToolState,
        max_output_size: usize,
    ) -> Result<Self> {
        Ok(Self {
            root: workspace_root_from_config(config)?,
            max_output_size,
            active_skill: active_skill.map(String::from),
            session_id: session_id.map(String::from),
            session_tools: session_tools.clone(),
            config: config.clone(),
            attachments: None,
            bg_tasks: None,
        })
    }

    pub fn with_attachments(mut self, attachments: Option<Arc<ImageStaging>>) -> Self {
        self.attachments = attachments;
        self
    }

    pub fn with_bg_tasks(mut self, bg_tasks: Option<BackgroundTaskSpawner>) -> Self {
        self.bg_tasks = bg_tasks;
        self
    }

    /// Returns staged attachment paths sorted oldest-first (most recent last),
    /// running the directory scan on `spawn_blocking` so async tools never
    /// block the Tokio runtime.
    pub async fn attachment_paths(&self) -> Vec<PathBuf> {
        let Some(staging) = self.attachments.clone() else {
            return Vec::new();
        };
        tokio::task::spawn_blocking(move || staging.attachment_paths())
            .await
            .unwrap_or_default()
    }

    /// Canonicalized, existing directories from `app.write_roots` that mutating
    /// tools are explicitly allowed to modify, in addition to CWD (`self.root`).
    pub fn extra_write_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        for s in &self.config.app.write_roots {
            if let Ok(canon) = dunce::canonicalize(expand_tilde(s))
                && canon.is_dir()
                && !roots.contains(&canon)
            {
                roots.push(canon);
            }
        }
        roots
    }

    /// Canonicalized, existing directories the user has explicitly allowed
    /// read tools to access in addition to CWD (`self.root`). Automatically
    /// includes `app.write_roots` so writable directories are always readable.
    pub fn extra_read_roots(&self) -> Vec<PathBuf> {
        let mut roots = self.extra_write_roots();
        for s in &self.config.app.read_roots {
            if let Ok(canon) = dunce::canonicalize(expand_tilde(s))
                && canon.is_dir()
                && !roots.contains(&canon)
            {
                roots.push(canon);
            }
        }
        roots
    }

    /// All writable roots: CWD (`self.root`) plus `app.write_roots`.
    pub fn all_write_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.root.clone()];
        for r in self.extra_write_roots() {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        roots
    }

    /// All readable roots: CWD (`self.root`) plus `app.write_roots`, `app.read_roots`,
    /// and any directories explicitly attached to the active session (`d#N`).
    pub fn all_read_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.root.clone()];
        for r in self.extra_read_roots() {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        if let Some(sid) = self.session_id.as_deref() {
            for r in crate::file_registry::session_read_roots(sid) {
                if !roots.contains(&r) {
                    roots.push(r);
                }
            }
        }
        roots
    }

    /// Returns the most specific (longest-prefix) root in `roots` that contains `canon_path`.
    fn longest_matching_root(roots: &[PathBuf], canon_path: &Path) -> Option<PathBuf> {
        roots
            .iter()
            .filter(|r| canon_path.starts_with(r))
            .max_by_key(|r| r.as_os_str().len())
            .cloned()
    }

    /// Returns the most specific readable root (CWD, `write_roots`, or `read_roots`)
    /// containing `canon_path`, if any.
    pub fn matching_read_root(&self, canon_path: &Path) -> Option<PathBuf> {
        Self::longest_matching_root(&self.all_read_roots(), canon_path)
    }

    /// Returns the most specific writable root (CWD or `write_roots`)
    /// containing `canon_path`, if any.
    pub fn matching_write_root(&self, canon_path: &Path) -> Option<PathBuf> {
        Self::longest_matching_root(&self.all_write_roots(), canon_path)
    }

    /// Returns `true` if `canon_path` is a protected root directory (CWD, any
    /// configured `read_roots`/`write_roots`, `$HOME`, or filesystem root `/`)
    /// that must never be deleted or moved by `fs`.
    pub fn is_protected_root(&self, canon_path: &Path) -> bool {
        if canon_path.parent().is_none() || canon_path == self.root {
            return true;
        }
        if let Some(home) = dirs::home_dir() {
            let canon_home = dunce::canonicalize(&home).unwrap_or(home);
            if canon_path == canon_home {
                return true;
            }
        }
        self.all_read_roots().iter().any(|r| r == canon_path)
    }

    /// Unresolved entries in `app.read_roots` / `app.write_roots`, surfaced in
    /// read rejection messages so a misconfigured entry is not silently ignored.
    fn read_roots_hint(&self) -> Option<String> {
        let unresolved: Vec<&str> = self
            .config
            .app
            .read_roots
            .iter()
            .chain(self.config.app.write_roots.iter())
            .filter(|raw| {
                dunce::canonicalize(expand_tilde(raw))
                    .map(|p| !p.is_dir())
                    .unwrap_or(true)
            })
            .map(String::as_str)
            .collect();
        (!unresolved.is_empty()).then(|| unresolved.join(", "))
    }

    /// Unresolved entries in `app.write_roots`, surfaced in write rejection
    /// messages so a misconfigured entry is not silently ignored.
    fn write_roots_hint(&self) -> Option<String> {
        let unresolved: Vec<&str> = self
            .config
            .app
            .write_roots
            .iter()
            .filter(|raw| {
                dunce::canonicalize(expand_tilde(raw))
                    .map(|p| !p.is_dir())
                    .unwrap_or(true)
            })
            .map(String::as_str)
            .collect();
        (!unresolved.is_empty()).then(|| unresolved.join(", "))
    }

    pub fn validate_scoped_relative_path_under<'a>(
        &self,
        base_root: &Path,
        raw: &'a str,
    ) -> Result<&'a Path> {
        let rel = validate_relative_path(raw)?;
        let target = base_root.join(rel);
        let resolved = ensure_ancestor_within_root(&target, base_root, raw.trim())?;
        let skip_hidden = base_root != self.root;
        self.ensure_not_excluded_under_opts(&target, base_root, skip_hidden)?;
        self.ensure_not_excluded_under_opts(&resolved, base_root, skip_hidden)?;
        Ok(rel)
    }

    fn resolve_under_base(
        &self,
        base_root: &Path,
        raw: &str,
        escape_label: &str,
    ) -> Result<PathBuf> {
        let trimmed = raw.trim();
        let neg_ancestors = self.build_neg_exclude_ancestor_globset()?;
        if !trimmed.is_empty() && trimmed != "." {
            let rel = validate_relative_path(trimmed)?;
            let target = base_root.join(rel);
            if !(target.is_dir() && neg_ancestors.is_match(rel)) {
                self.ensure_not_excluded_under(&target, base_root)?;
            }
        }
        let canon = resolve_existing_under(base_root, raw, escape_label)?;
        let canon_rel = diff_paths(&canon, base_root).unwrap_or_else(|| canon.clone());
        if !(canon.is_dir() && neg_ancestors.is_match(&canon_rel)) {
            self.ensure_not_excluded_under(&canon, base_root)?;
        }
        Ok(canon)
    }

    pub fn check_rel_path_allowed(
        &self,
        rel: &Path,
        exclude_set: &GlobSet,
        neg_exclude_set: &GlobSet,
    ) -> Result<()> {
        self.check_rel_path_allowed_impl(rel, exclude_set, neg_exclude_set, false)
    }

    /// Variant of [`Self::check_rel_path_allowed`] for paths under explicitly
    /// configured `read_roots` / `write_roots`. Skips the hidden-file check
    /// because the root is an explicit permission grant — dot-named files and
    /// directories under the root are accessible without `app.allow_hidden`.
    /// The `.git` and exclude-pattern checks (including sensitive paths like
    /// `.ssh`, `.gnupg`, `.aws`, `.env*`, keys) still apply.
    pub fn check_rel_path_allowed_read_root(
        &self,
        rel: &Path,
        exclude_set: &GlobSet,
        neg_exclude_set: &GlobSet,
    ) -> Result<()> {
        self.check_rel_path_allowed_impl(rel, exclude_set, neg_exclude_set, true)
    }

    fn check_rel_path_allowed_impl(
        &self,
        rel: &Path,
        exclude_set: &GlobSet,
        neg_exclude_set: &GlobSet,
        skip_hidden: bool,
    ) -> Result<()> {
        if rel.as_os_str().is_empty() || rel == Path::new(".") {
            return Ok(());
        }
        if has_git_dir_component(rel) {
            bail!(
                "Security violation: '{}' matches an excluded pattern",
                rel.display()
            );
        }
        if neg_exclude_set.is_match(rel) {
            return Ok(());
        }
        if !skip_hidden && !self.config.app.allow_hidden && has_hidden_component(rel) {
            bail!(
                "Security violation: '{}' is a hidden file or directory (set `app.allow_hidden = true` in config.toml to allow access)",
                rel.display()
            );
        }
        if rel
            .ancestors()
            .any(|p| !p.as_os_str().is_empty() && exclude_set.is_match(p))
        {
            bail!(
                "Security violation: '{}' matches an excluded pattern",
                rel.display()
            );
        }
        Ok(())
    }

    pub fn ensure_not_excluded_under_opts(
        &self,
        path: &Path,
        base_root: &Path,
        skip_hidden: bool,
    ) -> Result<()> {
        let rel = diff_paths(path, base_root).unwrap_or_else(|| path.to_path_buf());
        let (exclude_set, neg_exclude_set) = self.build_exclude_globsets(&[], true)?;
        self.check_rel_path_allowed_impl(&rel, &exclude_set, &neg_exclude_set, skip_hidden)
    }

    pub fn ensure_not_excluded_under(&self, path: &Path, base_root: &Path) -> Result<()> {
        self.ensure_not_excluded_under_opts(path, base_root, false)
    }

    pub fn ensure_not_excluded(&self, canon_path: &Path) -> Result<()> {
        self.ensure_not_excluded_under(canon_path, &self.root)
    }

    /// Resolves an existing path under CWD, `app.write_roots`, `app.read_roots`,
    /// or the active skill directory, returning `(matched_root, canonical_path)`.
    pub fn resolve_readable_path_with_root(&self, raw: &str) -> Result<(PathBuf, PathBuf)> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("Security violation: path cannot be empty");
        }

        // Resolve session-attached file/directory handles (`f#N`, `d#N`, `d#N/subpath`).
        if let Some(sid) = self.session_id.as_deref()
            && let Some(resolved) = crate::file_registry::resolve_handle(sid, trimmed)?
        {
            return Ok(resolved);
        }

        let expanded = expand_tilde(trimmed);
        let is_absolute = expanded.is_absolute();
        let candidate = if is_absolute {
            expanded
        } else {
            self.root.join(validate_relative_path(trimmed)?)
        };

        if !candidate.exists() {
            bail!("Target path does not exist: '{trimmed}'");
        }
        let canon = dunce::canonicalize(&candidate)?;

        // Check explicitly configured extra roots (read_roots + write_roots) first
        // if canon is not inside self.root, or pick the longest matching root.
        if let Some(root) = self.matching_read_root(&canon) {
            if root == self.root {
                let neg_ancestors = self.build_neg_exclude_ancestor_globset()?;
                if !is_absolute {
                    let cand_rel =
                        diff_paths(&candidate, &self.root).unwrap_or_else(|| candidate.clone());
                    if !(candidate.is_dir() && neg_ancestors.is_match(&cand_rel)) {
                        self.ensure_not_excluded(&candidate)?;
                    }
                }
                let canon_rel = diff_paths(&canon, &self.root).unwrap_or_else(|| canon.clone());
                if !(canon.is_dir() && neg_ancestors.is_match(&canon_rel)) {
                    self.ensure_not_excluded(&canon)?;
                }
                return Ok((root, canon));
            }
            // Matched an explicit `read_roots` or `write_roots` entry.
            let rel = diff_paths(&canon, &root).unwrap_or_else(|| canon.clone());
            let (exclude_set, neg_exclude_set) = self.build_exclude_globsets(&[], true)?;
            self.check_rel_path_allowed_read_root(&rel, &exclude_set, &neg_exclude_set)?;
            return Ok((root, canon));
        }

        if let Some(sid) = self.session_id.as_deref()
            && canon.is_file()
            && (crate::file_registry::is_session_allowed_file_path(sid, &canon)
                || crate::external_files::is_session_allowed_media_path(sid, &canon))
        {
            let root = canon.parent().unwrap_or(&canon).to_path_buf();
            return Ok((root, canon));
        }

        let skills_root = expand_tilde(&self.config.app.skills_dir);
        let canon_skills = dunce::canonicalize(&skills_root).unwrap_or(skills_root);

        if canon.starts_with(&canon_skills) {
            let allowed = self
                .active_skill
                .as_deref()
                .and_then(|name| crate::skills::find_skill(&self.config, name))
                .is_some_and(|s| {
                    s.all_dirs().filter(|d| d.is_dir()).any(|dir| {
                        let abs_dir = if dir.is_absolute() {
                            dir.to_path_buf()
                        } else {
                            self.root.join(dir)
                        };
                        let canon_dir = dunce::canonicalize(&abs_dir).unwrap_or(abs_dir);
                        canon.starts_with(&canon_dir)
                    })
                });

            if !allowed {
                bail!(
                    "Security violation: cannot read skill file '{trimmed}' because its skill is not active."
                );
            }
            return Ok((canon_skills, canon));
        }

        let base_err = format!(
            "Security violation: '{trimmed}' escapes current directory and configured read_roots/write_roots"
        );
        if is_absolute && let Some(hint) = self.read_roots_hint() {
            bail!("{base_err} (unresolved `app.read_roots`/`app.write_roots` entries: {hint})");
        }
        bail!("{base_err}");
    }

    pub fn resolve_readable_path(&self, raw: &str) -> Result<PathBuf> {
        Ok(self.resolve_readable_path_with_root(raw)?.1)
    }

    /// Resolves a readable directory (or file target) for listing (`fs:list`),
    /// treating empty or `"."` as CWD (`self.root`), and allowing paths under
    /// CWD, `app.read_roots`, or `app.write_roots`.
    pub fn resolve_readable_dir_with_root(&self, raw: &str) -> Result<(PathBuf, PathBuf)> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "." {
            return Ok((self.root.clone(), self.root.clone()));
        }
        self.resolve_readable_path_with_root(trimmed)
    }

    /// Resolves an existing path that may be mutated (under CWD or `app.write_roots`),
    /// returning `(matched_write_root, canonical_path)`.
    pub fn resolve_existing_writable_path_with_root(
        &self,
        raw: &str,
    ) -> Result<(PathBuf, PathBuf)> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("Security violation: path cannot be empty");
        }

        let expanded = expand_tilde(trimmed);
        let is_absolute = expanded.is_absolute();
        let candidate = if is_absolute {
            expanded
        } else {
            self.root.join(validate_relative_path(trimmed)?)
        };

        if !candidate.exists() {
            bail!("Target path does not exist: '{trimmed}'");
        }
        let canon = dunce::canonicalize(&candidate)?;

        let Some(root) = self.matching_write_root(&canon) else {
            let base_err = format!(
                "Security violation: '{trimmed}' is outside current directory and configured write_roots"
            );
            if is_absolute && let Some(hint) = self.write_roots_hint() {
                bail!("{base_err} (unresolved `app.write_roots` entries: {hint})");
            }
            bail!("{base_err}");
        };

        if root == self.root {
            if !is_absolute {
                self.ensure_not_excluded(&candidate)?;
            }
            self.ensure_not_excluded(&canon)?;
        } else {
            let rel = diff_paths(&canon, &root).unwrap_or_else(|| canon.clone());
            let (exclude_set, neg_exclude_set) = self.build_exclude_globsets(&[], true)?;
            self.check_rel_path_allowed_read_root(&rel, &exclude_set, &neg_exclude_set)?;
        }

        Ok((root, canon))
    }

    pub fn resolve_existing_writable_path(&self, raw: &str) -> Result<PathBuf> {
        Ok(self.resolve_existing_writable_path_with_root(raw)?.1)
    }

    pub fn resolve_new_path(&self, raw: &str) -> Result<PathBuf> {
        let (resolved, _) = self.resolve_writable_path(raw, false)?;
        Ok(resolved)
    }

    /// Resolves a new or overwritable path under CWD or `app.write_roots`,
    /// returning `(matched_write_root, resolved_path, already_existed)`.
    pub fn resolve_writable_path_with_root(
        &self,
        raw: &str,
        overwrite: bool,
    ) -> Result<(PathBuf, PathBuf, bool)> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("Security violation: path cannot be empty");
        }

        let expanded = expand_tilde(trimmed);
        let is_absolute = expanded.is_absolute();
        let candidate = if is_absolute {
            if expanded
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                bail!("Security violation: path traversal blocked for '{trimmed}'");
            }
            expanded
        } else {
            self.root.join(validate_relative_path(trimmed)?)
        };

        let exists = candidate.exists() || candidate.symlink_metadata().is_ok();
        if exists {
            if candidate.is_dir() {
                bail!("Target path is a directory, not a file: {trimmed}");
            }
            if !overwrite {
                bail!(
                    "File already exists: {trimmed}. Use edit_file for targeted changes, or pass `overwrite: true` to replace the entire file."
                );
            }
        }

        let Some(existing_anc) = candidate
            .ancestors()
            .find(|p| p.exists() || p.symlink_metadata().is_ok())
        else {
            bail!("Security violation: '{trimmed}' has no existing ancestor directory");
        };
        let canon_anc = dunce::canonicalize(existing_anc)?;
        let Some(matched_root) = self.matching_write_root(&canon_anc) else {
            let base_err = format!(
                "Security violation: '{trimmed}' is outside current directory and configured write_roots"
            );
            if is_absolute && let Some(hint) = self.write_roots_hint() {
                bail!("{base_err} (unresolved `app.write_roots` entries: {hint})");
            }
            bail!("{base_err}");
        };

        let resolved = match candidate.strip_prefix(existing_anc) {
            Ok(rem) if !rem.as_os_str().is_empty() => canon_anc.join(rem),
            _ => canon_anc,
        };
        if resolved.is_dir() {
            bail!("Target path is a directory, not a file: {trimmed}");
        }

        if matched_root == self.root {
            if !is_absolute {
                self.ensure_not_excluded(&candidate)?;
            }
            self.ensure_not_excluded(&resolved)?;
        } else {
            self.ensure_not_excluded_under_opts(&resolved, &matched_root, true)?;
        }

        Ok((matched_root, resolved, exists))
    }

    pub fn resolve_writable_path(&self, raw: &str, overwrite: bool) -> Result<(PathBuf, bool)> {
        let (_, resolved, exists) = self.resolve_writable_path_with_root(raw, overwrite)?;
        Ok((resolved, exists))
    }

    /// Resolves an optional working directory (`dir`/`cwd`) for command-running
    /// tools (`git`, `cargo`, `lua`, `process_runner`). Defaults to CWD when
    /// omitted or `"."`. Validates against `write_roots` when `require_write`
    /// is true, or `read_roots` (which includes `write_roots`) otherwise.
    pub fn resolve_command_dir(
        &self,
        raw_dir: Option<&str>,
        require_write: bool,
    ) -> Result<PathBuf> {
        let Some(trimmed) = raw_dir
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != ".")
        else {
            return Ok(self.root.clone());
        };
        let canon = if require_write {
            self.resolve_existing_writable_path(trimmed)?
        } else {
            self.resolve_readable_path(trimmed)?
        };
        if !canon.is_dir() {
            bail!("Target directory is not a directory: '{trimmed}'");
        }
        Ok(canon)
    }

    pub fn resolve_scan_roots(
        &self,
        target_path: &str,
        escape_label: &str,
    ) -> Result<(PathBuf, PathBuf)> {
        let trimmed = target_path.trim();
        if let Some(sid) = self.session_id.as_deref()
            && !trimmed.is_empty()
            && let Some(resolved) = crate::file_registry::resolve_handle(sid, trimmed)?
        {
            return Ok(resolved);
        }

        // Allow searching an explicitly-configured extra root (read_roots or
        // write_roots), session-attached directory/file, or CWD by passing its
        // absolute or `~/` path as `path`.
        let expanded = expand_tilde(trimmed);
        if expanded.is_absolute()
            && let Ok(canon) = dunce::canonicalize(&expanded)
        {
            if let Some(root) = self.matching_read_root(&canon) {
                // When scanning inside an extra root (not CWD), anchor `base_root`
                // at the matched root so `diff_paths(scan_root, base_root)` stays
                // non-empty for both single-file and directory targets.
                // When scanning inside CWD and `git_root` is enabled, keep `.git`
                // anchoring consistent with relative scans.
                if root != self.root {
                    return Ok((root, canon));
                }
                let base_root = if self.config.app.git_root {
                    canon
                        .ancestors()
                        .find(|a| a.join(".git").exists())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| self.root.clone())
                } else {
                    self.root.clone()
                };
                let base_root = dunce::canonicalize(&base_root).unwrap_or(base_root);
                return Ok((base_root, canon));
            }
            if let Some(sid) = self.session_id.as_deref()
                && canon.is_file()
                && crate::file_registry::is_session_allowed_file_path(sid, &canon)
            {
                let root = canon.parent().unwrap_or(&canon).to_path_buf();
                return Ok((root, canon));
            }
        }

        let base_root = if self.config.app.git_root {
            self.root
                .ancestors()
                .find(|a| a.join(".git").exists())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| self.root.clone())
        } else {
            self.root.clone()
        };
        let base_root = dunce::canonicalize(&base_root).unwrap_or(base_root);
        let scan_root = match self.resolve_under_base(&base_root, target_path, escape_label) {
            Ok(scan_root) => scan_root,
            Err(err) => {
                if expanded.is_absolute()
                    && let Some(hint) = self.read_roots_hint()
                {
                    bail!("{err} (unresolved `app.read_roots`/`app.write_roots` entries: {hint})");
                }
                return Err(err);
            }
        };
        Ok((base_root, scan_root))
    }

    pub fn build_walker(&self, scan_root: &Path) -> impl Iterator<Item = DirEntry> {
        let use_git_ignore = self.config.app.git_root;
        let allow_hidden = self.config.app.allow_hidden;
        let has_neg_exclude = self
            .config
            .app
            .exclude
            .iter()
            .any(|p| p.trim().starts_with('!'));
        let prune_hidden = !allow_hidden && !has_neg_exclude;
        let in_git_repo = scan_root.ancestors().any(|a| a.join(".git").exists());

        let mut builder = WalkBuilder::new(scan_root);
        builder
            .hidden(false)
            .git_ignore(use_git_ignore)
            .git_global(use_git_ignore)
            .git_exclude(use_git_ignore);
        if use_git_ignore && !in_git_repo {
            // Honor `.gitignore` even outside a git repository, without
            // leaking unrelated `.gitignore` files from ancestor directories.
            builder.require_git(false).parents(false);
        }
        builder
            .filter_entry(move |entry| {
                if entry.depth() == 0 {
                    return true;
                }
                let name = entry.file_name();
                if name == ".git" {
                    return false;
                }
                if prune_hidden && name.as_encoded_bytes().first() == Some(&b'.') {
                    return false;
                }
                true
            })
            .build()
            .flatten()
    }

    pub fn build_exclude_globsets(
        &self,
        call_exclude: &[String],
        allow_recursive_shorthand: bool,
    ) -> Result<(GlobSet, GlobSet)> {
        let (neg_cfg, pos_cfg) =
            partition_negated_patterns(self.config.app.exclude.iter().map(String::as_str));
        let (_, pos_call) = partition_negated_patterns(call_exclude.iter().map(String::as_str));
        let pos_patterns: Vec<String> = DEFAULT_EXCLUDE_PATTERNS
            .iter()
            .map(|&s| String::from(s))
            .chain(pos_cfg)
            .chain(pos_call)
            .collect();
        Ok((
            build_globset(&pos_patterns, allow_recursive_shorthand)?,
            build_globset(&neg_cfg, allow_recursive_shorthand)?,
        ))
    }

    pub fn build_neg_exclude_ancestor_globset(&self) -> Result<GlobSet> {
        let (neg_cfg, _) =
            partition_negated_patterns(self.config.app.exclude.iter().map(String::as_str));
        build_ancestor_dir_globset(&neg_cfg)
    }

    pub fn walk_filtered_files<I, F>(
        &self,
        base_root: &Path,
        scan_root: &Path,
        include_patterns: &[String],
        call_exclude: &[String],
        walker: I,
        mut format_rel: F,
    ) -> Result<Vec<(PathBuf, String)>>
    where
        I: IntoIterator<Item = DirEntry>,
        F: FnMut(&Path) -> String,
    {
        let include_set = (!include_patterns.is_empty())
            .then(|| build_globset(include_patterns, true))
            .transpose()?;
        let (exclude_set, neg_exclude_set) = self.build_exclude_globsets(call_exclude, true)?;
        let neg_ancestors = self.build_neg_exclude_ancestor_globset()?;

        if scan_root != base_root {
            let rel = diff_paths(scan_root, base_root).unwrap_or_else(|| scan_root.to_path_buf());
            if !(scan_root.is_dir() && neg_ancestors.is_match(&rel)) {
                self.check_rel_path_allowed(&rel, &exclude_set, &neg_exclude_set)?;
            }
        }
        if scan_root.is_file() {
            let rel = diff_paths(scan_root, base_root).unwrap_or_else(|| scan_root.to_path_buf());
            return Ok(vec![(scan_root.to_path_buf(), format_rel(&rel))]);
        }

        let mut files = Vec::new();
        for entry in walker {
            if files.len() >= self.config.app.max_files {
                break;
            }
            let path = entry.path();
            if !path.is_file() || has_git_dir_component(path) {
                continue;
            }
            let Some(relative) = diff_paths(path, base_root) else {
                continue;
            };
            if self
                .check_rel_path_allowed(&relative, &exclude_set, &neg_exclude_set)
                .is_err()
                || include_set
                    .as_ref()
                    .is_some_and(|inc| !inc.is_match(&relative))
            {
                continue;
            }
            files.push((path.to_path_buf(), format_rel(&relative)));
        }

        files.sort_by(|a, b| a.1.cmp(&b.1));
        Ok(files)
    }

    pub fn walk_workspace_files(
        &self,
        base_root: &Path,
        scan_root: &Path,
        include_patterns: &[String],
        call_exclude: &[String],
    ) -> Result<Vec<(PathBuf, String)>> {
        self.walk_filtered_files(
            base_root,
            scan_root,
            include_patterns,
            call_exclude,
            self.build_walker(scan_root),
            |rel| rel.to_string_lossy().into_owned(),
        )
    }

    pub async fn run_command<I, S>(&self, program: &str, args: I, empty_msg: &str) -> Result<String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.run_command_in_with_timeout(&self.root, program, args, empty_msg, COMMAND_TIMEOUT_SECS)
            .await
    }

    pub async fn run_command_in<I, S>(
        &self,
        dir: &Path,
        program: &str,
        args: I,
        empty_msg: &str,
    ) -> Result<String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.run_command_in_with_timeout(dir, program, args, empty_msg, COMMAND_TIMEOUT_SECS)
            .await
    }

    pub async fn run_command_in_with_timeout<I, S>(
        &self,
        dir: &Path,
        program: &str,
        args: I,
        empty_msg: &str,
        timeout_secs: u64,
    ) -> Result<String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut cmd = Command::new(program);
        cmd.current_dir(dir).args(args);
        let cap = (self.max_output_size as u64).saturating_add(1);
        let (out_bytes, err_bytes, status) =
            run_captured_command(cmd, program, cap, timeout_secs).await?;

        let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
        if !err_bytes.is_empty() {
            if !combined.is_empty() {
                combined.push('\n');
            }
            // Only label stderr on failure: a non-zero exit means the
            // stderr text is the actual error and must not be mistaken for
            // the command's output. Successful commands (e.g. git push
            // printing "Everything up-to-date") write informational
            // messages to stderr, so merge them without a label.
            if !status.success() {
                combined.push_str("[STDERR]\n");
            }
            combined.push_str(&String::from_utf8_lossy(&err_bytes));
        }
        if !status.success() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            match status.code() {
                Some(code) => combined.push_str(&format!("[Exit code: {code}]")),
                None => combined.push_str("[Process terminated by signal]"),
            }
        }

        Ok(if combined.trim().is_empty() {
            empty_msg.to_string()
        } else {
            combined
        })
    }
}

pub(crate) use coerce::parse_args;

fn auto_schema<T: JsonSchema>(name: &str, description: &str) -> Value {
    let mut parameters = serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null);
    if let Some(obj) = parameters.as_object_mut() {
        obj.remove("$schema");
        obj.remove("title");
    }
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    })
}

async fn run_blocking<T: BlockingTool>(json_args: &Value, ctx: ToolContext) -> Result<String> {
    let args: T::Args = parse_args(json_args, T::NAME)?;
    tokio::task::spawn_blocking(move || T::execute(args, &ctx))
        .await
        .map_err(|e| anyhow::anyhow!("Tool task panicked: {e}"))?
}

async fn run_async<T: AsyncTool>(json_args: &Value, ctx: &ToolContext) -> Result<String> {
    let args: T::Args = parse_args(json_args, T::NAME)?;
    T::execute(args, ctx).await
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub function: ToolFunction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: Value,
}

pub fn call_signature(call: &ToolCall) -> String {
    let name = call.function.name.as_str();
    let sub = if !tool_subactions(name).is_empty() {
        let raw = call
            .function
            .arguments
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        match (name, raw) {
            ("skill", "edit" | "update") => "modify",
            ("memory", "get") => "read",
            ("memory", "delete" | "rm") => "remove",
            ("dotfiles", "revert" | "checkout") => "restore",
            (_, r) => r,
        }
    } else {
        ""
    };

    if sub.is_empty() {
        name.to_string()
    } else {
        format!("{name}:{sub}")
    }
}

pub fn format_call_summary(call: &ToolCall) -> String {
    let sig = call_signature(call);
    let Some(obj) = call
        .function
        .arguments
        .as_object()
        .filter(|o| !o.is_empty())
    else {
        return sig;
    };
    let has_sub = sig.contains(':');
    let kvs: Vec<String> = obj
        .iter()
        .filter(|(k, _)| !(has_sub && k.as_str() == "action"))
        .map(|(k, v)| match v.as_str() {
            Some(s) => format!("{k}={s}"),
            None => format!("{k}={v}"),
        })
        .collect();
    if kvs.is_empty() {
        sig
    } else {
        format!("{sig} ({})", kvs.join(", "))
    }
}

/// Parses a leading manual tool sigil (`:` for local, `::` for +CTX).
///
/// Rejects `:::`, leading whitespace, and non-identifier starts (e.g. `:)` or
/// `:3`) so emoticons and ordinary prose pass through as normal prompts.
pub fn parse_colon_tool_prefix(raw_prompt: &str) -> Option<(bool, &str)> {
    let trimmed = raw_prompt.trim();
    if trimmed.starts_with(":::") {
        return None;
    }
    let (include_in_context, rest) = if let Some(r) = trimmed.strip_prefix("::") {
        (true, r)
    } else {
        (false, trimmed.strip_prefix(':')?)
    };
    if !rest
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        return None;
    }
    Some((include_in_context, rest))
}

pub fn canonical_tool_name(raw_name: &str) -> Option<&'static str> {
    let name = raw_name.trim();
    if name.eq_ignore_ascii_case(LOAD_TOOLS_NAME) {
        return Some(LOAD_TOOLS_NAME);
    }
    ALL_TOOL_NAMES
        .iter()
        .copied()
        .find(|&candidate| candidate.eq_ignore_ascii_case(name))
}

pub fn is_known_tool_token(token: &str) -> bool {
    let base = token.split_once(':').map_or(token, |(name, _)| name);
    canonical_tool_name(base).is_some()
}

pub fn matching_tool_triggers(prefix_mark: &str, query: &str) -> Vec<String> {
    let lower = query.to_ascii_lowercase();
    if let Some((tool_part, sub_part)) = lower.split_once(':') {
        let Some(canonical) = canonical_tool_name(tool_part) else {
            return Vec::new();
        };
        return tool_subactions(canonical)
            .iter()
            .filter(|&&act| act.starts_with(sub_part))
            .map(|&act| format!("{prefix_mark}{canonical}:{act}"))
            .collect();
    }

    let mut matches: Vec<String> = std::iter::once(&LOAD_TOOLS_NAME)
        .chain(ALL_TOOL_NAMES.iter())
        .filter(|&&name| name.starts_with(&lower))
        .map(|&name| format!("{prefix_mark}{name}"))
        .collect();
    matches.sort();
    matches.dedup();
    matches
}

fn push_unique_string(vec: &mut Vec<String>, item: &str) {
    if !vec.iter().any(|existing| existing == item) {
        vec.push(item.to_string());
    }
}

pub(crate) fn auto_approve_rule_covers(broad: &str, target: &str) -> bool {
    if broad == "*" || broad.eq_ignore_ascii_case(target) {
        return true;
    }
    let broad_tool = broad.strip_suffix(":*").unwrap_or(broad);
    let target_tool = target.split_once(':').map_or(target, |(t, _)| t);
    (!broad.contains(':') || broad.ends_with(":*")) && broad_tool.eq_ignore_ascii_case(target_tool)
}

pub(crate) fn apply_positive_auto_approve(
    merged: &mut Vec<String>,
    excluded: &mut Vec<String>,
    rule: &str,
) {
    let r = rule.trim();
    if r.is_empty() {
        return;
    }
    if r == "*" {
        push_unique_string(merged, "*");
        excluded.clear();
        return;
    }
    push_unique_string(merged, r);
    excluded.retain(|ex| !auto_approve_rule_covers(r, ex));
}

pub(crate) fn apply_negative_auto_approve(
    merged: &mut Vec<String>,
    excluded: &mut Vec<String>,
    neg: &str,
) {
    let n = neg.trim();
    if n.is_empty() {
        return;
    }
    if n == "*" {
        merged.retain(|r| r != "*");
        excluded.retain(|ex| merged.iter().any(|m| auto_approve_rule_covers(m, ex)));
        return;
    }
    merged.retain(|r| !auto_approve_rule_covers(n, r));
    excluded.retain(|ex| !auto_approve_rule_covers(n, ex));
    let canonical_ex = n.strip_suffix(":*").unwrap_or(n);
    if merged
        .iter()
        .any(|m| auto_approve_rule_covers(m, canonical_ex))
    {
        push_unique_string(excluded, canonical_ex);
    }
}

pub fn auto_approve_match_specificity(call: &ToolCall, rule: &str) -> Option<u8> {
    let r = rule.trim();
    if r.is_empty() {
        return None;
    }
    let name = call.function.name.as_str();
    let sig = call_signature(call);

    if r == "*" {
        Some(1)
    } else if r.eq_ignore_ascii_case(&sig) {
        Some(3)
    } else if r.eq_ignore_ascii_case(name) {
        // When `sig != name`, the call has a subaction, so bare `name` matches the whole tool family.
        Some(if sig == name { 3 } else { 2 })
    } else if let Some(p) = r.strip_suffix(":*")
        && (name.eq_ignore_ascii_case(p)
            || sig
                .split_once(':')
                .is_some_and(|(tool, _)| tool.eq_ignore_ascii_case(p)))
    {
        Some(2)
    } else {
        None
    }
}

/// Evaluates separate positive and negative auto-approve rule iterators by max specificity.
/// Exact signatures (3) beat tool wildcards (2) and `*` (1); ties fail closed (deny).
pub fn auto_approve_allows_with_exclusions<'a, P, N>(
    call: &ToolCall,
    positive: P,
    negative: N,
) -> bool
where
    P: IntoIterator<Item = &'a str>,
    N: IntoIterator<Item = &'a str>,
{
    let Some(incl) = positive
        .into_iter()
        .filter_map(|r| auto_approve_match_specificity(call, r))
        .max()
    else {
        return false;
    };
    let excl = negative
        .into_iter()
        .filter_map(|r| auto_approve_match_specificity(call, r))
        .max();
    excl.is_none_or(|e| incl > e)
}

/// Evaluates a flat list of auto-approve rules (supporting `!rule` negation) by max specificity.
/// Exact signatures win over wildcards regardless of order; ties fail closed and negation-only
/// lists return `false`.
pub fn is_auto_approved<'a, I>(call: &ToolCall, rules: I) -> bool
where
    I: IntoIterator<Item = &'a str>,
{
    let mut incl: Option<u8> = None;
    let mut excl: Option<u8> = None;
    for raw in rules {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(neg) = trimmed.strip_prefix('!') {
            if let Some(spec) = auto_approve_match_specificity(call, neg) {
                excl = Some(excl.map_or(spec, |cur| cur.max(spec)));
            }
        } else if let Some(spec) = auto_approve_match_specificity(call, trimmed) {
            incl = Some(incl.map_or(spec, |cur| cur.max(spec)));
        }
    }
    incl.is_some_and(|i| excl.is_none_or(|e| i > e))
}

pub fn is_tool_enabled(name: &str, config: &Config) -> bool {
    let default_enabled = ALL_TOOL_NAMES.iter().any(|&t| t.eq_ignore_ascii_case(name))
        && !OPT_IN_TOOLS.iter().any(|&t| t.eq_ignore_ascii_case(name));
    crate::config::tool_list_contains_with_default(
        &config.app.enabled_tools,
        name,
        &config.tool_groups,
        default_enabled,
    )
}

pub fn is_core_tool(name: &str, config: &Config) -> bool {
    let default_core = crate::config::DEFAULT_CORE_TOOLS
        .iter()
        .any(|&t| t.eq_ignore_ascii_case(name));
    crate::config::tool_list_contains_with_default(
        &config.app.core_tools,
        name,
        &config.tool_groups,
        default_core,
    )
}

pub fn is_tool_session_enabled(
    name: &str,
    config: &Config,
    session_tools: &SessionToolState,
) -> bool {
    if session_tools.is_force_disabled(name) {
        return false;
    }
    session_tools.is_force_enabled(name) || is_tool_enabled(name, config)
}

pub fn is_tool_enabled_for_turn(
    name: &str,
    config: &Config,
    session_tools: &SessionToolState,
    active_skill: Option<&str>,
) -> bool {
    if name == LOAD_TOOLS_NAME {
        return ALL_TOOL_NAMES
            .iter()
            .any(|&t| is_tool_enabled_for_turn(t, config, session_tools, active_skill));
    }
    if !is_tool_session_enabled(name, config, session_tools) {
        return false;
    }
    let Some(skill) = active_skill.and_then(|s| crate::skills::find_skill(config, s)) else {
        return true;
    };
    skill.allows_tool(name)
}

/// Snapshot of tool availability for a single turn, consolidating the
/// `(config, session_tools, active_skill)` parameter triple into a single
/// receiver so callers read as `TurnToolSet::new(...).core()` instead of
/// threading three arguments through every function.
pub struct TurnToolSet<'a> {
    config: &'a Config,
    session_tools: &'a SessionToolState,
    active_skill: Option<&'a str>,
}

impl<'a> TurnToolSet<'a> {
    pub fn new(
        config: &'a Config,
        session_tools: &'a SessionToolState,
        active_skill: Option<&'a str>,
    ) -> Self {
        Self {
            config,
            session_tools,
            active_skill,
        }
    }

    fn filter_all<F: Fn(&str) -> bool>(&self, extra: F) -> Vec<String> {
        ALL_TOOL_NAMES
            .iter()
            .filter(|&&name| {
                is_tool_enabled_for_turn(name, self.config, self.session_tools, self.active_skill)
                    && extra(name)
            })
            .map(|&name| name.to_string())
            .collect()
    }

    /// All tools enabled for this turn in canonical order.
    pub fn enabled(&self) -> Vec<String> {
        self.filter_all(|_| true)
    }

    /// Regular tools immediately active without `load_tools`:
    /// turn-eligible `core_tools` plus any tools explicitly declared by an active skill.
    pub fn core(&self) -> Vec<String> {
        let skill = self
            .active_skill
            .and_then(|s| crate::skills::find_skill(self.config, s));
        self.filter_all(|name| {
            is_core_tool(name, self.config)
                || skill.is_some_and(|s| s.explicitly_declares_tool(name))
        })
    }

    /// All tools whose schemas are active: core + loaded in insertion order.
    pub fn active(&self) -> Vec<String> {
        let mut active = self.core();
        for loaded in &self.session_tools.loaded {
            if is_tool_enabled_for_turn(loaded, self.config, self.session_tools, self.active_skill)
                && !active.iter().any(|a| a == loaded)
            {
                active.push(loaded.clone());
            }
        }
        active
    }

    /// Enabled non-core tools in canonical order (for `<deferred_tools>` catalog).
    pub fn deferred_catalog(&self) -> Vec<String> {
        let core = self.core();
        self.filter_all(|name| !core.iter().any(|c| c == name))
    }

    /// Enabled tools not yet active (available via `load_tools`).
    pub fn deferred(&self) -> Vec<String> {
        let active = self.active();
        self.filter_all(|name| !active.iter().any(|a| a == name))
    }

    /// Ordered tool names for schema emission (core → load_tools → loaded).
    pub fn schema_names(&self) -> Vec<String> {
        let mut names = self.core();
        if !self.deferred_catalog().is_empty() {
            names.push(LOAD_TOOLS_NAME.to_string());
        }
        for loaded in &self.session_tools.loaded {
            if is_tool_enabled_for_turn(loaded, self.config, self.session_tools, self.active_skill)
                && !names.iter().any(|a| a == loaded)
            {
                names.push(loaded.clone());
            }
        }
        names
    }

    /// JSON schemas for all active tools this turn.
    pub fn schemas(&self) -> Vec<Value> {
        schemas_for_tool_names(&self.schema_names())
    }
}

macro_rules! register_tools {
    ($( $kind:ident : $mod:ident ),* $(,)?) => {
        pub const ALL_TOOL_NAMES: &[&str] = &[ $( $mod::Tool::NAME ),* ];

        pub fn tool_subactions(tool_name: &str) -> &'static [&'static str] {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@subactions load_tools),
                $( $mod::Tool::NAME => register_tools!(@subactions $mod), )*
                _ => &[],
            }
        }

        pub fn tool_param_hint(tool_name: &str) -> &'static str {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@param_hint load_tools),
                $( $mod::Tool::NAME => register_tools!(@param_hint $mod), )*
                _ => "[key=value | JSON]",
            }
        }

        /// Concise one-line summary for each tool, used in the `<deferred_tools>` catalog.
        pub fn tool_short_summary(tool_name: &str) -> &'static str {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@short_summary load_tools),
                $( $mod::Tool::NAME => register_tools!(@short_summary $mod), )*
                _ => "Built-in tool.",
            }
        }

        /// Returns whether an unconfigured tool defaults `nudge_on_recovery` to `true`.
        #[must_use]
        pub fn tool_nudge_on_recovery_by_default(tool_name: &str) -> bool {
            let trimmed = tool_name.trim();
            if trimmed.eq_ignore_ascii_case(LOAD_TOOLS_NAME) {
                return register_tools!(@nudge_on_recovery load_tools);
            }
            $(
                if trimmed.eq_ignore_ascii_case($mod::Tool::NAME) {
                    return register_tools!(@nudge_on_recovery $mod);
                }
            )*
            false
        }

        pub(super) fn tool_default_action(tool_name: &str) -> Option<&'static str> {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@default_action load_tools),
                $( $mod::Tool::NAME => register_tools!(@default_action $mod), )*
                _ => None,
            }
        }

        pub(super) fn apply_positional_manual_arg(
            tool_name: &str,
            token: &str,
            map: &mut serde_json::Map<String, Value>,
        ) {
            match tool_name {
                LOAD_TOOLS_NAME => {
                    register_tools!(@apply_positional load_tools, token, map)
                }
                $( $mod::Tool::NAME => register_tools!(@apply_positional $mod, token, map), )*
                _ => {}
            }
        }

        pub(super) fn format_tool_approval_body(
            tool_name: &str,
            out: &mut String,
            args: &Value,
            obj: &serde_json::Map<String, Value>,
            config: &Config,
            active_skill: Option<&str>,
        ) {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(
                    @format_approval load_tools, out, args, obj, config, active_skill
                ),
                $( $mod::Tool::NAME => register_tools!(
                    @format_approval $mod, out, args, obj, config, active_skill
                ), )*
                _ => executor::approval::format_generic_approval(out, obj),
            }
        }

        pub fn tool_header_label(tool_name: &str, args: &Value) -> Option<String> {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@header_label load_tools)(args),
                $( $mod::Tool::NAME => register_tools!(@header_label $mod)(args), )*
                _ => None,
            }
        }

        pub fn tool_quiet_manual_on_success(tool_name: &str, args: &Value) -> bool {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@quiet_manual_on_success load_tools)(args),
                $( $mod::Tool::NAME => register_tools!(@quiet_manual_on_success $mod)(args), )*
                _ => false,
            }
        }

        pub fn tool_format_result(
            tool_name: &str,
            args: &Value,
            result: &str,
            is_error: bool,
        ) -> String {
            match tool_name {
                LOAD_TOOLS_NAME => register_tools!(@format_result load_tools)(args, result, is_error),
                $( $mod::Tool::NAME => register_tools!(@format_result $mod)(args, result, is_error), )*
                _ => display::default_format_result(args, result),
            }
        }

        pub fn tool_schema_by_name(name: &str) -> Option<Value> {
            match name {
                LOAD_TOOLS_NAME => Some(register_tools!(@schema load_tools)),
                $( $mod::Tool::NAME => Some(register_tools!(@schema $mod)), )*
                _ => None,
            }
        }

        pub fn schemas_for_tool_names(tool_names: &[String]) -> Vec<Value> {
            tool_names
                .iter()
                .filter_map(|name| tool_schema_by_name(name))
                .collect()
        }

        pub fn deserialize_tool_args(name: &str, args: &Value) -> Result<()> {
            match name {
                LOAD_TOOLS_NAME => {
                    let _: register_tools!(@args_ty load_tools) =
                        parse_args(args, LOAD_TOOLS_NAME)?;
                    Ok(())
                }
                $( $mod::Tool::NAME => {
                    let _: register_tools!(@args_ty $mod) = parse_args(args, $mod::Tool::NAME)?;
                    Ok(())
                } )*
                _ => bail!("Unknown tool: '{name}'"),
            }
        }

        async fn dispatch_tool(
            name: &str,
            args: &Value,
            env: ToolExecEnv<'_>,
            max_output_size: usize,
            filter: ToolFilter,
        ) -> Result<(String, Option<knowledge::LoadedToolBriefs>)> {
            let allowed = match filter {
                ToolFilter::Turn => is_tool_enabled_for_turn(
                    name,
                    env.config,
                    env.session_tools,
                    env.active_skill,
                ),
                ToolFilter::Enabled => is_tool_enabled(name, env.config),
                ToolFilter::Manual => name == LOAD_TOOLS_NAME || ALL_TOOL_NAMES.contains(&name),
            };
            if !allowed {
                bail!("Unknown tool: '{name}'");
            }
            let ctx = ToolContext::new(
                env.config,
                env.active_skill,
                env.session_id,
                env.session_tools,
                max_output_size,
            )?
            .with_attachments(env.attachments.cloned())
            .with_bg_tasks(env.bg_tasks.cloned());
            if name == LOAD_TOOLS_NAME {
                let parsed: load_tools::LoadToolsArgs = parse_args(args, LOAD_TOOLS_NAME)?;
                let injected = env.injected_knowledge_sources.cloned();
                let exec = tokio::task::spawn_blocking(move || {
                    load_tools::execute_with_briefs(parsed, &ctx, injected.as_ref())
                })
                .await
                .map_err(|e| anyhow::anyhow!("Tool task panicked: {e}"))??;
                return Ok((exec.output, Some(exec.briefs)));
            }
            if name == knowledge::Tool::NAME {
                let parsed: knowledge::KnowledgeArgs =
                    parse_args(args, knowledge::Tool::NAME)?;
                let out = knowledge::execute_with_injected_sources(
                    parsed,
                    &ctx,
                    env.injected_knowledge_sources,
                )
                .await?;
                return Ok((out, None));
            }
            let out = match name {
                $( $mod::Tool::NAME => register_tools!(@run $kind, $mod::Tool, args, ctx), )*
                _ => bail!("Unknown tool: '{name}'"),
            }?;
            Ok((out, None))
        }
    };
    (@subactions $mod:ident) => {
        <$mod::Tool as ToolMeta>::SUBACTIONS
    };
    (@default_action $mod:ident) => {
        <$mod::Tool as ToolMeta>::DEFAULT_ACTION
    };
    (@param_hint $mod:ident) => {
        <$mod::Tool as ToolMeta>::PARAM_HINT
    };
    (@short_summary $mod:ident) => {
        <$mod::Tool as ToolMeta>::SHORT_SUMMARY
    };
    (@nudge_on_recovery $mod:ident) => {
        <$mod::Tool as ToolMeta>::NUDGE_ON_RECOVERY_BY_DEFAULT
    };
    (@apply_positional $mod:ident, $token:ident, $map:ident) => {
        <$mod::Tool as ToolMeta>::apply_positional_arg($token, $map)
    };
    (@format_approval $mod:ident, $out:ident, $args:ident, $obj:ident, $config:ident, $active_skill:ident) => {
        <$mod::Tool as ToolMeta>::format_approval($out, $args, $obj, $config, $active_skill)
    };
    (@header_label $mod:ident) => {
        <$mod::Tool as ToolMeta>::header_label
    };
    (@quiet_manual_on_success $mod:ident) => {
        <$mod::Tool as ToolMeta>::quiet_manual_on_success
    };
    (@format_result $mod:ident) => {
        <$mod::Tool as ToolMeta>::format_result
    };
    (@schema $mod:ident) => {
        auto_schema::<<$mod::Tool as ToolMeta>::Args>($mod::Tool::NAME, $mod::Tool::DESCRIPTION)
    };
    (@args_ty $mod:ident) => {
        <$mod::Tool as ToolMeta>::Args
    };
    (@run blocking, $tool:ty, $args:ident, $ctx:ident) => {
        run_blocking::<$tool>($args, $ctx).await
    };
    (@run async, $tool:ty, $args:ident, $ctx:ident) => {
        run_async::<$tool>($args, &$ctx).await
    };
}

register_tools! {
    blocking: ask_user,
    async: audio_gen,
    async: audio_ops,
    async: browser,
    async: cargo,
    blocking: clipboard,
    async: comfyui,
    blocking: create_file,
    blocking: dotfiles,
    blocking: edit_file,
    async: face,
    async: fetch_url,
    async: curl,
    blocking: fs,
    async: git,
    async: github_repo,
    async: github_issues,
    async: image_analyze,
    async: image_gen,
    blocking: image_ops,
    async: knowledge,
    async: lua,
    blocking: memory,
    async: notify,
    blocking: plan,
    async: process,
    async: process_runner,
    blocking: read_file,
    blocking: repo_map,
    blocking: review_verdict,
    async: save_media,
    blocking: search,
    async: segment,
    blocking: session,
    blocking: skill,
    blocking: sqlite,
    async: subagent,
    async: system,
    blocking: todo,
    async: tts,
    async: video_gen,
    async: video_ops,
}

#[derive(Debug, Clone)]
pub struct ToolExecutionOutput {
    pub truncated_output: String,
    pub full_output: String,
    pub raw_bytes: usize,
    pub truncated: bool,
    pub is_error: bool,
    /// Structured working-knowledge brief metadata produced by `load_tools`
    /// so `CoreEngine` records exact briefed tools and inlined source IDs
    /// without re-querying SQLite.
    pub surfaced_briefs: Option<knowledge::LoadedToolBriefs>,
}

impl ToolExecutionOutput {
    pub fn error(msg: String) -> Self {
        let raw_bytes = msg.len();
        Self {
            truncated_output: msg.clone(),
            full_output: msg,
            raw_bytes,
            truncated: false,
            is_error: true,
            surfaced_briefs: None,
        }
    }
}

fn truncate_at_limit(mut out: String, limit: usize) -> (String, bool) {
    let truncated = out.len() > limit;
    if truncated {
        let failure_marker = knowledge::extract_trailing_failure_marker(&out).map(str::to_string);
        let truncate_at = out.floor_char_boundary(limit);
        let dropped = out.len() - truncate_at;
        out.truncate(truncate_at);
        if let Some(marker) = failure_marker {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&marker);
        }
        let _ = write!(
            out,
            "\n\n[TRUNCATED: Output exceeded the {limit} byte limit — {dropped} bytes were dropped. Content is incomplete.]"
        );
    }
    (out, truncated)
}

fn package_tool_output(raw: String, max_size: usize, full_cap: usize) -> ToolExecutionOutput {
    let raw_bytes = raw.len();
    let (full_output, _) = truncate_at_limit(raw.clone(), full_cap);
    let (truncated_output, truncated) = truncate_at_limit(raw, max_size);
    ToolExecutionOutput {
        truncated_output,
        full_output,
        raw_bytes,
        truncated,
        is_error: false,
        surfaced_briefs: None,
    }
}

pub async fn run_manual_command(
    program: &str,
    args: &[String],
    config: &Config,
    max_size: usize,
    full_cap: usize,
) -> ToolExecutionOutput {
    let capture_limit = full_cap.max(max_size);
    let empty_tools = SessionToolState::default();
    let ctx = match ToolContext::new(config, None, None, &empty_tools, capture_limit) {
        Ok(c) => c,
        Err(e) => {
            return ToolExecutionOutput::error(format!("Error resolving workspace root: {e:#}"));
        }
    };

    match ctx
        .run_command(program, args, "(Command completed with no output)")
        .await
    {
        Ok(out) => package_tool_output(out, max_size, full_cap),
        Err(e) => ToolExecutionOutput::error(format!("Error: {e:#}")),
    }
}

static EMPTY_SESSION_TOOLS: SessionToolState = SessionToolState {
    loaded: Vec::new(),
    force_enabled: Vec::new(),
    force_disabled: Vec::new(),
};

/// Shared execution environment passed into [`execute`], [`execute_erased`],
/// [`execute_hook`], and [`execute_manual`].
#[derive(Clone, Copy)]
pub struct ToolExecEnv<'a> {
    pub config: &'a Config,
    pub active_skill: Option<&'a str>,
    pub session_id: Option<&'a str>,
    pub session_tools: &'a SessionToolState,
    pub max_size: usize,
    pub full_cap: usize,
    pub attachments: Option<&'a Arc<ImageStaging>>,
    pub bg_tasks: Option<&'a BackgroundTaskSpawner>,
    pub injected_knowledge_sources: Option<&'a HashSet<String>>,
}

impl<'a> ToolExecEnv<'a> {
    pub fn new(config: &'a Config, max_size: usize, full_cap: usize) -> Self {
        Self {
            config,
            active_skill: None,
            session_id: None,
            session_tools: &EMPTY_SESSION_TOOLS,
            max_size,
            full_cap,
            attachments: None,
            bg_tasks: None,
            injected_knowledge_sources: None,
        }
    }

    pub fn with_active_skill(mut self, active_skill: Option<&'a str>) -> Self {
        self.active_skill = active_skill;
        self
    }

    pub fn with_session_id(mut self, session_id: Option<&'a str>) -> Self {
        self.session_id = session_id;
        self
    }

    pub fn with_session_tools(mut self, session_tools: &'a SessionToolState) -> Self {
        self.session_tools = session_tools;
        self
    }

    pub fn with_attachments(mut self, attachments: Option<&'a Arc<ImageStaging>>) -> Self {
        self.attachments = attachments;
        self
    }

    pub fn with_bg_tasks(mut self, bg_tasks: Option<&'a BackgroundTaskSpawner>) -> Self {
        self.bg_tasks = bg_tasks;
        self
    }

    pub fn with_injected_knowledge_sources(
        mut self,
        injected_knowledge_sources: Option<&'a HashSet<String>>,
    ) -> Self {
        self.injected_knowledge_sources = injected_knowledge_sources;
        self
    }
}

#[derive(Clone, Copy)]
enum ToolFilter {
    Turn,
    Enabled,
    Manual,
}

async fn lookup_tool_error_hints_async(
    config: &Config,
    tool_name: &str,
    error_text: &str,
    extra_collections: Vec<String>,
) -> Option<String> {
    let settings = config.knowledge.clone();
    let tool = tool_name.to_string();
    let err = error_text.to_string();
    tokio::task::spawn_blocking(move || {
        knowledge::format_tool_error_hints_with_extra_collections(
            &settings,
            &tool,
            &err,
            &extra_collections,
        )
    })
    .await
    .ok()
    .flatten()
}

async fn execute_with_filter(
    call: &ToolCall,
    env: ToolExecEnv<'_>,
    filter: ToolFilter,
) -> ToolExecutionOutput {
    let name = &call.function.name;
    let args = &call.function.arguments;
    let capture_limit = env.full_cap.max(env.max_size);
    // Structured inspection and budgeting tools (`read_file`, `search`, `repo_map`,
    // `session`, `knowledge`, `load_tools`) paginate or budget cleanly within
    // `max_size` so they never get sliced mid-line or trigger truncation modals.
    let tool_output_budget = if matches!(
        name.as_str(),
        "read_file" | "search" | "repo_map" | "session" | "knowledge" | "load_tools"
    ) {
        env.max_size
    } else {
        capture_limit
    };
    let skill_knowledge_collections = if matches!(filter, ToolFilter::Turn) {
        crate::skills::active_skill_knowledge_collections(env.config, env.active_skill)
    } else {
        Vec::new()
    };
    let should_lookup_error = matches!(filter, ToolFilter::Turn)
        && env
            .config
            .knowledge
            .should_lookup_error_for_tool(name, !skill_knowledge_collections.is_empty())
        && is_tool_enabled_for_turn(
            knowledge::Tool::NAME,
            env.config,
            env.session_tools,
            env.active_skill,
        );
    info!("Executing tool: {name}");
    debug!("Tool arguments: {args}");

    match Box::pin(dispatch_tool(name, args, env, tool_output_budget, filter)).await {
        Ok((out, surfaced_briefs)) => {
            let soft_failed =
                should_lookup_error && knowledge::output_indicates_failure(&out, false);
            let error_hint = if soft_failed {
                lookup_tool_error_hints_async(env.config, name, &out, skill_knowledge_collections)
                    .await
            } else {
                None
            };
            let mut packaged = package_tool_output(out, env.max_size, env.full_cap);
            packaged.surfaced_briefs = surfaced_briefs;
            if let Some(hint) = error_hint {
                let _ = write!(packaged.truncated_output, "\n\n{hint}");
                let _ = write!(packaged.full_output, "\n\n{hint}");
            }
            info!(
                "Tool '{name}' executed successfully. Raw bytes: {}, Truncated: {}",
                packaged.raw_bytes, packaged.truncated
            );
            debug!(
                "Tool output snippet: {}",
                packaged
                    .truncated_output
                    .replace('\n', " ")
                    .chars()
                    .take(200)
                    .collect::<String>()
            );
            packaged
        }
        Err(e) => {
            error!("Tool '{name}' failed: {e:#}");
            let mut err_msg = format!("Error: {e:#}");
            if should_lookup_error
                && let Some(hint) = lookup_tool_error_hints_async(
                    env.config,
                    name,
                    &err_msg,
                    skill_knowledge_collections,
                )
                .await
            {
                let _ = write!(err_msg, "\n\n{hint}");
            }
            ToolExecutionOutput::error(err_msg)
        }
    }
}

pub async fn execute(call: &ToolCall, env: ToolExecEnv<'_>) -> ToolExecutionOutput {
    execute_with_filter(call, env, ToolFilter::Turn).await
}

/// Type-erased variant of [`execute`] for callers that are themselves tools
/// (e.g. `subagent` dispatching other tools, including itself, through the
/// same dispatcher). Boxing the future breaks the otherwise infinite
/// recursive async type (`E0391` cycle) created by that self-reference.
pub fn execute_erased<'a>(
    call: &'a ToolCall,
    env: ToolExecEnv<'a>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ToolExecutionOutput> + Send + 'a>> {
    Box::pin(execute_with_filter(call, env, ToolFilter::Turn))
}

pub async fn execute_hook(call: &ToolCall, env: ToolExecEnv<'_>) -> ToolExecutionOutput {
    let hook_env = ToolExecEnv {
        session_tools: &EMPTY_SESSION_TOOLS,
        ..env
    };
    execute_with_filter(call, hook_env, ToolFilter::Enabled).await
}

pub async fn execute_manual(call: &ToolCall, env: ToolExecEnv<'_>) -> ToolExecutionOutput {
    execute_with_filter(call, env, ToolFilter::Manual).await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{Command, SessionToolState, ToolContext, diff_paths};
    use crate::config::Config;
    use std::path::Path;

    fn test_tool_ctx(config: &Config) -> ToolContext {
        ToolContext::new(config, None, None, &SessionToolState::default(), 1024).unwrap()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_captured_command_drains_chatty_output_without_deadlock() {
        // `head -c 2MiB /dev/zero` writes ~2 MiB to stdout, then exits. With a
        // small cap, the old stop-at-cap behavior left the child blocked writing
        // to a full pipe, so `child.wait()` hung until the timeout fired (a
        // spurious timeout + SIGKILL of a command that was still progressing).
        // Draining each stream to EOF lets it finish cleanly while we retain only
        // the first `cap` bytes.
        let mut cmd = Command::new("head");
        cmd.arg("-c").arg("2097152").arg("/dev/zero");

        let cap: u64 = 1024;
        let (out, _err, status) = super::run_captured_command(cmd, "head", cap, 10)
            .await
            .expect("chatty command must complete, not time out");
        assert!(status.success(), "head should exit successfully");
        assert_eq!(out.len() as u64, cap, "output must be truncated to cap");
    }

    #[test]
    fn read_root_file_search_anchors_base_root_to_read_root() {
        // Keep the `TempDir` guard alive so the directory is not deleted.
        let root_dir = tempfile::tempdir().unwrap();
        let read_root = dunce::canonicalize(root_dir.path()).unwrap();
        let file = read_root.join("dep.rs");
        std::fs::write(&file, "fn hello() {}\n").unwrap();

        let mut config = Config::default();
        config.app.read_roots = vec![read_root.to_string_lossy().into_owned()];
        let ctx = test_tool_ctx(&config);

        // A single file under a read root must resolve with a non-empty relative
        // path: `base_root` anchors at the read root, not the file itself.
        let (base_root, scan_root) = ctx
            .resolve_scan_roots(&file.to_string_lossy(), "label")
            .unwrap();
        assert_eq!(scan_root, dunce::canonicalize(&file).unwrap());
        assert_eq!(
            diff_paths(&scan_root, &base_root).as_deref(),
            Some(Path::new("dep.rs"))
        );

        // A directory target still resolves (base_root == scan_root == the root).
        let (base_root, scan_root) = ctx
            .resolve_scan_roots(&read_root.to_string_lossy(), "label")
            .unwrap();
        assert_eq!(base_root, scan_root);
        assert_eq!(base_root, read_root);
    }

    #[test]
    fn read_file_via_read_root_succeeds() {
        let root_dir = tempfile::tempdir().unwrap();
        let read_root = dunce::canonicalize(root_dir.path()).unwrap();
        let f = read_root.join("lib.rs");
        std::fs::write(&f, "pub fn x() {}\n").unwrap();

        let mut config = Config::default();
        config.app.read_roots = vec![read_root.to_string_lossy().into_owned()];
        let ctx = test_tool_ctx(&config);

        let resolved = ctx.resolve_readable_path(f.to_str().unwrap()).unwrap();
        assert_eq!(resolved, f);
    }

    #[tokio::test]
    async fn execute_surfaces_full_cause_chain_for_invalid_args() {
        let config = Config::default();
        let call = super::ToolCall {
            function: super::ToolFunction {
                name: "cargo".to_string(),
                arguments: serde_json::json!({
                    "action": "fmt",
                    "check": true
                }),
            },
            thought_signature: None,
        };
        let out = super::execute(&call, super::ToolExecEnv::new(&config, 4096, 16384)).await;
        assert!(out.is_error);
        assert!(
            out.truncated_output
                .contains("Invalid arguments provided to cargo"),
            "unexpected output: {}",
            out.truncated_output
        );
        assert!(
            out.truncated_output.contains("unknown field `check`"),
            "expected root cause in output, got: {}",
            out.truncated_output
        );
    }

    #[test]
    fn read_file_hidden_file_in_read_root_allowed() {
        let root_dir = tempfile::tempdir().unwrap();
        let read_root = dunce::canonicalize(root_dir.path()).unwrap();
        // Create a hidden subdirectory with a file inside it.
        let hidden_dir = read_root.join(".secret");
        std::fs::create_dir(&hidden_dir).unwrap();
        let secret = hidden_dir.join("credentials.txt");
        std::fs::write(&secret, "token=abc\n").unwrap();

        let mut config = Config::default();
        config.app.read_roots = vec![read_root.to_string_lossy().into_owned()];
        config.app.allow_hidden = false;
        let ctx = test_tool_ctx(&config);

        // `read_roots` is an explicit permission grant, so hidden files under
        // the root are readable even without `app.allow_hidden`.
        let resolved = ctx.resolve_readable_path(secret.to_str().unwrap()).unwrap();
        assert_eq!(resolved, secret);
    }

    #[test]
    fn read_file_hidden_file_in_read_root_allowed_when_configured() {
        let root_dir = tempfile::tempdir().unwrap();
        let read_root = dunce::canonicalize(root_dir.path()).unwrap();
        let hidden_dir = read_root.join(".secret");
        std::fs::create_dir(&hidden_dir).unwrap();
        let secret = hidden_dir.join("credentials.txt");
        std::fs::write(&secret, "token=abc\n").unwrap();

        let mut config = Config::default();
        config.app.read_roots = vec![read_root.to_string_lossy().into_owned()];
        config.app.allow_hidden = true;
        let ctx = test_tool_ctx(&config);

        let resolved = ctx.resolve_readable_path(secret.to_str().unwrap()).unwrap();
        assert_eq!(resolved, secret);
    }

    #[test]
    fn file_outside_all_read_roots_is_rejected() {
        let outside_dir = tempfile::tempdir().unwrap();
        let outside_file = dunce::canonicalize(outside_dir.path())
            .unwrap()
            .join("dep.rs");
        std::fs::write(&outside_file, "x\n").unwrap();

        let other_dir = tempfile::tempdir().unwrap();
        let other_root = dunce::canonicalize(other_dir.path()).unwrap();
        let mut config = Config::default();
        config.app.read_roots = vec![other_root.to_string_lossy().into_owned()];
        let ctx = test_tool_ctx(&config);

        let err = ctx
            .resolve_scan_roots(&outside_file.to_string_lossy(), "label")
            .unwrap_err();
        assert!(
            err.to_string().contains("relative") || err.to_string().contains("Security violation"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn read_file_secret_pattern_in_read_root_blocked() {
        let root_dir = tempfile::tempdir().unwrap();
        let read_root = dunce::canonicalize(root_dir.path()).unwrap();
        // `secrets.json` matches DEFAULT_EXCLUDE_PATTERNS: it must stay blocked
        // under a read root exactly as it does inside the workspace.
        let secret = read_root.join("secrets.json");
        std::fs::write(&secret, "{}\n").unwrap();

        let mut config = Config::default();
        config.app.read_roots = vec![read_root.to_string_lossy().into_owned()];
        config.app.allow_hidden = false;
        let ctx = test_tool_ctx(&config);

        let err = ctx
            .resolve_readable_path(secret.to_str().unwrap())
            .unwrap_err();
        assert!(
            err.to_string().contains("excluded pattern"),
            "unexpected error: {err}"
        );

        // Sensitive home-directory paths (.ssh, .gnupg, .aws, .kube, .netrc, id_ed25519)
        // must also be blocked inside configured read_roots / write_roots.
        for rel in [
            ".ssh/config",
            ".ssh/id_ed25519",
            ".gnupg/secring.gpg",
            ".aws/credentials",
            ".kube/config",
            ".netrc",
            "gh/hosts.yml",
        ] {
            let p = read_root.join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&p, "sensitive").unwrap();
            let err = ctx.resolve_readable_path(p.to_str().unwrap()).unwrap_err();
            assert!(
                err.to_string().contains("excluded pattern"),
                "expected {rel} to be blocked, got: {err}"
            );
        }
    }

    #[test]
    fn write_roots_implies_read_and_supports_fs_create_edit_and_root_guard() {
        use super::BlockingTool as _;
        let cwd_dir = tempfile::tempdir().unwrap();
        let ro_dir = tempfile::tempdir().unwrap();
        let rw_dir = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();

        let cwd = dunce::canonicalize(cwd_dir.path()).unwrap();
        let ro = dunce::canonicalize(ro_dir.path()).unwrap();
        let rw = dunce::canonicalize(rw_dir.path()).unwrap();
        let outside = dunce::canonicalize(outside_dir.path()).unwrap();

        std::fs::write(ro.join("ref.txt"), "reference data\n").unwrap();
        std::fs::write(outside.join("nope.txt"), "blocked\n").unwrap();

        let mut config = Config {
            workspace: Some(cwd.to_string_lossy().into_owned()),
            ..Config::default()
        };
        config.app.read_roots = vec![ro.to_string_lossy().into_owned()];
        config.app.write_roots = vec![rw.to_string_lossy().into_owned()];
        let ctx = test_tool_ctx(&config);

        // 1. write_roots implies read access (no need to duplicate in read_roots).
        let new_file = rw.join("sub/hello.txt");
        let create_res = super::create_file::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "file_path": new_file.to_string_lossy(),
                "content": "hello world\n"
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert!(create_res.contains("Successfully created"), "{create_res}");
        assert_eq!(
            ctx.resolve_readable_path(new_file.to_str().unwrap())
                .unwrap(),
            new_file
        );

        // 2. edit_file works in write_roots, rejected in read_roots and outside.
        super::edit_file::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "file_path": new_file.to_string_lossy(),
                "edits": [{ "search_string": "world", "replace_string": "archon" }]
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&new_file).unwrap(),
            "hello archon\n"
        );

        assert!(
            super::edit_file::Tool::execute(
                serde_json::from_value(serde_json::json!({
                    "file_path": ro.join("ref.txt").to_string_lossy(),
                    "edits": [{ "search_string": "reference", "replace_string": "hacked" }]
                }))
                .unwrap(),
                &ctx,
            )
            .is_err()
        );

        // 3. fs:list works in BOTH read_roots and write_roots, rejected outside.
        let list_ro = super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "list",
                "path": ro.to_string_lossy()
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert!(list_ro.contains("ref.txt"), "{list_ro}");

        let list_rw = super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "list",
                "path": rw.to_string_lossy()
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert!(list_rw.contains("sub"), "{list_rw}");

        assert!(
            super::fs::Tool::execute(
                serde_json::from_value(serde_json::json!({
                    "action": "list",
                    "path": outside.to_string_lossy()
                }))
                .unwrap(),
                &ctx,
            )
            .is_err()
        );

        // 4. fs:copy from read_root into write_root succeeds; fs:rename from read_root fails.
        let copied = rw.join("copied_ref.txt");
        super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "copy",
                "path": ro.join("ref.txt").to_string_lossy(),
                "destination": copied.to_string_lossy()
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&copied).unwrap(),
            "reference data\n"
        );

        assert!(
            super::fs::Tool::execute(
                serde_json::from_value(serde_json::json!({
                    "action": "rename",
                    "path": ro.join("ref.txt").to_string_lossy(),
                    "destination": rw.join("stolen.txt").to_string_lossy()
                }))
                .unwrap(),
                &ctx,
            )
            .is_err()
        );

        // 5. fs:rename & fs:remove inside write_root succeed, but removing a configured root is blocked!
        let moved = rw.join("moved_ref.txt");
        super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "rename",
                "path": copied.to_string_lossy(),
                "destination": moved.to_string_lossy()
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert!(moved.exists());

        super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "remove",
                "path": moved.to_string_lossy()
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap();
        assert!(!moved.exists());

        let rm_root_err = super::fs::Tool::execute(
            serde_json::from_value(serde_json::json!({
                "action": "remove",
                "path": rw.to_string_lossy(),
                "recursive": true
            }))
            .unwrap(),
            &ctx,
        )
        .unwrap_err();
        assert!(
            rm_root_err.to_string().contains("protected root"),
            "expected protected root guard, got: {rm_root_err}"
        );

        // 6. resolve_command_dir enforces read vs write roots.
        assert_eq!(
            ctx.resolve_command_dir(Some(ro.to_str().unwrap()), false)
                .unwrap(),
            ro
        );
        assert!(
            ctx.resolve_command_dir(Some(ro.to_str().unwrap()), true)
                .is_err()
        );
        assert_eq!(
            ctx.resolve_command_dir(Some(rw.to_str().unwrap()), true)
                .unwrap(),
            rw
        );
        assert!(
            ctx.resolve_command_dir(Some(outside.to_str().unwrap()), false)
                .is_err()
        );
    }

    #[test]
    fn unresolved_read_root_hint_surfaces_in_rejection() {
        // Non-hidden prefix: tempdir's default `.tmp*` name would trip the
        // hidden-file policy before reaching the workspace-escape check.
        let base = tempfile::Builder::new()
            .prefix("archon_root_")
            .tempdir()
            .unwrap();
        let broken = base.path().join("missing-root");
        let mut config = Config::default();
        config.app.read_roots = vec![broken.to_string_lossy().into_owned()];
        let ctx = test_tool_ctx(&config);

        // `read_file`: an absolute path outside the workspace is rejected, and
        // the misconfigured entry is named in the message.
        let msg = ctx
            .resolve_readable_path(base.path().to_str().unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            msg.contains("escapes current directory"),
            "unexpected error: {msg}"
        );
        assert!(msg.contains("`app.read_roots`"), "unexpected error: {msg}");
        assert!(msg.contains("missing-root"), "unexpected error: {msg}");

        // `write_roots`: unresolved entries surface in write rejections too.
        config.app.write_roots = vec![broken.to_string_lossy().into_owned()];
        let ctx_w = test_tool_ctx(&config);
        let wmsg = ctx_w
            .resolve_writable_path(&base.path().join("new.txt").to_string_lossy(), false)
            .unwrap_err()
            .to_string();
        assert!(
            wmsg.contains("`app.write_roots`"),
            "unexpected error: {wmsg}"
        );
        assert!(wmsg.contains("missing-root"), "unexpected error: {wmsg}");

        // `search`: the same path must get the same actionable hint instead of
        // just "path must be relative".
        let msg = ctx
            .resolve_scan_roots(base.path().to_str().unwrap(), "label")
            .unwrap_err()
            .to_string();
        assert!(msg.contains("relative"), "unexpected error: {msg}");
        assert!(msg.contains("missing-root"), "unexpected error: {msg}");
    }

    #[test]
    fn all_registered_tools_have_dedicated_summaries() {
        for &tool in super::ALL_TOOL_NAMES {
            assert_ne!(
                super::tool_short_summary(tool),
                "Built-in tool.",
                "tool '{tool}' should have a dedicated one-line summary"
            );
        }
    }

    #[test]
    fn schemas_for_turn_keeps_load_tools_append_only_for_non_core_tools() {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "edit_file".into(),
            "git".into(),
            "cargo".into(),
        ];
        cfg.app.core_tools = vec!["read_file".into(), "edit_file".into()];

        let mut session_tools = SessionToolState::default();

        let schema_names = |cfg: &Config, st: &SessionToolState, skill: Option<&str>| {
            super::TurnToolSet::new(cfg, st, skill)
                .schemas()
                .into_iter()
                .map(|s| s["function"]["name"].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };

        // Turn 1: core_tools + load_tools (git & cargo are deferred).
        let t1 = schema_names(&cfg, &session_tools, None);
        assert_eq!(t1, vec!["edit_file", "read_file", "load_tools"]);

        // Turn 2: load `git` -> append-only after `load_tools`, `cargo` still deferred.
        session_tools.apply_loaded(&["git".into()], 2, cfg.app.max_loaded_tools);
        let t2 = schema_names(&cfg, &session_tools, None);
        assert_eq!(t2, vec!["edit_file", "read_file", "load_tools", "git"]);
        // Prompt-cache stability: prefix of Turn 2 matches Turn 1 verbatim.
        assert_eq!(&t2[..t1.len()], &t1[..]);

        // Turn 3: load `cargo` -> `load_tools` stays in place so declarations remain
        // strictly append-only across `load_tools` calls for prompt-cache stability.
        session_tools.apply_loaded(&["cargo".into()], 2, cfg.app.max_loaded_tools);
        let t3 = schema_names(&cfg, &session_tools, None);
        assert_eq!(
            t3,
            vec!["edit_file", "read_file", "load_tools", "git", "cargo"]
        );
        assert_eq!(&t3[..t2.len()], &t2[..]);
        assert!(
            super::TurnToolSet::new(&cfg, &session_tools, None)
                .deferred()
                .is_empty()
        );

        // When `core_tools = ["*"]`, all enabled tools are active and `load_tools` is omitted.
        cfg.app.core_tools = vec!["*".into()];
        let all_core = schema_names(&cfg, &SessionToolState::default(), None);
        assert_eq!(all_core, vec!["cargo", "edit_file", "git", "read_file"]);
    }

    #[test]
    fn active_skill_declared_tools_bypass_deferred_loading() {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "git".into(),
            "cargo".into(),
            "sqlite".into(),
        ];
        cfg.app.core_tools = vec!["read_file".into()];

        let explicit_skill = crate::skills::parse_skill_markdown(
            "+++\nname = \"git-cargo\"\ntools = [\"git\", \"cargo\"]\n+++\nUse git and cargo.",
            Path::new("/tmp/git-cargo"),
        )
        .unwrap();
        let prompt_only_skill = crate::skills::parse_skill_markdown(
            "+++\nname = \"helper\"\n+++\nBe helpful.",
            Path::new("/tmp/helper"),
        )
        .unwrap();
        cfg.skills = crate::skills::resolve_skills(vec![explicit_skill, prompt_only_skill]);

        let st = SessionToolState::default();

        // Explicit `tools = ["git", "cargo"]`: both immediately loaded, no `load_tools`, no deferred.
        let names: Vec<String> = super::TurnToolSet::new(&cfg, &st, Some("git-cargo"))
            .schemas()
            .into_iter()
            .map(|s| s["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["cargo", "git"]);
        assert!(
            super::TurnToolSet::new(&cfg, &st, Some("git-cargo"))
                .deferred()
                .is_empty()
        );

        let sys_explicit = crate::skills::compose_system_prompt_for_turn(
            "",
            Some("git-cargo"),
            None,
            None,
            &std::collections::BTreeMap::new(),
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(!sys_explicit.contains("<deferred_tools>"));

        // Prompt-only skill (unrestricted): normal deferred loading still applies.
        let names_prompt_only: Vec<String> = super::TurnToolSet::new(&cfg, &st, Some("helper"))
            .schemas()
            .into_iter()
            .map(|s| s["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names_prompt_only, vec!["read_file", "load_tools"]);
    }

    #[test]
    fn deferred_tools_catalog_is_cache_stable_and_advertises_custom_groups() {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec!["read_file".into(), "git".into(), "cargo".into()];
        cfg.app.core_tools = vec!["read_file".into()];
        cfg.tool_groups
            .insert("backend".into(), vec!["git".into(), "cargo".into()]);

        let mut st = SessionToolState::default();
        let empty = std::collections::BTreeMap::new();

        // Initially both `cargo` and `git` appear in `<deferred_tools>`, while core `read_file` does not.
        let sys1 = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(sys1.contains("<deferred_tools>"));
        assert!(sys1.contains("`@backend`"));
        assert!(sys1.contains("- cargo: "));
        assert!(sys1.contains("- git: "));
        assert!(!sys1.contains("- read_file: "));
        assert!(!sys1.contains("- sqlite: ")); // disabled

        // When `enable_tools = false`, no `<deferred_tools>` block is injected.
        let sys_no_tools = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            false,
            &st,
            &[],
        );
        assert!(!sys_no_tools.contains("<deferred_tools>"));

        // After loading `git`, `deferred_tool_names_for_turn` (used by state modal / `/tools`)
        // removes `git`, while the system prompt stays byte-identical for prompt-cache stability.
        st.apply_loaded(&["git".into()], 1, cfg.app.max_loaded_tools);
        assert_eq!(
            super::TurnToolSet::new(&cfg, &st, None).deferred(),
            vec!["cargo"]
        );
        let sys2 = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert_eq!(sys2, sys1);

        // After loading `cargo` too, UI deferred list is empty while system prompt remains stable.
        st.apply_loaded(&["cargo".into()], 1, cfg.app.max_loaded_tools);
        assert!(
            super::TurnToolSet::new(&cfg, &st, None)
                .deferred()
                .is_empty()
        );
        let sys3 = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert_eq!(sys3, sys1);
    }

    #[test]
    fn knowledge_collections_catalog_respects_gating_stability_and_cap() {
        use crate::tools::knowledge::KnowledgeCollectionEntry;

        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec!["read_file".into(), "git".into(), "knowledge".into()];
        cfg.app.core_tools = vec!["read_file".into()];
        cfg.skills.push(
            crate::skills::parse_skill_markdown(
                "+++\nname = \"git-only\"\ntools = [\"git\"]\n+++\nUse git.",
                Path::new("/tmp/git-only"),
            )
            .unwrap(),
        );
        cfg.skills.push(
            crate::skills::parse_skill_markdown(
                "+++\nname = \"kb-skill\"\ntools = [\"knowledge\"]\n+++\nUse kb.",
                Path::new("/tmp/kb-skill"),
            )
            .unwrap(),
        );

        let mut st = SessionToolState::default();
        let empty = std::collections::BTreeMap::new();

        // Empty collections with `tool_knowledge = true` still emit the
        // first-class `<knowledge>` block (no `Other collections:` section).
        let sys_empty = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(sys_empty.contains("<knowledge>"));
        assert!(sys_empty.contains("Each tool (except `knowledge` and `load_tools`)"));
        assert!(!sys_empty.contains("Other collections:"));

        // Empty collections with `tool_knowledge = false` -> no `<knowledge>` block.
        let mut cfg_no_tk = cfg.clone();
        cfg_no_tk.knowledge.tool_knowledge = false;
        let sys_empty_no_tk = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg_no_tk,
            true,
            &st,
            &[],
        );
        assert!(!sys_empty_no_tk.contains("<knowledge>"));

        cfg.knowledge_collections = vec![
            KnowledgeCollectionEntry {
                name: "archon".into(),
            },
            KnowledgeCollectionEntry {
                name: "archon-implementation".into(),
            },
            KnowledgeCollectionEntry {
                name: "coder".into(),
            },
            KnowledgeCollectionEntry {
                name: "image_gen".into(),
            },
        ];

        // Enabled (even when deferred) -> `<knowledge>` block lists only
        // non-per-tool / non-archon collections; pure tool collections like
        // `image_gen` and pure `archon` are covered by the first-class notes
        // instead of enumerated by name.
        let sys_enabled = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(sys_enabled.contains("<knowledge>"));
        assert!(sys_enabled.contains("Other collections:"));
        assert!(sys_enabled.contains("- archon-implementation"));
        assert!(sys_enabled.contains("- coder"));
        assert!(!sys_enabled.contains("- image_gen"));
        assert!(!sys_enabled.contains("- archon\n"));
        assert!(sys_enabled.contains(
            "Archon itself also has a general cross-tool working-knowledge collection (`archon`"
        ));

        // With `tool_knowledge = false`, all collections (including `image_gen`)
        // are listed without the per-tool or `load_tools` auto-brief notes.
        let mut cfg_no_tk_with_cols = cfg.clone();
        cfg_no_tk_with_cols.knowledge.tool_knowledge = false;
        let sys_no_tk = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg_no_tk_with_cols,
            true,
            &st,
            &[],
        );
        assert!(sys_no_tk.contains("Available knowledge collections:"));
        assert!(sys_no_tk.contains("- image_gen"));
        assert!(!sys_no_tk.contains("Each tool"));
        assert!(!sys_no_tk.contains("alongside `load_tools`"));

        // Loading `knowledge` via `load_tools` keeps the system prompt byte-identical.
        st.apply_loaded(&["knowledge".into()], 1, cfg.app.max_loaded_tools);
        let sys_loaded = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert_eq!(sys_loaded, sys_enabled);

        // `enable_tools = false` -> omitted.
        let sys_no_tools = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            false,
            &st,
            &[],
        );
        assert!(!sys_no_tools.contains("<knowledge>"));

        // Active skill excluding `knowledge` -> omitted; skill allowing it -> included.
        let sys_restricted = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            Some("git-only"),
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(!sys_restricted.contains("<knowledge>"));

        let sys_kb_skill = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            Some("kb-skill"),
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(sys_kb_skill.contains("<knowledge>"));

        // `prompt_collections = false` -> omitted.
        let mut cfg_opt_out = cfg.clone();
        cfg_opt_out.knowledge.prompt_collections = false;
        let sys_opt_out = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg_opt_out,
            true,
            &st,
            &[],
        );
        assert!(!sys_opt_out.contains("<knowledge>"));

        // `knowledge` removed from `enabled_tools` -> omitted.
        let mut cfg_disabled = cfg.clone();
        cfg_disabled.app.enabled_tools = vec!["read_file".into(), "git".into()];
        let sys_disabled = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg_disabled,
            true,
            &st,
            &[],
        );
        assert!(!sys_disabled.contains("<knowledge>"));

        // Large catalogs cap at `MAX_PROMPT_KNOWLEDGE_COLLECTIONS` with an
        // overflow hint, and pure per-tool collections do not consume cap slots.
        let mut many: Vec<KnowledgeCollectionEntry> = vec![KnowledgeCollectionEntry {
            name: "image_gen".into(),
        }];
        many.extend(
            (0..crate::skills::MAX_PROMPT_KNOWLEDGE_COLLECTIONS + 3).map(|i| {
                KnowledgeCollectionEntry {
                    name: format!("topic-{i:02}"),
                }
            }),
        );
        let default_kb = crate::config::KnowledgeSettings::default();
        let capped = crate::skills::format_knowledge_collections_for_prompt_with_tools(
            &many,
            &default_kb,
            |_| true,
        )
        .unwrap();
        assert!(!capped.contains("- image_gen"));
        assert!(capped.contains("- topic-00"));
        assert!(capped.contains(&format!(
            "- topic-{:02}",
            crate::skills::MAX_PROMPT_KNOWLEDGE_COLLECTIONS - 1
        )));
        assert!(!capped.contains(&format!(
            "- topic-{:02}",
            crate::skills::MAX_PROMPT_KNOWLEDGE_COLLECTIONS
        )));
        assert!(capped.contains("... and 3 more"));
        // Bound-tool tags appear only for enabled bound tools and omit disabled ones.
        cfg.knowledge.tools.insert(
            "git".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["coder".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "browser".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["coder".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        let sys_tagged = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(sys_tagged.contains("- coder (tools: git)"));
        assert!(sys_tagged.contains("Collections tagged `tools: ...`"));
        assert!(!sys_tagged.contains("browser"));
    }

    #[tokio::test]
    async fn load_tools_rejects_disabled_and_unknown_and_activates_enabled_with_fifo_eviction() {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "git".into(),
            "cargo".into(),
            "fetch_url".into(),
            "browser".into(), // note: `curl` from `@web` is disabled
        ];
        cfg.app.core_tools = vec!["read_file".into()];
        cfg.app.max_loaded_tools = 3; // 1 core + 2 dynamic slots
        cfg.tool_groups.insert(
            "web".into(),
            vec!["fetch_url".into(), "curl".into(), "browser".into()],
        );

        let mut st = SessionToolState::default();

        // 1. Rejects disabled individual tool (`curl`).
        let call_disabled = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["curl"] }),
            },
            thought_signature: None,
        };
        let out_disabled = super::execute(
            &call_disabled,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(out_disabled.is_error);
        assert!(out_disabled.truncated_output.contains("Disabled tool(s)"));
        assert!(out_disabled.truncated_output.contains("curl"));

        // 2. Rejects unknown tool/group without leaking disabled tools (like `curl` or `process_runner`).
        let call_unknown = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["@no_such_group"] }),
            },
            thought_signature: None,
        };
        let out_unknown = super::execute(
            &call_unknown,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(out_unknown.is_error);
        assert!(out_unknown.truncated_output.contains("Unknown tool/group"));
        assert!(out_unknown.truncated_output.contains("git"));
        assert!(out_unknown.truncated_output.contains("@web"));
        assert!(
            !out_unknown.truncated_output.contains("curl"),
            "unknown-tool error must not leak disabled tool `curl`: {}",
            out_unknown.truncated_output
        );
        assert!(
            !out_unknown.truncated_output.contains("process_runner"),
            "unknown-tool error must not leak disabled tool `process_runner`: {}",
            out_unknown.truncated_output
        );

        // 3. Activates enabled `@web` members (`fetch_url`, `browser`) and skips disabled `curl`.
        let call_web = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["@web"] }),
            },
            thought_signature: None,
        };
        let out_web = super::execute(
            &call_web,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(!out_web.is_error, "{}", out_web.truncated_output);
        assert!(out_web.truncated_output.contains("fetch_url"));
        assert!(out_web.truncated_output.contains("browser"));
        assert!(out_web.truncated_output.contains("Skipped disabled"));
        assert!(out_web.truncated_output.contains("curl"));

        // Apply loaded to session state and verify FIFO eviction when loading `git`.
        let evicted1 = st.apply_loaded(
            &["fetch_url".into(), "browser".into()],
            1,
            cfg.app.max_loaded_tools,
        );
        assert!(evicted1.is_empty());
        assert_eq!(st.loaded, vec!["fetch_url", "browser"]);

        let call_git = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["git"] }),
            },
            thought_signature: None,
        };
        let out_git = super::execute(
            &call_git,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(!out_git.is_error, "{}", out_git.truncated_output);
        assert!(out_git.truncated_output.contains("Evicted oldest"));
        assert!(out_git.truncated_output.contains("fetch_url"));

        let evicted2 = st.apply_loaded(&["git".into()], 1, cfg.app.max_loaded_tools);
        assert_eq!(evicted2, vec!["fetch_url"]);
        assert_eq!(st.loaded, vec!["browser", "git"]);
    }

    #[tokio::test]
    async fn load_tools_handles_single_string_oversized_budget_zero_limit_and_nested_group_errors()
    {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "git".into(),
            "cargo".into(),
            "fetch_url".into(),
            "browser".into(),
        ];
        cfg.app.core_tools = vec!["read_file".into()];
        cfg.app.max_loaded_tools = 3; // 1 core + 2 dynamic slots
        cfg.tool_groups.insert(
            "bad_nested".into(),
            vec!["git".into(), "@typo_group".into()],
        );
        cfg.tool_groups
            .insert("bare_at".into(), vec!["git".into(), "@".into()]);
        cfg.tool_groups
            .insert("mixed_case".into(), vec!["Git".into(), "Cargo".into()]);

        let mut st = SessionToolState::default();

        // 1. Single-string `"names": "git"` is tolerated via `deserialize_string_list`.
        let call_single = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": "git" }),
            },
            thought_signature: None,
        };
        let out_single = super::execute(
            &call_single,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(!out_single.is_error, "{}", out_single.truncated_output);
        assert!(out_single.truncated_output.contains("git"));

        // 2. Mixed-case custom group members canonicalize cleanly.
        let expanded_mixed =
            super::expand_tool_spec_checked(&["@mixed_case".into()], &cfg.tool_groups).unwrap();
        assert_eq!(expanded_mixed, vec!["git", "cargo"]);

        // 3. Unknown nested `@group` (including bare `@`) inside a custom group is surfaced as an error.
        let err_nested =
            super::expand_tool_spec_checked(&["@bad_nested".into()], &cfg.tool_groups).unwrap_err();
        assert_eq!(err_nested, vec!["@typo_group"]);
        let err_bare_at =
            super::expand_tool_spec_checked(&["@bare_at".into()], &cfg.tool_groups).unwrap_err();
        assert_eq!(err_bare_at, vec!["@"]);

        let call_nested = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["@bad_nested"] }),
            },
            thought_signature: None,
        };
        let out_nested = super::execute(
            &call_nested,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(out_nested.is_error);
        assert!(out_nested.truncated_output.contains("@typo_group"));

        // 4. Requesting more tools than `dynamic_cap` (3 > 2) fails cleanly rather than
        //    immediately evicting part of the request.
        let call_oversized = super::ToolCall {
            function: super::ToolFunction {
                name: super::LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["git", "cargo", "browser"] }),
            },
            thought_signature: None,
        };
        let out_oversized = super::execute(
            &call_oversized,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(out_oversized.is_error);
        assert!(
            out_oversized
                .truncated_output
                .contains("exceeds the dynamic tool slot budget")
        );

        // 5. Already-active no-op `load_tools` does not report phantom evictions even when
        //    `/tools +` previously pushed `loaded` past `dynamic_cap`.
        let mut over_cap = SessionToolState::default();
        over_cap.enable_tools(&["git".into(), "cargo".into(), "browser".into()], &cfg);
        let out_noop = super::execute(
            &call_single,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&over_cap),
        )
        .await;
        assert!(!out_noop.is_error, "{}", out_noop.truncated_output);
        assert!(out_noop.truncated_output.contains("Already active: git"));
        assert!(!out_noop.truncated_output.contains("Evicted"));

        // 6. `max_loaded_tools = 0` disables eviction and allows arbitrary batch sizes.
        cfg.app.max_loaded_tools = 0;
        let out_unbounded = super::execute(
            &call_oversized,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(
            !out_unbounded.is_error,
            "{}",
            out_unbounded.truncated_output
        );
        let evicted = st.apply_loaded(
            &["git".into(), "cargo".into(), "browser".into()],
            1,
            cfg.app.max_loaded_tools,
        );
        assert!(evicted.is_empty());
        assert_eq!(st.loaded, vec!["git", "cargo", "browser"]);
    }

    #[tokio::test]
    async fn load_tools_surfaces_brief_once_and_gates_on_knowledge() {
        use super::{AsyncTool, LOAD_TOOLS_NAME, ToolCall, ToolFunction, ToolMeta, knowledge};
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                collections: vec!["cargo-notes".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        let ctx = test_tool_ctx(&cfg);
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("cargo-notes".into()),
                content: Some("Always run fmt before clippy.".into()),
                title: Some("Cargo Verification Order".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 1. `load_tools` surfaces the brief when newly loading `cargo`.
        let mut st = SessionToolState::default();
        let load_call = ToolCall {
            function: ToolFunction {
                name: LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["cargo"] }),
            },
            thought_signature: None,
        };
        let load_out = super::execute(
            &load_call,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(!load_out.is_error, "{}", load_out.truncated_output);
        assert!(
            load_out
                .truncated_output
                .contains("Working knowledge for `cargo`")
        );
        assert!(
            load_out
                .truncated_output
                .contains("Cargo Verification Order")
        );

        // 2. Re-loading an already-active tool does NOT re-emit the brief.
        st.loaded.push("cargo".into());
        let reload_out = super::execute(
            &load_call,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_session_tools(&st),
        )
        .await;
        assert!(
            reload_out
                .truncated_output
                .contains("Already active: cargo")
        );
        assert!(
            !reload_out
                .truncated_output
                .contains("Working knowledge for `cargo`")
        );

        // 3. Disabling `knowledge` tool suppresses the brief.
        let mut no_kb_cfg = cfg.clone();
        no_kb_cfg
            .app
            .enabled_tools
            .retain(|t| t != knowledge::Tool::NAME);
        let load_no_kb =
            super::execute(&load_call, super::ToolExecEnv::new(&no_kb_cfg, 4096, 8192)).await;
        assert!(
            !load_no_kb
                .truncated_output
                .contains("Working knowledge for `cargo`")
        );
    }

    #[tokio::test]
    async fn execute_attaches_error_hints_for_hard_and_soft_failures() {
        use super::{AsyncTool, ToolCall, ToolFunction, knowledge};
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "read_file".into(),
            ToolKnowledgeConfig {
                collections: vec!["read-notes".into()],
                ..ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "git".into(),
            ToolKnowledgeConfig {
                collections: vec!["git-notes".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        let ctx = test_tool_ctx(&cfg);
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("read-notes".into()),
                                content: Some(
                    "When missing_alpha_fixture fails to resolve, generate it under fixtures/ first."
                        .into(),
                ),
                title: Some("missing_alpha_fixture setup".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("git-notes".into()),
                                content: Some(
                    "If git reports 'not a git repository', initialize with git init or verify workspace root."
                        .into(),
                ),
                title: Some("Git repository missing".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 1. Failing tool call (`Err`) attaches high-precision working-knowledge match on `ToolFilter::Turn`.
        let fail_read = ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({
                    "files": [{ "file_path": "missing_alpha_fixture.txt" }]
                }),
            },
            thought_signature: None,
        };
        let err_out = super::execute(&fail_read, super::ToolExecEnv::new(&cfg, 4096, 8192)).await;
        assert!(err_out.is_error);
        assert!(
            err_out
                .truncated_output
                .contains("[Working knowledge match for `read_file`]"),
            "expected knowledge match on error, got:\n{}",
            err_out.truncated_output
        );
        assert!(
            err_out
                .truncated_output
                .contains("missing_alpha_fixture setup")
        );

        // 2. Manual execution (`execute_manual`) does NOT attach automated hints.
        let manual_out =
            super::execute_manual(&fail_read, super::ToolExecEnv::new(&cfg, 4096, 8192)).await;
        assert!(manual_out.is_error);
        assert!(
            !manual_out
                .truncated_output
                .contains("[Working knowledge match for `read_file`]")
        );

        // 3. Happy-path tool call incurs zero working-knowledge injection.
        std::fs::write(tmp.path().join("ok.txt"), "hello world\n").unwrap();
        let ok_read = ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({
                    "files": [{ "file_path": "ok.txt" }]
                }),
            },
            thought_signature: None,
        };
        let ok_out = super::execute(&ok_read, super::ToolExecEnv::new(&cfg, 4096, 8192)).await;
        assert!(!ok_out.is_error);
        assert!(!ok_out.truncated_output.contains("Working knowledge"));

        // 4. Soft command failure (`Ok` with non-zero `[Exit code: ...]`) attaches hints.
        let git_fail = ToolCall {
            function: ToolFunction {
                name: "git".into(),
                arguments: serde_json::json!({ "action": "status" }),
            },
            thought_signature: None,
        };
        let git_out = super::execute(&git_fail, super::ToolExecEnv::new(&cfg, 4096, 8192)).await;
        assert!(
            !git_out.is_error,
            "git status returns soft Ok with Exit code"
        );
        assert!(
            git_out
                .truncated_output
                .contains("[Working knowledge match for `git`]"),
            "expected knowledge match on soft command failure, got:\n{}",
            git_out.truncated_output
        );
        assert!(git_out.truncated_output.contains("Git repository missing"));
        assert!(knowledge::output_indicates_failure(
            &git_out.full_output,
            git_out.is_error
        ));

        // 5. Truncating a failing command output preserves `[Exit code: ...]` so
        //    downstream failure tracking still classifies it as a failure.
        let huge_fail = format!("{}\n[Exit code: 101]", "x".repeat(500));
        let packaged = super::package_tool_output(huge_fail, 100, 120);
        assert!(packaged.truncated);
        assert!(packaged.truncated_output.contains("[Exit code: 101]"));
        assert!(knowledge::output_indicates_failure(
            &packaged.full_output,
            packaged.is_error
        ));
    }

    #[tokio::test]
    async fn active_skill_knowledge_renders_in_prompt_and_joins_error_hints() {
        use super::{AsyncTool, ToolCall, ToolFunction, knowledge};
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.skills.push(
            crate::skills::parse_skill_markdown(
                "+++\nname = \"rust-dev\"\ntools = [\"read_file\", \"knowledge\"]\nknowledge = [\"coder\"]\n+++\nWrite Rust.",
                Path::new("/tmp/rust-dev"),
            )
            .unwrap(),
        );

        let ctx = test_tool_ctx(&cfg);
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("coder".into()),
                kind: Some(knowledge::KnowledgeKind::Lesson),
                content: Some("When skill_fixture_missing fails, run generator first.".into()),
                title: Some("skill_fixture_missing fix".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 1. Active skill prompt lists declared knowledge collections cleanly inside `<skill>`.
        let st = SessionToolState::default();
        let empty = std::collections::BTreeMap::new();
        let sys = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            Some("rust-dev"),
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(
            sys.contains("Skill knowledge collections: coder"),
            "expected skill knowledge line in prompt:\n{sys}"
        );

        // 2. Failing tool call while `@rust-dev` is active searches `coder` even without `[knowledge.tools.read_file]`.
        let fail_read = ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({
                    "files": [{ "file_path": "skill_fixture_missing.txt" }]
                }),
            },
            thought_signature: None,
        };
        let err_out = super::execute(
            &fail_read,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_active_skill(Some("rust-dev")),
        )
        .await;
        assert!(err_out.is_error);
        assert!(
            err_out
                .truncated_output
                .contains("skill_fixture_missing fix"),
            "expected active skill collection hit on error, got:\n{}",
            err_out.truncated_output
        );

        // 3. Explicit per-tool opt-out (`enabled = false`) still suppresses error hints under the skill.
        cfg.knowledge.tools.insert(
            "read_file".into(),
            ToolKnowledgeConfig {
                enabled: false,
                ..ToolKnowledgeConfig::default()
            },
        );
        let opted_out = super::execute(
            &fail_read,
            super::ToolExecEnv::new(&cfg, 4096, 8192).with_active_skill(Some("rust-dev")),
        )
        .await;
        assert!(opted_out.is_error);
        assert!(
            !opted_out
                .truncated_output
                .contains("skill_fixture_missing fix")
        );
    }

    #[tokio::test]
    async fn load_tools_shares_pinned_brief_budget_and_stays_under_max_output_size() {
        use super::{AsyncTool, LOAD_TOOLS_NAME, ToolCall, ToolFunction, knowledge};
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(tmp.path()).unwrap();
        let mut cfg = Config {
            workspace: Some(root.to_string_lossy().into_owned()),
            ..Config::default()
        };
        cfg.knowledge.db_path = root.join("knowledge.db").to_string_lossy().into_owned();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "knowledge".into(),
            "cargo".into(),
            "git".into(),
        ];
        cfg.app.core_tools = vec!["read_file".into(), "knowledge".into()];
        cfg.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                collections: vec!["cargo".into()],
                ..ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "git".into(),
            ToolKnowledgeConfig {
                collections: vec!["git".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = test_tool_ctx(&cfg);
        for (col, title) in [("cargo", "Cargo Playbook"), ("git", "Git Playbook")] {
            let body = format!(
                "# {title}\n\n## Rules\n\n{}\n\n## Pitfalls\n\n{}",
                format!("Rule guidance for {col}. ").repeat(55),
                format!("Pitfall guidance for {col}. ").repeat(55),
            );
            <knowledge::Tool as AsyncTool>::execute(
                knowledge::KnowledgeArgs {
                    action: knowledge::KnowledgeAction::Add,
                    collection: Some(col.into()),
                    title: Some(title.into()),
                    content: Some(body),
                    pinned: Some(true),
                    ..Default::default()
                },
                &kb_ctx,
            )
            .await
            .unwrap();
        }

        let call = ToolCall {
            function: ToolFunction {
                name: LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["cargo", "git"] }),
            },
            thought_signature: None,
        };
        let res = super::execute(&call, super::ToolExecEnv::new(&cfg, 4096, 16_384)).await;
        assert!(!res.is_error, "load_tools failed: {}", res.truncated_output);
        assert!(
            !res.truncated,
            "load_tools must stay within max_output_size=4096 (got {} bytes):\n{}",
            res.raw_bytes, res.truncated_output
        );
        assert!(res.raw_bytes <= 4096);
        assert!(
            res.truncated_output
                .contains("Working knowledge for `cargo`")
        );
        assert!(res.truncated_output.contains("Working knowledge for `git`"));
    }

    #[tokio::test]
    async fn load_tools_deduplicates_shared_and_already_inlined_pinned_playbooks() {
        use super::{AsyncTool, LOAD_TOOLS_NAME, ToolCall, ToolFunction, knowledge};
        use crate::config::ToolKnowledgeConfig;
        use std::collections::HashSet;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.app.enabled_tools = vec![
            "read_file".into(),
            "cargo".into(),
            "git".into(),
            "knowledge".into(),
        ];
        cfg.app.core_tools = vec!["read_file".into()];
        // Both `cargo` and `git` bind to the same `shared` collection.
        cfg.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                collections: vec!["shared".into()],
                ..ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "git".into(),
            ToolKnowledgeConfig {
                collections: vec!["shared".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = test_tool_ctx(&cfg);
        let add_out = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("shared".into()),
                title: Some("Shared Playbook".into()),
                content: Some("UNIQUE_SHARED_BODY_MARKER: always verify before pushing.".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let shared_id = add_out
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        // 1. Loading both tools in one `load_tools` call inlines the shared playbook ONCE.
        let call = ToolCall {
            function: ToolFunction {
                name: LOAD_TOOLS_NAME.into(),
                arguments: serde_json::json!({ "names": ["cargo", "git"] }),
            },
            thought_signature: None,
        };
        let res = super::execute(&call, super::ToolExecEnv::new(&cfg, 16_384, 32_768)).await;
        assert!(!res.is_error, "load_tools failed: {}", res.truncated_output);
        assert_eq!(
            res.truncated_output
                .matches("UNIQUE_SHARED_BODY_MARKER")
                .count(),
            1,
            "shared pinned playbook must only be inlined once across tools in the same batch:\n{}",
            res.truncated_output
        );
        assert!(
            res.truncated_output
                .contains("Already inlined earlier in this session"),
            "second tool should get compact pointer instead of duplicate body:\n{}",
            res.truncated_output
        );

        // 2. When the playbook is already in `injected_knowledge_sources`, neither tool re-inlines it.
        let injected = HashSet::from([shared_id]);
        let res_pre = super::execute(
            &call,
            super::ToolExecEnv::new(&cfg, 16_384, 32_768)
                .with_injected_knowledge_sources(Some(&injected)),
        )
        .await;
        assert!(!res_pre.is_error);
        assert_eq!(
            res_pre
                .truncated_output
                .matches("UNIQUE_SHARED_BODY_MARKER")
                .count(),
            0,
            "already-inlined playbook must not be re-inlined:\n{}",
            res_pre.truncated_output
        );

        // 3. `<knowledge>` prompt block includes the `load_tools` auto-brief note
        //    whenever `tool_knowledge` is enabled, flags custom bound collections,
        //    and omits the auto-brief note when `tool_knowledge` is disabled.
        cfg.reload_knowledge_collections();
        let empty = std::collections::BTreeMap::new();
        let st = SessionToolState::default();
        let sys_bound = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(
            sys_bound.contains("- shared (tools: cargo, git)"),
            "expected shared bound collection listing:\n{sys_bound}"
        );
        assert!(
            sys_bound.contains("wait for the brief instead of calling `knowledge(action: \"query\")` alongside `load_tools`"),
            "expected auto-brief guidance when tool_knowledge is enabled:\n{sys_bound}"
        );
        assert!(
            sys_bound.contains("Collections tagged `tools: ...`"),
            "expected extra bound-tool note when non-per-tool bound collections exist:\n{sys_bound}"
        );

        cfg.knowledge.tools.clear();
        let sys_default_bound = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(
            sys_default_bound.contains("alongside `load_tools`"),
            "auto-brief note should remain while tool_knowledge is enabled:\n{sys_default_bound}"
        );
        assert!(
            !sys_default_bound.contains("Collections tagged `tools: ...`"),
            "extra bound-tool note should be omitted when no non-per-tool bindings exist:\n{sys_default_bound}"
        );

        cfg.knowledge.tool_knowledge = false;
        let sys_unbound = crate::skills::compose_system_prompt_for_turn(
            "Base.",
            None,
            None,
            None,
            &empty,
            &cfg,
            true,
            &st,
            &[],
        );
        assert!(
            !sys_unbound.contains("alongside `load_tools`"),
            "note should be omitted when tool_knowledge is disabled:\n{sys_unbound}"
        );
    }

    #[test]
    fn is_auto_approved_supports_negation_and_specificity() {
        let make_call = |name: &str, action: Option<&str>| super::ToolCall {
            function: super::ToolFunction {
                name: name.to_string(),
                arguments: match action {
                    Some(a) => serde_json::json!({ "action": a }),
                    None => serde_json::json!({}),
                },
            },
            thought_signature: None,
        };

        // Tool wildcard with exact negation (order-independent).
        for rules in [["git:*", "!git:commit"], ["!git:commit", "git:*"]] {
            assert!(super::is_auto_approved(
                &make_call("git", Some("status")),
                rules
            ));
            assert!(!super::is_auto_approved(
                &make_call("git", Some("commit")),
                rules
            ));
            assert!(!super::is_auto_approved(
                &make_call("cargo", Some("check")),
                rules
            ));
        }

        // Exact positive beats tool wildcard negation (order-independent).
        for rules in [["!git:*", "git:status"], ["git:status", "!git:*"]] {
            assert!(super::is_auto_approved(
                &make_call("git", Some("status")),
                rules
            ));
            assert!(!super::is_auto_approved(
                &make_call("git", Some("commit")),
                rules
            ));
        }

        // Global wildcard -> tool wildcard negation -> exact positive override.
        let layered = ["*", "!git:*", "git:status", "!edit_file"];
        assert!(super::is_auto_approved(
            &make_call("read_file", None),
            layered
        ));
        assert!(!super::is_auto_approved(
            &make_call("edit_file", None),
            layered
        ));
        assert!(!super::is_auto_approved(
            &make_call("git", Some("commit")),
            layered
        ));
        assert!(super::is_auto_approved(
            &make_call("git", Some("status")),
            layered
        ));

        // Equal-specificity ties fail closed (deny).
        assert!(!super::is_auto_approved(
            &make_call("git", Some("commit")),
            ["git:commit", "!git:commit"]
        ));
        assert!(!super::is_auto_approved(
            &make_call("git", Some("status")),
            ["git:*", "!git:*"]
        ));
        assert!(!super::is_auto_approved(
            &make_call("read_file", None),
            ["*", "!*"]
        ));
        assert!(!super::is_auto_approved(
            &make_call("git", Some("status")),
            ["git", "!git:*"]
        ));

        // Negation-only and degenerate rules fail closed.
        assert!(!super::is_auto_approved(
            &make_call("git", Some("status")),
            ["!git:commit"]
        ));
        assert!(!super::is_auto_approved(
            &make_call("read_file", None),
            ["!", "   ", "!*"]
        ));

        // Case-insensitive matching and whitespace after `!`.
        assert!(!super::is_auto_approved(
            &make_call("git", Some("commit")),
            ["GIT:*", "! Git:Commit"],
        ));
        assert!(super::is_auto_approved(
            &make_call("git", Some("status")),
            ["!git:*", "Git:Status"],
        ));
    }

    #[test]
    fn attached_external_file_and_dir_grant_readonly_tool_access_and_handle_resolution() {
        let ws = tempfile::tempdir().unwrap();
        let ext = tempfile::tempdir().unwrap();
        let secret = ext.path().join("secret.txt");
        let attached_file = ext.path().join("notes.md");
        let attached_dir = ext.path().join("repo");
        let nested = attached_dir.join("src/main.rs");
        std::fs::create_dir_all(nested.parent().unwrap()).unwrap();
        std::fs::write(&secret, "do not read").unwrap();
        std::fs::write(&attached_file, "hello external").unwrap();
        std::fs::write(&nested, "fn main() {}\n").unwrap();

        let sid = format!("sess-tools-ext-{}", std::process::id());
        crate::file_registry::clear_session(&sid);

        let ctx = ToolContext {
            root: dunce::canonicalize(ws.path()).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(sid.clone()),
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: None,
            bg_tasks: None,
        };

        // Before attaching, external paths are blocked.
        assert!(
            ctx.resolve_readable_path(&attached_file.to_string_lossy())
                .is_err()
        );
        assert!(
            ctx.resolve_readable_path(&nested.to_string_lossy())
                .is_err()
        );

        // Attach external file -> f#1 and full path become readable; sibling secret stays blocked.
        let f1 = crate::file_registry::attach_path(&sid, &attached_file).unwrap();
        assert_eq!(f1.handle(), "f#1");
        assert_eq!(
            ctx.resolve_readable_path("f#1").unwrap(),
            dunce::canonicalize(&attached_file).unwrap()
        );
        assert_eq!(
            ctx.resolve_readable_path(&attached_file.to_string_lossy())
                .unwrap(),
            dunce::canonicalize(&attached_file).unwrap()
        );
        assert!(
            ctx.resolve_readable_path(&secret.to_string_lossy())
                .is_err()
        );

        // Attach external directory -> d#1, d#1/src/main.rs, and full path become readable & scannable.
        let d1 = crate::file_registry::attach_path(&sid, &attached_dir).unwrap();
        assert_eq!(d1.handle(), "d#1");
        assert_eq!(
            ctx.resolve_readable_path("d#1/src/main.rs").unwrap(),
            dunce::canonicalize(&nested).unwrap()
        );
        assert_eq!(
            ctx.resolve_readable_path(&nested.to_string_lossy())
                .unwrap(),
            dunce::canonicalize(&nested).unwrap()
        );
        let (scan_base, scan_root) = ctx.resolve_scan_roots("d#1", "escape").unwrap();
        assert_eq!(scan_base, dunce::canonicalize(&attached_dir).unwrap());
        assert_eq!(scan_root, dunce::canonicalize(&attached_dir).unwrap());

        // Traversal out of d#1 is blocked, and writes to attached external files/dirs stay blocked.
        assert!(ctx.resolve_readable_path("d#1/../secret.txt").is_err());
        assert!(
            ctx.resolve_existing_writable_path(&attached_file.to_string_lossy())
                .is_err()
        );
        assert!(
            ctx.resolve_existing_writable_path(&nested.to_string_lossy())
                .is_err()
        );
    }
}
