//! `process_runner` tool: opt-in direct process execution (foreground `run`
//! and background `spawn` with optional localhost TCP port readiness).
//!
//! Disabled by default (excluded from `AppSettings::default().enabled_tools`)
//! and never auto-approved by default. Executes processes directly via
//! `Command::new(command).args(args)` without invoking a shell, enforces
//! workspace `cwd` containment, and applies `[process_runner]` policy
//! (`denied_commands`, `allowed_commands`, and timeout caps).

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::{
        approval,
        utils::{http::SsrfPolicy, path::validate_relative_path},
    },
    parse_args, workspace_root_from_config,
};
use crate::{
    config::{Config, ProcessRunnerSettings, expand_tilde},
    processes::{ProcessRegistry, SpawnOptions},
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    fmt::Write as _,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::{net::TcpStream, process::Command};

/// Per-attempt timeout for localhost TCP readiness probes so a dropped packet
/// or stalled listener cannot hang past the readiness deadline.
const LOCAL_PORT_PROBE_TIMEOUT: Duration = Duration::from_millis(250);

pub struct Tool;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ProcessRunnerAction {
    /// Run a command in the foreground until it exits (bounded by `timeout_secs`) and return stdout, stderr, and exit status.
    Run,
    /// Start a command as a managed background job (monitored/stopped via `process_monitor`), optionally waiting for it to open a local TCP `port`.
    Spawn,
}

impl ProcessRunnerAction {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Spawn => "spawn",
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessRunnerArgs {
    /// Execution mode: `run` (foreground, timed) or `spawn` (background job managed via `process_monitor`).
    action: ProcessRunnerAction,
    /// Executable name (resolved via PATH) or path (e.g. `"cargo"`, `"./target/debug/app"`, `"python3"`). Executed directly without a shell.
    command: String,
    /// Arguments passed directly to the executable (no shell splitting or expansion).
    #[serde(default)]
    args: Vec<String>,
    /// Optional working directory (relative to CWD, or absolute/`~/` under `app.write_roots`). Defaults to CWD.
    #[serde(default)]
    cwd: Option<String>,
    /// Timeout in seconds. For `run`: foreground execution budget (default from `[process_runner].default_timeout_secs`, capped by `max_timeout_secs`). For `spawn` with `port`: port-readiness wait budget.
    #[serde(default)]
    timeout_secs: Option<u64>,
    /// For `spawn`: wait until the process opens this localhost TCP port (1-65535) before reporting ready.
    #[serde(default)]
    port: Option<u16>,
}

#[derive(Debug)]
struct ExecutionPlan {
    action: ProcessRunnerAction,
    command: String,
    args: Vec<String>,
    workdir: PathBuf,
    relative_cwd: Option<String>,
    timeout_secs: u64,
    port: Option<u16>,
}

struct CommandIdentity {
    raw: String,
    raw_basename: Option<String>,
    canon_path: Option<PathBuf>,
    canon_basename: Option<String>,
}

impl CommandIdentity {
    fn resolve(raw_cmd: &str, workdir: &Path) -> Self {
        let path = Path::new(raw_cmd);
        let raw_basename = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string);

        let canon_path = if has_path_separator(raw_cmd) {
            let expanded = expand_tilde(raw_cmd);
            let candidate = if expanded.is_absolute() {
                expanded
            } else {
                workdir.join(expanded)
            };
            dunce::canonicalize(&candidate).ok()
        } else {
            None
        };

        let canon_basename = canon_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .map(ToString::to_string);

        Self {
            raw: raw_cmd.to_string(),
            raw_basename,
            canon_path,
            canon_basename,
        }
    }
}

fn has_path_separator(s: &str) -> bool {
    s.contains('/') || s.contains('\\')
}

fn strip_dot_slash(s: &str) -> &str {
    let mut cur = s;
    while let Some(rest) = cur.strip_prefix("./") {
        cur = rest;
    }
    cur
}

fn rule_matches(rule: &str, id: &CommandIdentity, root: &Path) -> bool {
    let rule = rule.trim();
    if rule.is_empty() {
        return false;
    }
    if rule == "*" {
        return true;
    }

    if has_path_separator(rule) {
        if id.raw == rule || strip_dot_slash(&id.raw) == strip_dot_slash(rule) {
            return true;
        }
        if let Some(cmd_canon) = &id.canon_path {
            let expanded = expand_tilde(rule);
            let rule_candidate = if expanded.is_absolute() {
                expanded
            } else {
                root.join(expanded)
            };
            if let Ok(rule_canon) = dunce::canonicalize(&rule_candidate)
                && &rule_canon == cmd_canon
            {
                return true;
            }
        }
        false
    } else {
        id.raw == rule
            || id.raw_basename.as_deref() == Some(rule)
            || id.canon_basename.as_deref() == Some(rule)
    }
}

fn check_command_policy(
    raw_cmd: &str,
    workdir: &Path,
    root: &Path,
    settings: &ProcessRunnerSettings,
) -> Result<()> {
    let id = CommandIdentity::resolve(raw_cmd, workdir);

    for rule in &settings.denied_commands {
        let trimmed = rule.trim();
        if !trimmed.is_empty() && rule_matches(trimmed, &id, root) {
            bail!(
                "Command '{raw_cmd}' is blocked by [process_runner].denied_commands (matched '{trimmed}')."
            );
        }
    }

    let allowed: Vec<&str> = settings
        .allowed_commands
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !allowed.is_empty() && !allowed.iter().any(|rule| rule_matches(rule, &id, root)) {
        bail!("Command '{raw_cmd}' is not permitted by [process_runner].allowed_commands.");
    }

    Ok(())
}

fn resolve_workdir(
    raw_cwd: Option<&str>,
    root: &Path,
    extra_write_roots: &[PathBuf],
) -> Result<(PathBuf, Option<String>)> {
    let canon_root = dunce::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    match raw_cwd.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok((canon_root, None)),
        Some(raw) => {
            let expanded = expand_tilde(raw);
            let candidate = if expanded.is_absolute() {
                expanded
            } else {
                canon_root.join(validate_relative_path(raw)?)
            };
            if !candidate.exists() {
                bail!("'cwd' does not exist: '{raw}'");
            }
            let canon = dunce::canonicalize(&candidate)?;
            let allowed = canon.starts_with(&canon_root)
                || extra_write_roots.iter().any(|r| canon.starts_with(r));
            if !allowed {
                bail!(
                    "Security violation: 'cwd' escapes current directory and configured write_roots"
                );
            }
            if !canon.is_dir() {
                bail!("'cwd' is not a directory: '{raw}'");
            }
            let rel = pathdiff::diff_paths(&canon, &canon_root)
                .filter(|p| {
                    !p.components()
                        .any(|c| matches!(c, std::path::Component::ParentDir))
                })
                .map(|p| p.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty() && s != ".");
            Ok((canon, rel))
        }
    }
}

fn validate_port(action: ProcessRunnerAction, port: Option<u16>) -> Result<Option<u16>> {
    match (action, port) {
        (ProcessRunnerAction::Run, Some(_)) => {
            bail!("'port' is only valid for action=\"spawn\"");
        }
        (ProcessRunnerAction::Spawn, Some(0)) => {
            bail!("'port' must be between 1 and 65535");
        }
        (_, p) => Ok(p),
    }
}

fn resolve_timeout_secs(
    action: ProcessRunnerAction,
    requested: Option<u64>,
    has_port: bool,
    settings: &ProcessRunnerSettings,
) -> Result<u64> {
    if requested == Some(0) {
        bail!("'timeout_secs' must be at least 1");
    }
    if matches!(action, ProcessRunnerAction::Spawn) && !has_port && requested.is_some() {
        bail!("'timeout_secs' on action=\"spawn\" is only valid when 'port' is also set");
    }

    let max_timeout = settings.max_timeout_secs.max(1);
    let default_timeout = match action {
        ProcessRunnerAction::Run => settings.default_timeout_secs.max(1).min(max_timeout),
        ProcessRunnerAction::Spawn => max_timeout,
    };
    Ok(requested.unwrap_or(default_timeout).min(max_timeout))
}

fn build_plan_with_roots(
    args: &ProcessRunnerArgs,
    root: &Path,
    extra_write_roots: &[PathBuf],
    settings: &ProcessRunnerSettings,
) -> Result<ExecutionPlan> {
    let command = args.command.trim();
    if command.is_empty() {
        bail!("'command' is required");
    }
    if command.chars().any(char::is_control) {
        bail!("Invalid control characters in 'command': '{command}'");
    }
    for arg in &args.args {
        if arg.contains('\0') {
            bail!("Invalid NUL byte in 'args'");
        }
    }

    let port = validate_port(args.action, args.port)?;
    let timeout_secs =
        resolve_timeout_secs(args.action, args.timeout_secs, port.is_some(), settings)?;
    let (workdir, relative_cwd) = resolve_workdir(args.cwd.as_deref(), root, extra_write_roots)?;
    check_command_policy(command, &workdir, root, settings)?;

    Ok(ExecutionPlan {
        action: args.action,
        command: command.to_string(),
        args: args.args.clone(),
        workdir,
        relative_cwd,
        timeout_secs,
        port,
    })
}

#[cfg(test)]
fn build_plan(
    args: &ProcessRunnerArgs,
    root: &Path,
    settings: &ProcessRunnerSettings,
) -> Result<ExecutionPlan> {
    build_plan_with_roots(args, root, &[], settings)
}

/// Format a single argv token safely for human inspection in approval prompts.
fn quote_preview_token(token: &str) -> String {
    if !token.is_empty()
        && token.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':' | '=' | '@' | '+')
        })
    {
        token.to_string()
    } else {
        format!("{token:?}")
    }
}

fn format_argv_preview(command: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_preview_token(command));
    for a in args {
        parts.push(quote_preview_token(a));
    }
    parts.join(" ")
}

/// Kills a spawned background job if the enclosing future is dropped (e.g.
/// cancelled via `JoinHandle::abort`) before readiness completes.
struct KillOnDrop {
    job_id: Option<String>,
}

impl KillOnDrop {
    fn new(job_id: String) -> Self {
        Self {
            job_id: Some(job_id),
        }
    }

    fn disarm(&mut self) {
        self.job_id = None;
    }
}

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(id) = self.job_id.take()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let reg = ProcessRegistry::global();
            handle.spawn(async move {
                let _ = reg.kill(&id).await;
            });
        }
    }
}

/// Probe IPv4 and IPv6 loopback for a TCP listener on `port`, bounding each
/// connect attempt by `timeout`. Returns the reachable loopback IP if open.
async fn probe_local_port(port: u16, timeout: Duration) -> Option<IpAddr> {
    let v4 = IpAddr::V4(Ipv4Addr::LOCALHOST);
    if tokio::time::timeout(timeout, TcpStream::connect((v4, port)))
        .await
        .is_ok_and(|r| r.is_ok())
    {
        return Some(v4);
    }
    let v6 = IpAddr::V6(Ipv6Addr::LOCALHOST);
    if tokio::time::timeout(timeout, TcpStream::connect((v6, port)))
        .await
        .is_ok_and(|r| r.is_ok())
    {
        return Some(v6);
    }
    None
}

/// Poll until localhost (`127.0.0.1` or `::1`) accepts a TCP connection on `port`,
/// or the tracked job exits/disappears, or `timeout` elapses. Returns the
/// loopback IP that accepted the connection.
async fn wait_for_port_with_timeout(
    port: u16,
    job_id: Option<&str>,
    timeout: Duration,
) -> Result<IpAddr> {
    let deadline = Instant::now() + timeout;
    let reg = ProcessRegistry::global();

    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if let Some(id) = job_id {
            match reg.list().await.into_iter().find(|j| j.id == id) {
                Some(j) if j.finished => {
                    let out = reg.output(id, 30).await.unwrap_or_default();
                    bail!("Process exited before port {port} was ready (job {id}).\n{out}");
                }
                None => {
                    bail!(
                        "Process disappeared from registry before port {port} was ready (job {id})."
                    );
                }
                Some(_) => {}
            }
        }
        let probe_budget = remaining.min(LOCAL_PORT_PROBE_TIMEOUT);
        if let Some(ip) = probe_local_port(port, probe_budget).await {
            return Ok(ip);
        }
        let Some(after_probe) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        tokio::time::sleep(after_probe.min(Duration::from_millis(150))).await;
    }

    let suffix = match job_id {
        Some(id) => {
            let out = reg.output(id, 30).await.unwrap_or_default();
            format!(" (job {id}).\n{out}")
        }
        None => ".".to_string(),
    };
    bail!(
        "Timed out after {}s waiting for port {port}{suffix}",
        timeout.as_secs()
    );
}

async fn execute_run(plan: &ExecutionPlan, ctx: &ToolContext) -> Result<String> {
    let mut cmd = Command::new(&plan.command);
    cmd.current_dir(&plan.workdir).args(&plan.args);
    let cap = (ctx.max_output_size as u64).saturating_add(1);
    let (out_bytes, err_bytes, status) =
        super::run_captured_command(cmd, &plan.command, cap, plan.timeout_secs).await?;

    let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
    if !err_bytes.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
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
            Some(code) => {
                let _ = write!(combined, "[Exit code: {code}]");
            }
            None => combined.push_str("[Process terminated by signal]"),
        }
    }

    Ok(if combined.trim().is_empty() {
        "Command completed with no output.".to_string()
    } else {
        combined
    })
}

async fn execute_spawn(plan: &ExecutionPlan, http_policy: &SsrfPolicy) -> Result<String> {
    if let Some(port) = plan.port
        && probe_local_port(port, LOCAL_PORT_PROBE_TIMEOUT)
            .await
            .is_some()
    {
        bail!(
            "Port {port} is already in use on localhost before starting '{}'.",
            plan.command
        );
    }

    let reg = ProcessRegistry::global();
    let job = reg
        .start_with(&SpawnOptions {
            command: plan.command.clone(),
            args: plan.args.clone(),
            cwd: plan.relative_cwd.clone(),
            env: vec![],
            source: Tool::NAME.into(),
        })
        .await?;

    match plan.port {
        Some(port) => {
            let mut cleanup_guard = KillOnDrop::new(job.id.clone());
            let host_ip = match wait_for_port_with_timeout(
                port,
                Some(&job.id),
                Duration::from_secs(plan.timeout_secs),
            )
            .await
            {
                Ok(ip) => {
                    cleanup_guard.disarm();
                    ip
                }
                Err(err) => {
                    cleanup_guard.disarm();
                    let _ = reg.kill(&job.id).await;
                    return Err(err);
                }
            };
            let url_host = match host_ip {
                IpAddr::V4(v4) => v4.to_string(),
                IpAddr::V6(v6) => format!("[{v6}]"),
            };
            let talk_line = if http_policy.is_ip_allowed(host_ip) {
                format!("Talk to it:   curl / fetch_url against http://{url_host}:{port}")
            } else {
                format!(
                    "Talk to it:   http://{url_host}:{port} (enable app.http_allow_private or add loopback to app.http_allowed_cidrs to reach it via curl/fetch_url)"
                )
            };
            Ok(format!(
                "Started `{}` as background job {} (pid {}) — ready on port {port}.\n\
                 Watch output: process_monitor action=output|poll id={}\n\
                 {talk_line}\n\
                 Stop it:      process_monitor action=kill id={}",
                plan.command, job.id, job.pid, job.id, job.id
            ))
        }
        None => Ok(format!(
            "Started `{}` as background job {} (pid {}) — running.\n\
             Watch output: process_monitor action=output|poll id={}\n\
             Stop it:      process_monitor action=kill id={}",
            plan.command, job.id, job.pid, job.id, job.id
        )),
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "process_runner";
    const DESCRIPTION: &'static str = "Execute a workspace process directly without a shell. Supports `run` (foreground, timed, returns stdout/stderr/exit code) and `spawn` (background job managed via `process_monitor`, with optional localhost TCP `port` readiness wait).";
    const SUBACTIONS: &'static [&'static str] = &["run", "spawn"];
    const DEFAULT_ACTION: Option<&'static str> = Some("run");
    const PARAM_HINT: &'static str =
        "<run|spawn> <command> [args=[...]] [cwd=...] [timeout_secs=...] [port=...]";
    const SHORT_SUMMARY: &'static str = "Run a foreground command or spawn a managed background process (with optional port readiness wait) without a shell.";
    type Args = ProcessRunnerArgs;

    fn positional_keys(token: &str, map: &Map<String, Value>) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            &["action"]
        } else {
            &["command"]
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        if action.is_empty() {
            return None;
        }
        let command = args
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let port = args.get("port").and_then(Value::as_u64);
        match (command.is_empty(), port) {
            (true, _) => Some(action.to_string()),
            (false, Some(p)) if action == "spawn" => Some(format!("{action} {command} (:{p})")),
            (false, _) => Some(format!("{action} {command}")),
        }
    }

    fn format_approval(
        out: &mut String,
        args: &Value,
        obj: &Map<String, Value>,
        config: &Config,
        _active_skill: Option<&str>,
    ) {
        let Ok(parsed) = parse_args::<ProcessRunnerArgs>(args, Self::NAME) else {
            approval::format_generic_approval(out, obj);
            return;
        };

        let root = workspace_root_from_config(config)
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let extra_write_roots: Vec<PathBuf> = config
            .app
            .write_roots
            .iter()
            .filter_map(|s| dunce::canonicalize(expand_tilde(s)).ok())
            .filter(|p| p.is_dir())
            .collect();
        let plan_res =
            build_plan_with_roots(&parsed, &root, &extra_write_roots, &config.process_runner);

        let mode = match (parsed.action, parsed.port) {
            (ProcessRunnerAction::Run, _) => {
                let secs = plan_res.as_ref().map_or(
                    parsed
                        .timeout_secs
                        .unwrap_or(config.process_runner.default_timeout_secs),
                    |p| p.timeout_secs,
                );
                format!("foreground (timeout {secs}s)")
            }
            (ProcessRunnerAction::Spawn, Some(port)) => {
                let secs = plan_res.as_ref().map_or(
                    parsed
                        .timeout_secs
                        .unwrap_or(config.process_runner.max_timeout_secs),
                    |p| p.timeout_secs,
                );
                format!("background (wait for localhost:{port}, timeout {secs}s)")
            }
            (ProcessRunnerAction::Spawn, None) => "background (managed via process_monitor)".into(),
        };

        let _ = writeln!(out, "  action:  {}", parsed.action.as_str());
        let _ = writeln!(out, "  mode:    {mode}");
        let _ = writeln!(out, "  command: {}", parsed.command.trim());
        if parsed.args.is_empty() {
            let _ = writeln!(out, "  args:    (none)");
        } else {
            let _ = writeln!(out, "  args:    {:?}", parsed.args);
        }
        let _ = writeln!(
            out,
            "  argv:    {}",
            format_argv_preview(parsed.command.trim(), &parsed.args)
        );
        let cwd_display = match &plan_res {
            Ok(plan) => plan.workdir.display().to_string(),
            Err(_) => parsed
                .cwd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| root.display().to_string(), ToString::to_string),
        };
        let _ = writeln!(out, "  cwd:     {cwd_display}");

        if let Err(err) = plan_res {
            approval::append_warning(out, &err);
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let extra_write_roots = ctx.extra_write_roots();
        let plan = build_plan_with_roots(
            &args,
            &ctx.root,
            &extra_write_roots,
            &ctx.config.process_runner,
        )?;
        match plan.action {
            ProcessRunnerAction::Run => execute_run(&plan, ctx).await,
            ProcessRunnerAction::Spawn => {
                let policy = SsrfPolicy::from_config(
                    ctx.config.app.http_allow_private,
                    &ctx.config.app.http_allowed_cidrs,
                );
                execute_spawn(&plan, &policy).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::tools::SessionToolState;
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    fn runner_args(action: &str, command: &str) -> ProcessRunnerArgs {
        ProcessRunnerArgs {
            action: serde_json::from_value(serde_json::json!(action)).unwrap(),
            command: command.into(),
            args: Vec::new(),
            cwd: None,
            timeout_secs: None,
            port: None,
        }
    }

    fn test_ctx_with_settings(settings: ProcessRunnerSettings) -> (TempDir, ToolContext) {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            workspace: Some(dir.path().to_string_lossy().into_owned()),
            process_runner: settings,
            ..Config::default()
        };
        let ctx = ToolContext::new(&cfg, None, None, &SessionToolState::default(), 4096).unwrap();
        (dir, ctx)
    }

    #[test]
    fn args_deserialization_and_deny_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "process_runner",
            &serde_json::json!({
                "action": "run",
                "command": "echo",
                "shell": true
            }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("unknown field `shell`"), "unexpected: {msg}");

        for (raw, expected_port) in [
            (
                serde_json::json!({"action": "spawn", "command": "app", "port": 8080}),
                Some(8080),
            ),
            (
                serde_json::json!({"action": "spawn", "command": "app", "port": "8080"}),
                Some(8080),
            ),
            (
                serde_json::json!({"action": "spawn", "command": "app", "port": null}),
                None,
            ),
        ] {
            let parsed: ProcessRunnerArgs = parse_args(&raw, Tool::NAME).unwrap();
            assert_eq!(parsed.port, expected_port);
        }

        // Manual `/process_runner spawn app port=8080` deserializes cleanly.
        let (call, _) =
            crate::tools::manual::parse_manual_tool_call("process_runner spawn app port=8080")
                .expect("manual call should parse");
        crate::tools::deserialize_tool_args(&call.function.name, &call.function.arguments)
            .expect("manual call should deserialize");
    }

    #[test]
    fn validation_rejects_empty_control_chars_bad_port_and_bad_timeout() {
        let dir = TempDir::new().unwrap();
        let root = dunce::canonicalize(dir.path()).unwrap();
        let settings = ProcessRunnerSettings::default();

        assert!(build_plan(&runner_args("run", ""), &root, &settings).is_err());
        assert!(build_plan(&runner_args("run", "   "), &root, &settings).is_err());
        assert!(build_plan(&runner_args("run", "echo\nrm"), &root, &settings).is_err());

        let mut nul_arg = runner_args("run", "echo");
        nul_arg.args = vec!["hello\0world".into()];
        assert!(build_plan(&nul_arg, &root, &settings).is_err());

        let mut port_on_run = runner_args("run", "echo");
        port_on_run.port = Some(8080);
        assert!(build_plan(&port_on_run, &root, &settings).is_err());

        let mut zero_port = runner_args("spawn", "app");
        zero_port.port = Some(0);
        assert!(build_plan(&zero_port, &root, &settings).is_err());

        let mut zero_timeout = runner_args("run", "echo");
        zero_timeout.timeout_secs = Some(0);
        assert!(build_plan(&zero_timeout, &root, &settings).is_err());

        let mut timeout_without_port = runner_args("spawn", "app");
        timeout_without_port.timeout_secs = Some(10);
        assert!(build_plan(&timeout_without_port, &root, &settings).is_err());

        // Timeouts are clamped to max_timeout_secs.
        let mut clamped = runner_args("run", "echo");
        clamped.timeout_secs = Some(9999);
        let plan = build_plan(&clamped, &root, &settings).unwrap();
        assert_eq!(plan.timeout_secs, settings.max_timeout_secs);
    }

    #[test]
    fn policy_enforces_denied_and_allowed_commands_with_precedence() {
        let dir = TempDir::new().unwrap();
        let root = dunce::canonicalize(dir.path()).unwrap();
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::write(root.join("bin/mytool"), "#!/bin/sh\n").unwrap();

        let settings = ProcessRunnerSettings {
            allowed_commands: vec!["cargo".into(), "./bin/mytool".into(), "bash".into()],
            denied_commands: vec!["bash".into(), "fish".into()],
            ..Default::default()
        };

        // Allowed bare command matches both bare name and full path.
        assert!(build_plan(&runner_args("run", "cargo"), &root, &settings).is_ok());
        assert!(build_plan(&runner_args("run", "/usr/bin/cargo"), &root, &settings).is_ok());

        // Path-scoped allowlist entry matches ./bin/mytool and bin/mytool, but NOT bare `mytool`.
        assert!(build_plan(&runner_args("run", "./bin/mytool"), &root, &settings).is_ok());
        assert!(build_plan(&runner_args("run", "bin/mytool"), &root, &settings).is_ok());
        assert!(build_plan(&runner_args("run", "mytool"), &root, &settings).is_err());

        // Denied takes precedence over allowed, and matches both bare name and path.
        let err = build_plan(&runner_args("run", "bash"), &root, &settings).unwrap_err();
        assert!(err.to_string().contains("denied_commands"), "{err}");
        let err2 = build_plan(&runner_args("run", "/usr/bin/bash"), &root, &settings).unwrap_err();
        assert!(err2.to_string().contains("denied_commands"), "{err2}");
        let err3 = build_plan(&runner_args("run", "/usr/bin/fish"), &root, &settings).unwrap_err();
        assert!(err3.to_string().contains("denied_commands"), "{err3}");

        // Unlisted command is rejected when allowed_commands is non-empty.
        let err4 = build_plan(&runner_args("run", "python3"), &root, &settings).unwrap_err();
        assert!(err4.to_string().contains("allowed_commands"), "{err4}");
    }

    #[cfg(unix)]
    #[test]
    fn policy_blocks_symlink_to_denied_command() {
        let dir = TempDir::new().unwrap();
        let root = dunce::canonicalize(dir.path()).unwrap();
        let target = root.join("fish");
        let link = root.join("innocent");
        std::fs::write(&target, "").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let settings = ProcessRunnerSettings {
            denied_commands: vec!["fish".into()],
            ..Default::default()
        };
        let err = build_plan(&runner_args("run", "./innocent"), &root, &settings).unwrap_err();
        assert!(err.to_string().contains("denied_commands"), "{err}");
    }

    #[test]
    fn cwd_must_stay_within_workspace_and_be_a_directory() {
        let root_dir = TempDir::new().unwrap();
        let outside_dir = TempDir::new().unwrap();
        let root = dunce::canonicalize(root_dir.path()).unwrap();
        std::fs::create_dir(root.join("sub")).unwrap();
        std::fs::write(root.join("file.txt"), "hi").unwrap();
        let settings = ProcessRunnerSettings::default();

        let mut ok = runner_args("run", "echo");
        ok.cwd = Some("sub".into());
        let plan = build_plan(&ok, &root, &settings).unwrap();
        assert_eq!(plan.workdir, root.join("sub"));
        assert_eq!(plan.relative_cwd.as_deref(), Some("sub"));

        let mut outside = runner_args("run", "echo");
        outside.cwd = Some(outside_dir.path().to_string_lossy().into_owned());
        assert!(build_plan(&outside, &root, &settings).is_err());

        let mut traversal = runner_args("run", "echo");
        traversal.cwd = Some("../outside".into());
        assert!(build_plan(&traversal, &root, &settings).is_err());

        let mut file_cwd = runner_args("run", "echo");
        file_cwd.cwd = Some("file.txt".into());
        assert!(build_plan(&file_cwd, &root, &settings).is_err());
    }

    #[tokio::test]
    async fn execute_run_captures_output_and_exit_code() {
        let (_dir, ctx) = test_ctx_with_settings(ProcessRunnerSettings::default());

        let mut ok_args = runner_args("run", "cargo");
        ok_args.args = vec!["--version".into()];
        let out = Tool::execute(ok_args, &ctx).await.unwrap();
        assert!(out.contains("cargo"), "unexpected output: {out}");

        // Non-zero exit returns output with exit code marker rather than Err.
        let mut fail_args = runner_args("run", "cargo");
        fail_args.args = vec!["--definitely-not-a-flag".into()];
        let fail_out = Tool::execute(fail_args, &ctx).await.unwrap();
        assert!(fail_out.contains("[Exit code:"), "unexpected: {fail_out}");
    }

    #[tokio::test]
    async fn execute_spawn_rejects_occupied_port_without_spawning() {
        let reg = ProcessRegistry::global();
        let runner_job_ids = || async {
            reg.list()
                .await
                .into_iter()
                .filter(|j| j.source == Tool::NAME)
                .map(|j| j.id)
                .collect::<std::collections::HashSet<String>>()
        };
        let before = runner_job_ids().await;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let occupied_port = listener.local_addr().unwrap().port();

        let root = std::env::current_dir().unwrap();
        let mut args = runner_args("spawn", "cargo");
        args.args = vec!["--version".into()];
        args.port = Some(occupied_port);
        let plan = build_plan(&args, &root, &ProcessRunnerSettings::default()).unwrap();

        let err = execute_spawn(&plan, &SsrfPolicy::default())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("already in use"),
            "unexpected error: {err}"
        );
        drop(listener);

        assert_eq!(before, runner_job_ids().await);
    }

    #[tokio::test]
    async fn wait_for_port_detects_ipv4_ipv6_timeout_missing_and_early_exit() {
        // Succeeds on IPv4 listener and reports 127.0.0.1.
        let v4 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let v4_port = v4.local_addr().unwrap().port();
        let ip = wait_for_port_with_timeout(v4_port, None, Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
        drop(v4);

        // Succeeds on IPv6-only listener when available and reports ::1.
        if let Ok(v6) = TcpListener::bind("[::1]:0").await {
            let v6_port = v6.local_addr().unwrap().port();
            let ip = wait_for_port_with_timeout(v6_port, None, Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(ip, IpAddr::V6(Ipv6Addr::LOCALHOST));
            drop(v6);
        }

        // Bails on timeout when nothing is listening.
        let unused_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = unused_listener.local_addr().unwrap().port();
        drop(unused_listener);
        let timeout_err = wait_for_port_with_timeout(closed_port, None, Duration::from_millis(200))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            timeout_err.contains("Timed out"),
            "unexpected error: {timeout_err}"
        );

        // Bails immediately if a tracked job is missing from the registry.
        let missing_err =
            wait_for_port_with_timeout(closed_port, Some("no-such-job"), Duration::from_secs(10))
                .await
                .unwrap_err()
                .to_string();
        assert!(
            missing_err.contains("disappeared from registry"),
            "unexpected error: {missing_err}"
        );

        // Bails early when the tracked job exits before the port opens.
        let reg = ProcessRegistry::global();
        let job = reg
            .start_with(&SpawnOptions {
                command: "cargo".into(),
                args: vec!["--version".into()],
                cwd: None,
                env: vec![],
                source: "process_runner-test".into(),
            })
            .await
            .unwrap();
        let exit_err =
            wait_for_port_with_timeout(closed_port, Some(&job.id), Duration::from_secs(10))
                .await
                .unwrap_err()
                .to_string();
        let _ = reg.kill(&job.id).await;
        assert!(
            exit_err.contains("exited before port"),
            "unexpected error: {exit_err}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_on_drop_terminates_job_when_waiting_task_is_aborted() {
        let reg = ProcessRegistry::global();
        let job = reg
            .start_with(&SpawnOptions {
                command: "sleep".into(),
                args: vec!["60".into()],
                cwd: None,
                env: vec![],
                source: "process_runner-test".into(),
            })
            .await
            .unwrap();
        let job_id = job.id.clone();

        let unused_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = unused_listener.local_addr().unwrap().port();
        drop(unused_listener);

        let wait_id = job_id.clone();
        let handle = tokio::spawn(async move {
            let _guard = KillOnDrop::new(wait_id.clone());
            let _ =
                wait_for_port_with_timeout(closed_port, Some(&wait_id), Duration::from_secs(60))
                    .await;
        });

        tokio::time::sleep(Duration::from_millis(50)).await;
        handle.abort();
        let _ = handle.await;

        let mut finished = false;
        for _ in 0..40 {
            if reg
                .list()
                .await
                .into_iter()
                .find(|j| j.id == job_id)
                .is_none_or(|j| j.finished)
            {
                finished = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let _ = reg.kill(&job_id).await;
        assert!(
            finished,
            "expected aborted task's KillOnDrop to terminate job {job_id}"
        );
    }

    #[test]
    fn format_approval_renders_argv_and_policy_warning() {
        let mut cfg = Config::default();
        cfg.process_runner.denied_commands = vec!["fish".into()];

        let call = crate::tools::ToolCall {
            function: crate::tools::ToolFunction {
                name: "process_runner".into(),
                arguments: serde_json::json!({
                    "action": "run",
                    "command": "fish",
                    "args": ["-c", "echo hi"]
                }),
            },
            thought_signature: None,
        };
        let preview = crate::tools::format_approval(&call, &cfg, None, None);
        assert!(preview.contains("Rule: process_runner:run"), "{preview}");
        assert!(preview.contains("command: fish"), "{preview}");
        assert!(preview.contains("WARNING"), "{preview}");
        assert!(preview.contains("denied_commands"), "{preview}");
    }
}
