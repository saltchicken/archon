use crate::{
    cli::ScheduleCommand,
    config::{Config, ScheduleConfig, workspaces_config_path},
};
use anyhow::{Context, Result, bail};
use std::{
    collections::HashSet,
    env,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const MANAGED_HEADER_PREFIX: &str = "# Managed by archon schedule sync";
const UNIT_PREFIX: &str = "archon-sched-";

pub fn handle_command(cmd: ScheduleCommand, config: &Config) -> Result<()> {
    let out = execute_command(cmd, config)?;
    if !out.is_empty() {
        println!("{out}");
    }
    Ok(())
}

pub fn execute_command(cmd: ScheduleCommand, config: &Config) -> Result<String> {
    match cmd {
        ScheduleCommand::Sync { global } => sync_schedules(config, global),
        ScheduleCommand::List { global } => list_schedules(config, global),
        ScheduleCommand::Run { name, global } => run_schedule(config, &name, global),
        ScheduleCommand::Logs {
            name,
            lines,
            global,
        } => logs_schedule(config, name.as_deref(), lines, global),
        ScheduleCommand::Clean { global } => clean_schedules(config, global),
    }
}

fn systemd_user_dir() -> Result<PathBuf> {
    let base = dirs::config_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".config")))
        .context("Could not determine user config directory")?;
    Ok(base.join("systemd").join("user"))
}

pub fn sanitize_unit_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed
    }
}

/// Derive the scope label for a workspace from its project/directory name.
///
/// Normally this is just the sanitized project name (from `workspaces.toml`
/// or the workspace directory name). If that would equal the reserved
/// `global` scope label (a project literally named `global`), fall back to a
/// `ws-`-prefixed label so its units (`archon-sched-ws-global--*`) can't
/// collide with — or be pruned by — the real `global` scope's units
/// (`archon-sched-global--*`).
pub fn workspace_scope(raw_name: &str) -> String {
    let base = sanitize_unit_component(raw_name);
    if base == "global" {
        "ws-global".to_string()
    } else {
        base
    }
}

fn resolve_scope(
    config: &Config,
    global: bool,
    require_ws_config: bool,
) -> Result<(String, PathBuf)> {
    if global {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"));
        return Ok(("global".to_string(), home));
    }

    let ws_path = config.workspace.as_deref().map_or_else(
        || env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        PathBuf::from,
    );
    let canon = dunce::canonicalize(&ws_path).unwrap_or(ws_path);
    if require_ws_config && !config.has_workspace_config {
        bail!(
            "No Archon workspace configuration found for '{}' in {}. Add an entry in workspaces.toml or pass `--global`.",
            canon.display(),
            workspaces_config_path().display()
        );
    }
    let raw_name = config
        .workspace_name
        .as_deref()
        .or_else(|| canon.file_name().and_then(|n| n.to_str()))
        .unwrap_or("workspace");
    Ok((workspace_scope(raw_name), canon))
}

pub fn unit_base_name(scope: &str, name: &str) -> String {
    format!(
        "{UNIT_PREFIX}{}--{}",
        sanitize_unit_component(scope),
        sanitize_unit_component(name)
    )
}

pub fn scope_unit_prefix(scope: &str) -> String {
    format!("{UNIT_PREFIX}{}--", sanitize_unit_component(scope))
}

fn escape_systemd_specifiers(raw: &str) -> String {
    raw.replace('%', "%%").replace(['\n', '\r'], " ")
}

pub fn quote_systemd_arg(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    for ch in arg.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '%' => out.push_str("%%"),
            '$' => out.push_str("$$"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn validate_on_calendar(expr: &str) -> Result<()> {
    let output = match Command::new("systemd-analyze")
        .args(["calendar", expr])
        .output()
    {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).context("Failed to execute systemd-analyze"),
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if stderr.is_empty() { stdout } else { stderr };
        bail!("Invalid OnCalendar expression '{expr}': {detail}");
    }
    Ok(())
}

fn format_workspace_header_value(working_dir: &Path) -> String {
    working_dir.to_string_lossy().replace(['\n', '\r'], " ")
}

pub fn render_service(
    sched: &ScheduleConfig,
    scope: &str,
    working_dir: &Path,
    exe_path: &Path,
) -> String {
    render_service_with_profile(sched, scope, working_dir, exe_path, None)
}

/// Like [`render_service`], but when `profile` is `Some`, passes `--profile <name>`
/// in `ExecStart` so the scheduled run uses the same config profile that defined it.
pub fn render_service_with_profile(
    sched: &ScheduleConfig,
    scope: &str,
    working_dir: &Path,
    exe_path: &Path,
    profile: Option<&str>,
) -> String {
    let mut args = vec![quote_systemd_arg(&exe_path.to_string_lossy())];

    if let Some(prof) = profile.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--profile".to_string());
        args.push(quote_systemd_arg(prof));
    }

    if let Some(ref skill) = sched.skill
        && !skill.trim().is_empty()
    {
        args.push("--skill".to_string());
        args.push(quote_systemd_arg(skill.trim()));
    }
    if let Some(ref model) = sched.model
        && !model.trim().is_empty()
    {
        args.push("--model".to_string());
        args.push(quote_systemd_arg(model.trim()));
    }
    if let Some(ref sys) = sched.system_prompt
        && !sys.trim().is_empty()
    {
        args.push("--system".to_string());
        args.push(quote_systemd_arg(sys.trim()));
    }
    if sched.auto_approve {
        args.push("-y".to_string());
    }
    if sched.no_tools {
        args.push("--no-tools".to_string());
    } else if let Some(ref tools) = sched.enabled_tools {
        let cleaned: Vec<&str> = tools
            .iter()
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .collect();
        if cleaned.is_empty() {
            args.push("--no-tools".to_string());
        } else {
            args.push("--allowed-tools".to_string());
            args.push(quote_systemd_arg(&cleaned.join(",")));
        }
    }
    if !sched.save_session {
        args.push("--no-save".to_string());
    }
    args.push("-p".to_string());
    args.push(quote_systemd_arg(sched.prompt.trim()));

    let exec_start = args.join(" ");
    let wd_raw = working_dir.to_string_lossy();
    let wd_header = format_workspace_header_value(working_dir);
    let wd_unit = escape_systemd_specifiers(&wd_raw);
    let desc_name = escape_systemd_specifiers(sched.name.trim());

    format!(
        "{MANAGED_HEADER_PREFIX} (scope={scope}, workspace={wd_header})\n\
         [Unit]\n\
         Description=Archon schedule: {scope}/{desc_name}\n\
         \n\
         [Service]\n\
         Type=oneshot\n\
         WorkingDirectory={wd_unit}\n\
         ExecStart={exec_start}\n",
    )
}

pub fn render_timer(
    sched: &ScheduleConfig,
    scope: &str,
    working_dir: &Path,
    service_unit: &str,
) -> String {
    let wd_header = format_workspace_header_value(working_dir);
    let persistent = if sched.persistent { "true" } else { "false" };
    let desc_name = escape_systemd_specifiers(sched.name.trim());
    let cal = escape_systemd_specifiers(sched.on_calendar.trim());
    format!(
        "{MANAGED_HEADER_PREFIX} (scope={scope}, workspace={wd_header})\n\
         [Unit]\n\
         Description=Timer for Archon schedule: {scope}/{desc_name}\n\
         \n\
         [Timer]\n\
         OnCalendar={cal}\n\
         Persistent={persistent}\n\
         Unit={service_unit}\n\
         \n\
         [Install]\n\
         WantedBy=timers.target\n",
    )
}

#[derive(Debug, PartialEq, Eq)]
enum ManagedUnitMatch {
    NotManaged,
    Owned,
    OtherWorkspace(String),
}

fn inspect_managed_unit_for_scope(
    path: &Path,
    scope: &str,
    working_dir: &Path,
) -> ManagedUnitMatch {
    let Ok(content) = fs::read_to_string(path) else {
        return ManagedUnitMatch::NotManaged;
    };
    let Some(first_line) = content.lines().next() else {
        return ManagedUnitMatch::NotManaged;
    };
    let scope_prefix = format!("{MANAGED_HEADER_PREFIX} (scope={scope},");
    let Some(rest) = first_line.strip_prefix(&scope_prefix) else {
        return ManagedUnitMatch::NotManaged;
    };
    if scope == "global" {
        return ManagedUnitMatch::Owned;
    }
    let Some(ws_raw) = rest
        .trim_start()
        .strip_prefix("workspace=")
        .and_then(|s| s.strip_suffix(')'))
    else {
        return ManagedUnitMatch::Owned;
    };

    let current_wd = format_workspace_header_value(working_dir);
    if ws_raw == current_wd
        || dunce::canonicalize(Path::new(ws_raw)).is_ok_and(|p| p == working_dir)
    {
        ManagedUnitMatch::Owned
    } else {
        ManagedUnitMatch::OtherWorkspace(ws_raw.to_string())
    }
}

fn scan_scope_units(unit_dir: &Path, scope: &str, working_dir: &Path) -> Result<Vec<PathBuf>> {
    if !unit_dir.exists() {
        return Ok(Vec::new());
    }
    let prefix = scope_unit_prefix(scope);
    let mut owned = Vec::new();
    let entries = fs::read_dir(unit_dir).with_context(|| {
        format!(
            "Failed to read systemd user unit directory {}",
            unit_dir.display()
        )
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !file_name.starts_with(&prefix) {
            continue;
        }
        match inspect_managed_unit_for_scope(&path, scope, working_dir) {
            ManagedUnitMatch::NotManaged => {}
            ManagedUnitMatch::Owned => owned.push(path),
            ManagedUnitMatch::OtherWorkspace(other_ws) => {
                bail!(
                    "Schedule scope '{scope}' is already used by workspace '{other_ws}' ({file_name}). \
                     Set a distinct table key or `name` for this workspace in {} to avoid collisions.",
                    workspaces_config_path().display()
                );
            }
        }
    }
    Ok(owned)
}

fn run_systemctl(args: &[&str], allow_failure: bool) -> Result<()> {
    let output = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .output()
        .with_context(|| format!("Failed to execute `systemctl --user {}`", args.join(" ")))?;

    if !output.status.success() && !allow_failure {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!(
            "`systemctl --user {}` failed: {}",
            args.join(" "),
            if stderr.is_empty() {
                output.status.to_string()
            } else {
                stderr
            }
        );
    }
    Ok(())
}

fn schedules_for_scope(config: &Config, global: bool) -> &[ScheduleConfig] {
    if global {
        &config.global_schedules
    } else {
        &config.schedules
    }
}

fn sync_schedules(config: &Config, global: bool) -> Result<String> {
    let (scope, working_dir) = resolve_scope(config, global, true)?;
    let schedules = schedules_for_scope(config, global);
    let unit_dir = systemd_user_dir()?;

    let exe_path =
        env::current_exe().context("Failed to resolve current archon executable path")?;
    let exe_path = dunce::canonicalize(&exe_path).unwrap_or(exe_path);

    let mut desired_bases = HashSet::new();
    for sched in schedules {
        let name = sched.name.trim();
        let cal = sched.on_calendar.trim();
        if name.is_empty() {
            bail!("Found a [[schedules]] entry with an empty `name`.");
        }
        if name.contains(['\n', '\r']) {
            bail!("Schedule name '{name}' must not contain newlines.");
        }
        if cal.is_empty() {
            bail!("Schedule '{name}' is missing `on_calendar`.");
        }
        if cal.contains(['\n', '\r']) {
            bail!("Schedule '{name}' has newlines in `on_calendar`.");
        }
        if sched.prompt.trim().is_empty() {
            bail!("Schedule '{name}' is missing `prompt`.");
        }
        if let Some(ref tools) = sched.enabled_tools
            && let Err(unknown) = crate::tools::expand_tool_spec_checked(tools, &config.tool_groups)
        {
            bail!(
                "Schedule '{name}' specifies unknown tool/group(s) in `enabled_tools`: {}. {}",
                unknown.join(", "),
                crate::tools::format_valid_tools_and_groups(&config.tool_groups)
            );
        }
        validate_on_calendar(cal)?;

        let base = unit_base_name(&scope, name);
        if !desired_bases.insert(base.clone()) {
            bail!("Duplicate schedule name '{name}' (collides on unit '{base}').");
        }
    }

    let existing_units = scan_scope_units(&unit_dir, &scope, &working_dir)?;
    fs::create_dir_all(&unit_dir)
        .with_context(|| format!("Failed to create {}", unit_dir.display()))?;

    // Prune stale managed units for this scope
    let mut removed = 0usize;
    for path in existing_units {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let base = file_name
            .strip_suffix(".timer")
            .or_else(|| file_name.strip_suffix(".service"));
        let Some(base) = base else {
            continue;
        };
        if !desired_bases.contains(base) {
            if file_name.to_ascii_lowercase().ends_with(".timer") {
                let _ = run_systemctl(&["disable", "--now", file_name], true);
            }
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            }
        }
    }

    // Write desired service & timer units
    for sched in schedules {
        let base = unit_base_name(&scope, &sched.name);
        let service_name = format!("{base}.service");
        let timer_name = format!("{base}.timer");

        let service_content = render_service_with_profile(
            sched,
            &scope,
            &working_dir,
            &exe_path,
            config.profile_name.as_deref(),
        );
        let timer_content = render_timer(sched, &scope, &working_dir, &service_name);

        fs::write(unit_dir.join(&service_name), service_content)
            .with_context(|| format!("Failed to write {service_name}"))?;
        fs::write(unit_dir.join(&timer_name), timer_content)
            .with_context(|| format!("Failed to write {timer_name}"))?;
    }

    run_systemctl(&["daemon-reload"], false)?;

    let mut enabled_count = 0usize;
    let mut disabled_count = 0usize;
    for sched in schedules {
        let base = unit_base_name(&scope, &sched.name);
        let timer_name = format!("{base}.timer");
        if sched.enabled {
            run_systemctl(&["enable", "--now", &timer_name], false)?;
            enabled_count += 1;
        } else {
            run_systemctl(&["disable", "--now", &timer_name], true)?;
            disabled_count += 1;
        }
    }

    Ok(format!(
        "Synced schedules for scope '{scope}': {enabled_count} enabled, {disabled_count} disabled, {removed} stale unit file(s) removed."
    ))
}

fn list_schedules(config: &Config, global: bool) -> Result<String> {
    let (scope, working_dir) = resolve_scope(config, global, true)?;
    if let Ok(unit_dir) = systemd_user_dir() {
        scan_scope_units(&unit_dir, &scope, &working_dir)?;
    }
    let schedules = schedules_for_scope(config, global);
    let mut out = String::new();

    if schedules.is_empty() {
        let _ = writeln!(out, "No schedules configured for scope '{scope}'.");
    } else {
        let _ = writeln!(out, "Configured schedules (scope: {scope}):");
        for sched in schedules {
            let state = if sched.enabled { "enabled" } else { "disabled" };
            let skill = sched.skill.as_deref().unwrap_or("-");
            let save = if sched.save_session {
                "save"
            } else {
                "no-save"
            };
            let tools_info = if sched.no_tools {
                "no-tools".to_string()
            } else if let Some(ref tools) = sched.enabled_tools {
                let cleaned: Vec<&str> = tools
                    .iter()
                    .map(|t| t.trim())
                    .filter(|t| !t.is_empty())
                    .collect();
                if cleaned.is_empty() {
                    "no-tools".to_string()
                } else {
                    format!("tools: [{}]", cleaned.join(", "))
                }
            } else {
                "tools: default".to_string()
            };
            let _ = writeln!(
                out,
                "  - {} [{}] | on_calendar: {} | skill: {} | {} | {}",
                sched.name, state, sched.on_calendar, skill, tools_info, save
            );
        }
    }

    let _ = writeln!(out, "\nActive systemd user timers:");
    let pattern = format!("{}*", scope_unit_prefix(&scope));
    let output = Command::new("systemctl")
        .args(["--user", "list-timers", "--all", &pattern, "--no-pager"])
        .output()
        .context("Failed to execute `systemctl --user list-timers`")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!(
            "`systemctl --user list-timers` failed: {}",
            if stderr.is_empty() {
                output.status.to_string()
            } else {
                stderr
            }
        );
    }
    out.push_str(&String::from_utf8_lossy(&output.stdout));
    Ok(out.trim_end().to_string())
}

fn run_schedule(config: &Config, name: &str, global: bool) -> Result<String> {
    let (scope, working_dir) = resolve_scope(config, global, false)?;
    if let Ok(unit_dir) = systemd_user_dir() {
        scan_scope_units(&unit_dir, &scope, &working_dir)?;
    }
    let service_name = format!("{}.service", unit_base_name(&scope, name));
    run_systemctl(&["start", &service_name], false)?;
    Ok(format!("Completed {service_name}."))
}

fn logs_schedule(
    config: &Config,
    name: Option<&str>,
    lines: usize,
    global: bool,
) -> Result<String> {
    let (scope, working_dir) = resolve_scope(config, global, false)?;
    if let Ok(unit_dir) = systemd_user_dir() {
        scan_scope_units(&unit_dir, &scope, &working_dir)?;
    }
    let unit_filter = match name {
        Some(n) => format!("{}.service", unit_base_name(&scope, n)),
        None => format!("{}*.service", scope_unit_prefix(&scope)),
    };
    let lines_str = lines.to_string();
    let output = Command::new("journalctl")
        .args(["--user", "-u", &unit_filter, "-n", &lines_str, "--no-pager"])
        .output()
        .context("Failed to execute `journalctl --user`")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!(
            "`journalctl --user` failed: {}",
            if stderr.is_empty() {
                output.status.to_string()
            } else {
                stderr
            }
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout)
        .trim_end()
        .to_string();
    Ok(if stdout.is_empty() {
        format!("No journal entries found for {unit_filter}.")
    } else {
        stdout
    })
}

fn clean_schedules(config: &Config, global: bool) -> Result<String> {
    let (scope, working_dir) = resolve_scope(config, global, false)?;
    let unit_dir = systemd_user_dir()?;
    if !unit_dir.exists() {
        return Ok("No systemd user unit directory found; nothing to clean.".to_string());
    }

    let existing_units = scan_scope_units(&unit_dir, &scope, &working_dir)?;
    let mut removed = 0usize;
    for path in existing_units {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.to_ascii_lowercase().ends_with(".timer") {
            let _ = run_systemctl(&["disable", "--now", file_name], true);
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }

    if removed > 0 {
        run_systemctl(&["daemon-reload"], false)?;
    }
    Ok(format!(
        "Cleaned {removed} managed unit file(s) for scope '{scope}'."
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn sample_schedule() -> ScheduleConfig {
        ScheduleConfig {
            name: "daily".to_string(),
            enabled: true,
            on_calendar: "daily".to_string(),
            persistent: true,
            skill: None,
            prompt: "Summarize".to_string(),
            model: None,
            system_prompt: None,
            auto_approve: false,
            no_tools: true,
            enabled_tools: None,
            save_session: false,
        }
    }

    #[test]
    fn scan_scope_units_allows_same_workspace_and_paths_with_parens() {
        let tmp = tempfile::tempdir().unwrap();
        let unit_dir = tmp.path().join("units");
        let ws = tmp.path().join("my (app)");
        fs::create_dir_all(&unit_dir).unwrap();
        fs::create_dir_all(&ws).unwrap();
        let ws = dunce::canonicalize(&ws).unwrap();

        let sched = sample_schedule();
        let base = unit_base_name("my-app", &sched.name);
        let svc_name = format!("{base}.service");
        let tmr_name = format!("{base}.timer");

        fs::write(
            unit_dir.join(&svc_name),
            render_service(&sched, "my-app", &ws, Path::new("/usr/bin/archon")),
        )
        .unwrap();
        fs::write(
            unit_dir.join(&tmr_name),
            render_timer(&sched, "my-app", &ws, &svc_name),
        )
        .unwrap();
        // Unrelated scope unit and unmanaged file should be ignored.
        fs::write(
            unit_dir.join("archon-sched-other--daily.service"),
            render_service(
                &sched,
                "other",
                Path::new("/tmp/other"),
                Path::new("/usr/bin/archon"),
            ),
        )
        .unwrap();
        fs::write(unit_dir.join("custom.service"), "[Unit]\n").unwrap();

        let found = scan_scope_units(&unit_dir, "my-app", &ws).unwrap();
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn scan_scope_units_rejects_colliding_workspace_for_same_scope() {
        let tmp = tempfile::tempdir().unwrap();
        let unit_dir = tmp.path().join("units");
        let ws_work = tmp.path().join("work").join("api");
        let ws_personal = tmp.path().join("personal").join("api");
        fs::create_dir_all(&unit_dir).unwrap();
        fs::create_dir_all(&ws_work).unwrap();
        fs::create_dir_all(&ws_personal).unwrap();
        let ws_work = dunce::canonicalize(&ws_work).unwrap();
        let ws_personal = dunce::canonicalize(&ws_personal).unwrap();

        let sched = sample_schedule();
        let base = unit_base_name("api", &sched.name);
        fs::write(
            unit_dir.join(format!("{base}.service")),
            render_service(&sched, "api", &ws_work, Path::new("/usr/bin/archon")),
        )
        .unwrap();

        let err = scan_scope_units(&unit_dir, "api", &ws_personal).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("already used by workspace"), "{msg}");
        assert!(msg.contains(&ws_work.display().to_string()), "{msg}");
        assert!(msg.contains("workspaces.toml"), "{msg}");
    }

    #[test]
    fn scan_scope_units_allows_global_scope_without_workspace_match() {
        let tmp = tempfile::tempdir().unwrap();
        let unit_dir = tmp.path().join("units");
        fs::create_dir_all(&unit_dir).unwrap();

        let sched = sample_schedule();
        let base = unit_base_name("global", &sched.name);
        fs::write(
            unit_dir.join(format!("{base}.service")),
            render_service(
                &sched,
                "global",
                Path::new("/home/alice"),
                Path::new("/usr/bin/archon"),
            ),
        )
        .unwrap();

        let found = scan_scope_units(&unit_dir, "global", Path::new("/home/bob")).unwrap();
        assert_eq!(found.len(), 1);
    }
}
