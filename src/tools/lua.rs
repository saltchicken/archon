//! `lua` tool: a purpose-built runner for the common Lua development workflow.
//!
//! Wraps the standard Lua toolchain behind validated subactions so the model
//! never composes raw shell commands:
//! - `lint`       — `luacheck` (the standard linter; analogous to `cargo clippy`)
//! - `fmt_check`  — `stylua --check` (formatting check without modifying files)
//! - `format`     — `stylua` (format in place)
//! - `test`       — `busted` (the most common Lua test runner)
//! - `rocks_add`  — `luarocks install <package>` (install a dependency)
//! - `rocks_list` — `luarocks list` (list installed packages)
//!
//! All user-supplied identifiers and paths are validated to
//! block flag injection (`-…`) and shell metacharacters before being passed to
//! the underlying binary.

use super::{AsyncTool, ToolContext, ToolMeta};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

/// Foreground command execution budget for the quick, non-network Lua toolchain
/// steps (lint, fmt_check, format, rocks_list); a generous-but-bounded timeout
/// avoids hanging on a stuck process.
const LUA_FOREGROUND_TIMEOUT_SECS: u64 = 120;
/// `busted` compiles/loads the whole spec tree (and its dependencies) before
/// running, so it gets a more generous budget than the quick foreground steps.
const LUA_TEST_TIMEOUT_SECS: u64 = 300;
/// `luarocks install` fetches the rocks index and resolves the dependency graph,
/// so it is network-bound; give it a generous budget to avoid spurious timeouts.
const LUA_NETWORK_TIMEOUT_SECS: u64 = 300;

pub struct Tool;

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum LuaAction {
    /// Lint Lua files with `luacheck` (analogous to `cargo clippy`).
    Lint,
    /// Check formatting with `stylua --check` without modifying files.
    FmtCheck,
    /// Format Lua files in-place with `stylua`.
    Format,
    /// Run the test suite with `busted`.
    Test,
    /// Install a LuaRocks dependency (`luarocks install [--local] <package> [version]`).
    RocksAdd,
    /// List installed LuaRocks packages (`luarocks list`).
    RocksList,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LuaArgs {
    /// The Lua action to run.
    action: LuaAction,
    /// For `lint`, `fmt_check`, `format`, and `test`: an optional file or directory path (relative to the workspace) to scope the operation. Defaults to the workspace root.
    #[serde(default)]
    path: String,
    /// For `rocks_add`: the LuaRocks package name (e.g. `lua-cjson`). Required.
    #[serde(default)]
    package: String,
    /// For `rocks_add`: an optional version constraint (e.g. `2.1`, `>=2.0`).
    #[serde(default)]
    version: String,
    /// Optional project directory (relative to CWD, or absolute/`~/` under allowed roots). Defaults to CWD.
    #[serde(default)]
    dir: Option<String>,
}

/// Validate a LuaRocks package name. Package names are bare identifiers that may
/// contain hyphens and dots (e.g. `lua-cjson`, `socket`), but never flags,
/// whitespace, control characters, or path-traversal segments.
fn validate_rocks_package(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("'package' is required for rocks_add");
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'package' cannot start with '-': '{trimmed}'");
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
        || trimmed.contains(['/', '\\'])
        || matches!(trimmed, "." | "..")
    {
        bail!("Invalid characters in 'package': '{trimmed}'");
    }
    Ok(trimmed.to_string())
}

/// Validate an optional LuaRocks version constraint. Allows a single token such
/// as `2.1`, `>=2.0`, or `==1.0.4` while blocking flags, whitespace, control
/// characters, and path-traversal segments (multi-token constraints are not
/// expressible here by design).
fn validate_rocks_version(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'version' cannot start with '-': '{trimmed}'");
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
        || trimmed.contains(['/', '\\'])
        || matches!(trimmed, "." | "..")
    {
        bail!("Invalid characters in 'version': '{trimmed}'");
    }
    Ok(Some(trimmed.to_string()))
}

impl ToolMeta for Tool {
    const NAME: &'static str = "lua";
    const DESCRIPTION: &'static str = "Executes Lua development commands (lint, fmt_check, format, test, rocks_add, rocks_list) within the workspace. Wraps luacheck, stylua, busted, and luarocks behind validated subactions.";
    const SUBACTIONS: &'static [&'static str] = &[
        "lint",
        "fmt_check",
        "format",
        "test",
        "rocks_add",
        "rocks_list",
    ];
    const PARAM_HINT: &'static str =
        "<lint|fmt_check|format|test|rocks_add|rocks_list> [path|package] [version=...]";
    const SHORT_SUMMARY: &'static str =
        "Run the Lua toolchain (luacheck, stylua, busted, luarocks) via validated subactions.";
    type Args = LuaArgs;

    fn positional_keys(
        _token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "rocks_add" => &["package", "version"],
            _ => &["path"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        if action.is_empty() {
            return None;
        }
        let detail = match action {
            "rocks_add" => args
                .get("package")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
            _ => args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
        };
        if detail.is_empty() {
            Some(action.to_string())
        } else {
            Some(format!("{action} {detail}"))
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let require_write = !matches!(
            args.action,
            LuaAction::Lint | LuaAction::FmtCheck | LuaAction::RocksList
        );
        let work_dir = ctx.resolve_command_dir(args.dir.as_deref(), require_write)?;
        let (program, cmd_args, empty_msg, timeout_secs) = build_command(&args, &work_dir, ctx)?;
        ctx.run_command_in_with_timeout(&work_dir, &program, &cmd_args, empty_msg, timeout_secs)
            .await
    }
}

/// Assemble the full argv for a request, returning the program name, arguments,
/// the message to report when the command produces no output, and the timeout.
fn build_command(
    args: &LuaArgs,
    work_dir: &std::path::Path,
    ctx: &ToolContext,
) -> Result<(String, Vec<String>, &'static str, u64)> {
    match args.action {
        LuaAction::Lint => {
            let mut cmd_args: Vec<String> = vec!["--no-color".into()];
            push_scoped_path(&mut cmd_args, &args.path, work_dir, ctx)?;
            Ok((
                "luacheck".to_string(),
                cmd_args,
                "luacheck reported no issues.",
                LUA_FOREGROUND_TIMEOUT_SECS,
            ))
        }
        LuaAction::FmtCheck => {
            let mut cmd_args: Vec<String> = vec!["--check".into()];
            push_scoped_path(&mut cmd_args, &args.path, work_dir, ctx)?;
            Ok((
                "stylua".to_string(),
                cmd_args,
                "All files are properly formatted.",
                LUA_FOREGROUND_TIMEOUT_SECS,
            ))
        }
        LuaAction::Format => {
            let mut cmd_args: Vec<String> = Vec::new();
            push_scoped_path(&mut cmd_args, &args.path, work_dir, ctx)?;
            Ok((
                "stylua".to_string(),
                cmd_args,
                "Formatted all Lua files.",
                LUA_FOREGROUND_TIMEOUT_SECS,
            ))
        }
        LuaAction::Test => {
            let mut cmd_args: Vec<String> = vec!["--output".into(), "plainTerminal".into()];
            push_scoped_path(&mut cmd_args, &args.path, work_dir, ctx)?;
            Ok((
                "busted".to_string(),
                cmd_args,
                "All busted tests passed.",
                LUA_TEST_TIMEOUT_SECS,
            ))
        }
        LuaAction::RocksAdd => {
            let package = validate_rocks_package(&args.package)?;
            let mut cmd_args: Vec<String> = vec!["install".into()];
            // Respect a project-local tree initialized via `luarocks init`
            // (`.luarocks/`), otherwise install into the user's local tree so
            // non-root runs don't fail writing to the system tree.
            if !work_dir.join(".luarocks").is_dir() {
                cmd_args.push("--local".into());
            }
            cmd_args.push(package);
            if let Some(version) = validate_rocks_version(&args.version)? {
                cmd_args.push(version);
            }
            Ok((
                "luarocks".to_string(),
                cmd_args,
                "Dependency installed.",
                LUA_NETWORK_TIMEOUT_SECS,
            ))
        }
        LuaAction::RocksList => Ok((
            "luarocks".to_string(),
            vec!["list".into()],
            "No packages listed.",
            LUA_FOREGROUND_TIMEOUT_SECS,
        )),
    }
}

/// Append a validated, existing path argument scoped to `work_dir`. When `raw` is
/// empty or `"."`, defaults to `.` so the tool operates on the whole tree.
fn push_scoped_path(
    cmd_args: &mut Vec<String>,
    raw: &str,
    work_dir: &std::path::Path,
    ctx: &ToolContext,
) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        cmd_args.push(".".into());
        return Ok(());
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'path' cannot start with '-': '{trimmed}'");
    }
    let target = work_dir.join(super::executor::utils::path::validate_relative_path(
        trimmed,
    )?);
    if !target.exists() {
        bail!("Target path does not exist: '{trimmed}'");
    }
    let canon = super::executor::utils::path::ensure_within_root(&target, work_dir, trimmed)?;
    let skip_hidden = work_dir != ctx.root;
    ctx.ensure_not_excluded_under_opts(&canon, work_dir, skip_hidden)?;
    let rel = pathdiff::diff_paths(&canon, work_dir)
        .unwrap_or(canon)
        .to_string_lossy()
        .into_owned();
    if rel.is_empty() {
        cmd_args.push(".".into());
    } else if rel.starts_with('-') {
        cmd_args.push(format!("./{rel}"));
    } else {
        cmd_args.push(rel);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{LuaArgs, build_command, validate_rocks_package, validate_rocks_version};
    use crate::config::Config;
    use crate::tools::{SessionToolState, ToolContext};
    use tempfile::TempDir;

    fn lua_args(action: &str) -> LuaArgs {
        LuaArgs {
            action: serde_json::from_value(serde_json::json!(action)).unwrap(),
            path: String::new(),
            package: String::new(),
            version: String::new(),
            dir: None,
        }
    }

    fn test_ctx() -> (TempDir, ToolContext) {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            workspace: Some(dir.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        let ctx = ToolContext::new(&cfg, None, None, &SessionToolState::default(), 1024).unwrap();
        (dir, ctx)
    }

    #[test]
    fn lua_args_rejects_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "lua",
            &serde_json::json!({
                "action": "lint",
                "crate_name": "foo"
            }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Invalid arguments provided to lua"),
            "unexpected error: {msg}"
        );
        assert!(
            msg.contains(
                "unknown field `crate_name`, expected one of `action`, `path`, `package`, `version`, `dir`"
            ),
            "unexpected error: {msg}"
        );
    }

    fn build_cmd(
        args: &LuaArgs,
        ctx: &ToolContext,
    ) -> anyhow::Result<(String, Vec<String>, &'static str, u64)> {
        build_command(args, &ctx.root, ctx)
    }

    #[test]
    fn lint_uses_no_color_and_scopes_path() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("lint");
        let (program, cmd_args, _, _) = build_cmd(&a, &ctx).unwrap();
        assert_eq!(program, "luacheck");
        assert_eq!(cmd_args, vec!["--no-color", "."]);

        std::fs::create_dir(ctx.root.join("src")).unwrap();
        std::fs::write(ctx.root.join("src/app.lua"), "return {}\n").unwrap();
        let mut scoped = lua_args("lint");
        scoped.path = "src/app.lua".into();
        let (_, scoped_args, _, _) = build_cmd(&scoped, &ctx).unwrap();
        assert_eq!(scoped_args, vec!["--no-color", "src/app.lua"]);
    }

    #[test]
    fn fmt_check_and_format_use_stylua() {
        let (_dir, ctx) = test_ctx();
        let check = lua_args("fmt_check");
        let (p1, c1, _, _) = build_cmd(&check, &ctx).unwrap();
        assert_eq!(p1, "stylua");
        assert_eq!(c1, vec!["--check", "."]);

        let fmt = lua_args("format");
        let (p2, c2, _, _) = build_cmd(&fmt, &ctx).unwrap();
        assert_eq!(p2, "stylua");
        assert_eq!(c2, vec!["."]);
    }

    #[test]
    fn test_uses_busted_plain_terminal() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("test");
        let (program, cmd_args, _, timeout) = build_cmd(&a, &ctx).unwrap();
        assert_eq!(program, "busted");
        assert_eq!(cmd_args, vec!["--output", "plainTerminal", "."]);
        assert_eq!(timeout, super::LUA_TEST_TIMEOUT_SECS);
    }

    #[test]
    fn scoped_path_blocks_flag_injection_traversal_excluded_and_missing() {
        let (_dir, ctx) = test_ctx();
        std::fs::create_dir_all(ctx.root.join(".luarocks")).unwrap();
        std::fs::write(ctx.root.join(".luarocks/config.lua"), "").unwrap();
        std::fs::create_dir_all(ctx.root.join("lua_modules")).unwrap();
        std::fs::write(ctx.root.join("lua_modules/mod.lua"), "").unwrap();
        std::fs::write(ctx.root.join("-weird.lua"), "return 1\n").unwrap();

        for action in ["lint", "fmt_check", "format", "test"] {
            for bad_path in [
                "--config=evil.lua",
                "--lua=/bin/sh",
                "--helper=evil.lua",
                "-",
                "-c",
                "../outside.lua",
                "/etc/passwd",
                ".luarocks/config.lua",
                "lua_modules/mod.lua",
                "missing.lua",
            ] {
                let mut a = lua_args(action);
                a.path = bad_path.into();
                assert!(
                    build_cmd(&a, &ctx).is_err(),
                    "expected action={action} path={bad_path:?} to be rejected"
                );
            }

            // `.` and `./` normalize to `.`.
            for root_path in [".", "./"] {
                let mut a = lua_args(action);
                a.path = root_path.into();
                let (_, cmd_args, _, _) = build_cmd(&a, &ctx).unwrap();
                assert_eq!(cmd_args.last().map(String::as_str), Some("."));
            }

            // Existing leading-dash file via `./-weird.lua` stays prefixed with `./`.
            let mut dash = lua_args(action);
            dash.path = "./-weird.lua".into();
            let (_, cmd_args, _, _) = build_cmd(&dash, &ctx).unwrap();
            assert_eq!(cmd_args.last().map(String::as_str), Some("./-weird.lua"));
        }
    }

    #[test]
    fn rocks_add_uses_install_and_respects_project_tree() {
        let (_dir, ctx) = test_ctx();
        let mut a = lua_args("rocks_add");
        a.package = "lua-cjson".into();
        a.version = "2.1".into();
        let (program, cmd_args, _, timeout) = build_cmd(&a, &ctx).unwrap();
        assert_eq!(program, "luarocks");
        assert_eq!(cmd_args, vec!["install", "--local", "lua-cjson", "2.1"]);
        assert_eq!(timeout, super::LUA_NETWORK_TIMEOUT_SECS);

        // When `.luarocks/` exists in the workspace (e.g. via `luarocks init`),
        // omit `--local` so LuaRocks installs into the project-local tree.
        std::fs::create_dir(ctx.root.join(".luarocks")).unwrap();
        let (_, proj_args, _, _) = build_cmd(&a, &ctx).unwrap();
        assert_eq!(proj_args, vec!["install", "lua-cjson", "2.1"]);

        // Missing package fails.
        let no_pkg = lua_args("rocks_add");
        assert!(build_cmd(&no_pkg, &ctx).is_err());

        // Flag injection in package or version is rejected.
        let mut evil_pkg = lua_args("rocks_add");
        evil_pkg.package = "--config=evil".into();
        assert!(build_cmd(&evil_pkg, &ctx).is_err());

        let mut evil_ver = lua_args("rocks_add");
        evil_ver.package = "lua-cjson".into();
        evil_ver.version = "--tree=/tmp/evil".into();
        assert!(build_cmd(&evil_ver, &ctx).is_err());
    }

    #[test]
    fn rocks_list_builds_argv() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("rocks_list");
        let (program, cmd_args, _, _) = build_cmd(&a, &ctx).unwrap();
        assert_eq!(program, "luarocks");
        assert_eq!(cmd_args, vec!["list"]);
    }

    #[test]
    fn rocks_package_and_version_validation() {
        assert_eq!(validate_rocks_package("lua-cjson").unwrap(), "lua-cjson");
        assert_eq!(validate_rocks_package("  socket  ").unwrap(), "socket");
        assert_eq!(validate_rocks_version("").unwrap(), None);
        assert_eq!(
            validate_rocks_version("  >=2.0  ").unwrap(),
            Some(">=2.0".into())
        );

        let invalid_tokens = [
            "-flag",
            "--config=x",
            "a/b",
            "a b",
            "a\\b",
            "a\nb",
            "a\x0cb",
            "a\u{00a0}b",
            ".",
            "..",
        ];
        assert!(validate_rocks_package("").is_err());
        for bad in invalid_tokens {
            assert!(
                validate_rocks_package(bad).is_err(),
                "expected invalid package {bad:?} to be rejected"
            );
            assert!(
                validate_rocks_version(bad).is_err(),
                "expected invalid version {bad:?} to be rejected"
            );
        }
    }
}
