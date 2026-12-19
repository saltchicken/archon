//! `lua` tool: a purpose-built runner for the common Lua development workflow.
//!
//! Wraps the standard Lua toolchain behind validated subactions so the model
//! never composes raw shell commands:
//! - `run`        — execute a script with `lua` or `luajit` (foreground, timed)
//! - `lint`       — `luacheck` (the standard linter; analogous to `cargo clippy`)
//! - `fmt_check`  — `stylua --check` (formatting check without modifying files)
//! - `format`     — `stylua` (format in place)
//! - `test`       — `busted` (the most common Lua test runner)
//! - `rocks_add`  — `luarocks add <package>` (add a dependency)
//! - `rocks_list` — `luarocks list` (list installed packages)
//!
//! All user-supplied identifiers, paths, and argument lists are validated to
//! block flag injection (`-…`) and shell metacharacters before being passed to
//! the underlying binary.

use super::{AsyncTool, ToolContext, ToolMeta};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

/// Foreground script execution budget. Lua scripts are typically short-lived
/// CLI tools; a generous-but-bounded timeout avoids hanging on a stuck script.
const LUA_RUN_TIMEOUT_SECS: u64 = 120;
/// `busted` compiles/loads the whole spec tree (and its dependencies) before
/// running, so it gets a more generous budget than a single script run.
const LUA_TEST_TIMEOUT_SECS: u64 = 300;
/// `luarocks add` fetches the rocks index and resolves the dependency graph,
/// so it is network-bound; give it a generous budget to avoid spurious timeouts.
const LUA_NETWORK_TIMEOUT_SECS: u64 = 300;

pub struct Tool;

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum LuaAction {
    /// Execute a Lua script with the `lua` or `luajit` interpreter (`lua <script> [args]`).
    Run,
    /// Lint Lua files with `luacheck` (analogous to `cargo clippy`).
    Lint,
    /// Check formatting with `stylua --check` without modifying files.
    FmtCheck,
    /// Format Lua files in-place with `stylua`.
    Format,
    /// Run the test suite with `busted`.
    Test,
    /// Add a LuaRocks dependency (`luarocks add <package>[@<version>]`).
    RocksAdd,
    /// List installed LuaRocks packages (`luarocks list`).
    RocksList,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LuaArgs {
    /// The Lua action to run.
    action: LuaAction,
    /// For `run`: the script file path (relative to the workspace). Required.
    #[serde(default)]
    script: String,
    /// For `run`: arguments passed to the script after the script name (split using POSIX shell quoting rules).
    #[serde(default)]
    args: String,
    /// For `lint`, `fmt_check`, `format`, and `test`: an optional file or directory path (relative to the workspace) to scope the operation. Defaults to the workspace root.
    #[serde(default)]
    path: String,
    /// For `rocks_add`: the LuaRocks package name (e.g. `lua-cjson`). Required.
    #[serde(default)]
    package: String,
    /// For `rocks_add`: an optional version constraint (e.g. `2.1`, `>=2.0`).
    #[serde(default)]
    version: String,
    /// For `run`: the interpreter to use — `lua` (default) or `luajit`.
    #[serde(default)]
    interpreter: String,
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
    if trimmed.contains(['\0', '\n', '\r', ' ', '\t', '/', '\\']) {
        bail!("Invalid characters in 'package': '{trimmed}'");
    }
    Ok(trimmed.to_string())
}

/// Validate an optional LuaRocks version constraint. Allows a single token such
/// as `2.1`, `>=2.0`, or `==1.0.4` while blocking flags, whitespace, and control
/// characters (multi-token constraints are not expressible here by design).
fn validate_rocks_version(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'version' cannot start with '-': '{trimmed}'");
    }
    if trimmed.contains(['\0', '\n', '\r', ' ', '\t', '/', '\\']) {
        bail!("Invalid characters in 'version': '{trimmed}'");
    }
    Ok(Some(trimmed.to_string()))
}

/// Split a script-`args` string into argv using POSIX shell quoting rules.
/// These are passed *after* the script name, so the interpreter never interprets
/// them as its own flags (leading `-` is allowed). Control characters are
/// rejected to keep the argv well-formed.
fn validate_run_args(raw: &str) -> Result<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.chars().any(char::is_control) {
        bail!("Invalid characters in 'args': '{trimmed}'");
    }
    shlex::split(trimmed).ok_or_else(|| {
        anyhow::anyhow!("Unmatched quotes or trailing escape in 'args': '{trimmed}'")
    })
}

/// Resolve the interpreter binary name for `run`, whitelisting `lua` and
/// `luajit` so an arbitrary executable can never be launched.
fn resolve_interpreter(raw: &str) -> &'static str {
    match raw.trim() {
        "luajit" => "luajit",
        _ => "lua",
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "lua";
    const DESCRIPTION: &'static str = "Executes Lua development commands (run, lint, fmt_check, format, test, rocks_add, rocks_list) within the workspace. Wraps lua/luajit, luacheck, stylua, busted, and luarocks behind validated subactions.";
    const SUBACTIONS: &'static [&'static str] = &[
        "run",
        "lint",
        "fmt_check",
        "format",
        "test",
        "rocks_add",
        "rocks_list",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("run");
    const PARAM_HINT: &'static str = "<run|lint|fmt_check|format|test|rocks_add|rocks_list> [script|path|package] [args=...] [interpreter=lua|luajit]";
    const SHORT_SUMMARY: &'static str = "Run Lua scripts and the Lua toolchain (luacheck, stylua, busted, luarocks) via validated subactions.";
    type Args = LuaArgs;

    fn positional_keys(
        _token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "run" => &["script", "args"],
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
            "run" => args
                .get("script")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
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
        let (program, cmd_args, empty_msg, timeout_secs) = build_command(&args, ctx)?;
        ctx.run_command_with_timeout(&program, &cmd_args, empty_msg, timeout_secs)
            .await
    }
}

/// Assemble the full argv for a request, returning the program name, arguments,
/// the message to report when the command produces no output, and the timeout.
fn build_command(
    args: &LuaArgs,
    ctx: &ToolContext,
) -> Result<(String, Vec<String>, &'static str, u64)> {
    match args.action {
        LuaAction::Run => {
            let script = args.script.trim();
            if script.is_empty() {
                bail!("'script' is required for lua run");
            }
            if script.starts_with('-') {
                bail!("Security violation: 'script' cannot start with '-': '{script}'");
            }
            // The script must exist and stay within the workspace.
            let canon = ctx.resolve_existing_path(script)?;
            let rel = pathdiff::diff_paths(&canon, &ctx.root)
                .unwrap_or(canon)
                .to_string_lossy()
                .into_owned();

            let interpreter = resolve_interpreter(&args.interpreter);
            let extra = validate_run_args(&args.args)?;
            let mut cmd_args: Vec<String> = vec![rel];
            cmd_args.extend(extra);
            Ok((
                interpreter.to_string(),
                cmd_args,
                "Script executed with no output.",
                LUA_RUN_TIMEOUT_SECS,
            ))
        }
        LuaAction::Lint => {
            let mut cmd_args: Vec<String> = vec!["--color".into(), "never".into()];
            push_scoped_path(&mut cmd_args, &args.path, ctx)?;
            Ok((
                "luacheck".to_string(),
                cmd_args,
                "luacheck reported no issues.",
                LUA_RUN_TIMEOUT_SECS,
            ))
        }
        LuaAction::FmtCheck => {
            let mut cmd_args: Vec<String> = vec!["--check".into()];
            push_scoped_path(&mut cmd_args, &args.path, ctx)?;
            Ok((
                "stylua".to_string(),
                cmd_args,
                "All files are properly formatted.",
                LUA_RUN_TIMEOUT_SECS,
            ))
        }
        LuaAction::Format => {
            let mut cmd_args: Vec<String> = Vec::new();
            push_scoped_path(&mut cmd_args, &args.path, ctx)?;
            Ok((
                "stylua".to_string(),
                cmd_args,
                "Formatted all Lua files.",
                LUA_RUN_TIMEOUT_SECS,
            ))
        }
        LuaAction::Test => {
            let mut cmd_args: Vec<String> = vec!["--output".into(), "utfT".into()];
            push_scoped_path(&mut cmd_args, &args.path, ctx)?;
            Ok((
                "busted".to_string(),
                cmd_args,
                "All busted tests passed.",
                LUA_TEST_TIMEOUT_SECS,
            ))
        }
        LuaAction::RocksAdd => {
            let package = validate_rocks_package(&args.package)?;
            let mut cmd_args: Vec<String> = vec!["add".into(), package];
            if let Some(version) = validate_rocks_version(&args.version)? {
                cmd_args.push(version);
            }
            Ok((
                "luarocks".to_string(),
                cmd_args,
                "Dependency added.",
                LUA_NETWORK_TIMEOUT_SECS,
            ))
        }
        LuaAction::RocksList => Ok((
            "luarocks".to_string(),
            vec!["list".into()],
            "No packages listed.",
            LUA_RUN_TIMEOUT_SECS,
        )),
    }
}

/// Append a validated, workspace-scoped path argument. When `raw` is empty,
/// defaults to the workspace root (`.`) so the tool operates on the whole tree.
fn push_scoped_path(cmd_args: &mut Vec<String>, raw: &str, ctx: &ToolContext) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        cmd_args.push(".".into());
        return Ok(());
    }
    let rel = ctx
        .validate_scoped_relative_path(trimmed)?
        .to_string_lossy()
        .into_owned();
    cmd_args.push(rel);
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{LuaArgs, build_command, validate_rocks_package, validate_run_args};
    use crate::config::Config;
    use crate::tools::{SessionToolState, ToolContext};

    fn lua_args(action: &str) -> LuaArgs {
        LuaArgs {
            action: serde_json::from_value(serde_json::json!(action)).unwrap(),
            script: String::new(),
            args: String::new(),
            path: String::new(),
            package: String::new(),
            version: String::new(),
            interpreter: String::new(),
        }
    }

    fn test_ctx() -> ToolContext {
        ToolContext::new(
            &Config::default(),
            None,
            None,
            &SessionToolState::default(),
            1024,
        )
        .unwrap()
    }

    #[test]
    fn lua_args_rejects_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "lua",
            &serde_json::json!({
                "action": "run",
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
                "unknown field `crate_name`, expected one of `action`, `script`, `args`, `path`, `package`, `version`, `interpreter`"
            ),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn run_requires_script_and_rejects_flag_injection() {
        let ctx = test_ctx();
        let a = lua_args("run");
        assert!(build_command(&a, &ctx).is_err(), "missing script must fail");

        let mut evil = lua_args("run");
        evil.script = "--version".into();
        assert!(
            build_command(&evil, &ctx).is_err(),
            "script starting with '-' must be rejected"
        );
    }

    #[test]
    fn run_rejects_nonexistent_script() {
        let ctx = test_ctx();
        let mut a = lua_args("run");
        a.script = "does_not_exist.lua".into();
        assert!(build_command(&a, &ctx).is_err());
    }

    #[test]
    fn run_builds_expected_argv_with_interpreter_and_args() {
        // Create a real script inside the workspace so path resolution succeeds.
        let ctx = test_ctx();
        let script_path = ctx.root.join("hello_a.lua");
        std::fs::write(&script_path, "print('hi')\n").unwrap();

        let mut a = lua_args("run");
        a.script = "hello_a.lua".into();
        a.args = "--flag \"a b\" --x=1".into();
        a.interpreter = "luajit".into();
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luajit");
        assert_eq!(cmd_args, vec!["hello_a.lua", "--flag", "a b", "--x=1"]);
        assert_eq!(timeout, super::LUA_RUN_TIMEOUT_SECS);

        // Default interpreter is `lua`.
        let mut plain = lua_args("run");
        plain.script = "hello_a.lua".into();
        let (program2, cmd_args2, _, _) = build_command(&plain, &ctx).unwrap();
        assert_eq!(program2, "lua");
        assert_eq!(cmd_args2, vec!["hello_a.lua"]);

        std::fs::remove_file(&script_path).ok();
    }

    #[test]
    fn run_rejects_unmatched_quotes_in_args() {
        let ctx = test_ctx();
        let script_path = ctx.root.join("hello_b.lua");
        std::fs::write(&script_path, "print('hi')\n").unwrap();

        let mut a = lua_args("run");
        a.script = "hello_b.lua".into();
        a.args = r#"--msg "unterminated"#.into();
        assert!(build_command(&a, &ctx).is_err());

        std::fs::remove_file(&script_path).ok();
    }

    #[test]
    fn lint_defaults_to_workspace_root() {
        let ctx = test_ctx();
        let a = lua_args("lint");
        let (program, cmd_args, _, _) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luacheck");
        assert_eq!(cmd_args, vec!["--color", "never", "."]);
    }

    #[test]
    fn fmt_check_and_format_use_stylua() {
        let ctx = test_ctx();
        let check = lua_args("fmt_check");
        let (p1, c1, _, _) = build_command(&check, &ctx).unwrap();
        assert_eq!(p1, "stylua");
        assert_eq!(c1, vec!["--check", "."]);

        let fmt = lua_args("format");
        let (p2, c2, _, _) = build_command(&fmt, &ctx).unwrap();
        assert_eq!(p2, "stylua");
        assert_eq!(c2, vec!["."]);
    }

    #[test]
    fn test_uses_busted() {
        let ctx = test_ctx();
        let a = lua_args("test");
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "busted");
        assert_eq!(cmd_args, vec!["--output", "utfT", "."]);
        assert_eq!(timeout, super::LUA_TEST_TIMEOUT_SECS);
    }

    #[test]
    fn rocks_add_builds_argv_and_validates_package() {
        let ctx = test_ctx();
        let mut a = lua_args("rocks_add");
        a.package = "lua-cjson".into();
        a.version = "2.1".into();
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luarocks");
        assert_eq!(cmd_args, vec!["add", "lua-cjson", "2.1"]);
        assert_eq!(timeout, super::LUA_NETWORK_TIMEOUT_SECS);

        // Missing package fails.
        let no_pkg = lua_args("rocks_add");
        assert!(build_command(&no_pkg, &ctx).is_err());

        // Flag injection in package is rejected.
        let mut evil = lua_args("rocks_add");
        evil.package = "--config=evil".into();
        assert!(build_command(&evil, &ctx).is_err());
    }

    #[test]
    fn rocks_list_builds_argv() {
        let ctx = test_ctx();
        let a = lua_args("rocks_list");
        let (program, cmd_args, _, _) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luarocks");
        assert_eq!(cmd_args, vec!["list"]);
    }

    #[test]
    fn rocks_package_validation() {
        assert_eq!(validate_rocks_package("lua-cjson").unwrap(), "lua-cjson");
        assert_eq!(validate_rocks_package("  socket  ").unwrap(), "socket");
        for bad in ["", "-flag", "--config=x", "a/b", "a b", "a\\b", "a\nb"] {
            assert!(
                validate_rocks_package(bad).is_err(),
                "expected invalid package {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn run_args_splitting() {
        assert_eq!(validate_run_args("").unwrap(), Vec::<String>::new());
        assert_eq!(
            validate_run_args("--a \"b c\" --d=1").unwrap(),
            vec!["--a", "b c", "--d=1"]
        );
        assert!(validate_run_args(r#""unterminated"#).is_err());
        assert!(validate_run_args("a\nb").is_err());
    }
}
