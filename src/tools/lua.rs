//! `lua` tool: a purpose-built runner for the common Lua development workflow.
//!
//! Wraps the standard Lua toolchain behind validated subactions so the model
//! never composes raw shell commands:
//! - `run`        — execute a script with `lua` or `luajit` (foreground, timed)
//! - `lint`       — `luacheck` (the standard linter; analogous to `cargo clippy`)
//! - `fmt_check`  — `stylua --check` (formatting check without modifying files)
//! - `format`     — `stylua` (format in place)
//! - `test`       — `busted` (the most common Lua test runner)
//! - `rocks_add`  — `luarocks install <package>` (install a dependency)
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
/// `luarocks install` fetches the rocks index and resolves the dependency graph,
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
    /// Install a LuaRocks dependency (`luarocks install [--local] <package> [version]`).
    RocksAdd,
    /// List installed LuaRocks packages (`luarocks list`).
    RocksList,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum LuaInterpreter {
    /// Standard Lua interpreter (`lua`).
    #[default]
    Lua,
    /// LuaJIT interpreter (`luajit`).
    Luajit,
}

impl LuaInterpreter {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Lua => "lua",
            Self::Luajit => "luajit",
        }
    }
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
    interpreter: Option<LuaInterpreter>,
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
            // The script must exist as a file and stay within the workspace.
            let canon = ctx.resolve_existing_path(script)?;
            if !canon.is_file() {
                bail!("Script path is not a file: '{script}'");
            }
            let rel = pathdiff::diff_paths(&canon, &ctx.root)
                .unwrap_or(canon)
                .to_string_lossy()
                .into_owned();

            let interpreter = args.interpreter.unwrap_or_default().as_str();
            let extra = validate_run_args(&args.args)?;
            let mut cmd_args: Vec<String> = vec!["--".into(), rel];
            cmd_args.extend(extra);
            Ok((
                interpreter.to_string(),
                cmd_args,
                "Script executed with no output.",
                LUA_RUN_TIMEOUT_SECS,
            ))
        }
        LuaAction::Lint => {
            let mut cmd_args: Vec<String> = vec!["--no-color".into()];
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
            let mut cmd_args: Vec<String> = vec!["--output".into(), "plainTerminal".into()];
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
            let mut cmd_args: Vec<String> = vec!["install".into()];
            // Respect a project-local tree initialized via `luarocks init`
            // (`.luarocks/`), otherwise install into the user's local tree so
            // non-root runs don't fail writing to the system tree.
            if !ctx.root.join(".luarocks").is_dir() {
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
            LUA_RUN_TIMEOUT_SECS,
        )),
    }
}

/// Append a validated, existing, workspace-scoped path argument. When `raw` is
/// empty or `"."`, defaults to the workspace root (`.`) so the tool operates on
/// the whole tree.
fn push_scoped_path(cmd_args: &mut Vec<String>, raw: &str, ctx: &ToolContext) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        cmd_args.push(".".into());
        return Ok(());
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'path' cannot start with '-': '{trimmed}'");
    }
    let canon = ctx.resolve_existing_path(trimmed)?;
    let rel = pathdiff::diff_paths(&canon, &ctx.root)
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
    use super::{
        LuaArgs, LuaInterpreter, build_command, validate_rocks_package, validate_rocks_version,
        validate_run_args,
    };
    use crate::config::Config;
    use crate::tools::{SessionToolState, ToolContext};
    use tempfile::TempDir;

    fn lua_args(action: &str) -> LuaArgs {
        LuaArgs {
            action: serde_json::from_value(serde_json::json!(action)).unwrap(),
            script: String::new(),
            args: String::new(),
            path: String::new(),
            package: String::new(),
            version: String::new(),
            interpreter: None,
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
    fn lua_args_validates_interpreter_enum() {
        for valid in [
            serde_json::json!({ "action": "run" }),
            serde_json::json!({ "action": "run", "interpreter": null }),
            serde_json::json!({ "action": "run", "interpreter": "lua" }),
            serde_json::json!({ "action": "run", "interpreter": "luajit" }),
        ] {
            crate::tools::deserialize_tool_args("lua", &valid).unwrap();
        }

        for invalid in ["luajitt", "LuaJIT", "lua5.4", "python", ""] {
            let err = crate::tools::deserialize_tool_args(
                "lua",
                &serde_json::json!({
                    "action": "run",
                    "interpreter": invalid
                }),
            )
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("unknown variant"),
                "expected unknown variant error for {invalid:?}, got: {msg}"
            );
        }
    }

    #[test]
    fn run_requires_script_and_rejects_flag_injection_and_dirs() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("run");
        assert!(build_command(&a, &ctx).is_err(), "missing script must fail");

        let mut evil = lua_args("run");
        evil.script = "--version".into();
        assert!(
            build_command(&evil, &ctx).is_err(),
            "script starting with '-' must be rejected"
        );

        std::fs::create_dir(ctx.root.join("subdir")).unwrap();
        let mut dir_arg = lua_args("run");
        dir_arg.script = "subdir".into();
        assert!(
            build_command(&dir_arg, &ctx).is_err(),
            "directory script path must be rejected"
        );
    }

    #[test]
    fn run_rejects_nonexistent_script() {
        let (_dir, ctx) = test_ctx();
        let mut a = lua_args("run");
        a.script = "does_not_exist.lua".into();
        assert!(build_command(&a, &ctx).is_err());
    }

    #[test]
    fn run_builds_expected_argv_with_interpreter_and_args() {
        let (_dir, ctx) = test_ctx();
        std::fs::write(ctx.root.join("hello.lua"), "print('hi')\n").unwrap();
        std::fs::write(ctx.root.join("-dash.lua"), "print('dash')\n").unwrap();

        let mut a = lua_args("run");
        a.script = "hello.lua".into();
        a.args = "--flag \"a b\" --x=1".into();
        a.interpreter = Some(LuaInterpreter::Luajit);
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luajit");
        assert_eq!(cmd_args, vec!["--", "hello.lua", "--flag", "a b", "--x=1"]);
        assert_eq!(timeout, super::LUA_RUN_TIMEOUT_SECS);

        // Default interpreter is `lua`.
        let mut plain = lua_args("run");
        plain.script = "hello.lua".into();
        let (program2, cmd_args2, _, _) = build_command(&plain, &ctx).unwrap();
        assert_eq!(program2, "lua");
        assert_eq!(cmd_args2, vec!["--", "hello.lua"]);

        // A leading-dash file passed via `./-dash.lua` stays behind `--`.
        let mut dash = lua_args("run");
        dash.script = "./-dash.lua".into();
        let (program3, cmd_args3, _, _) = build_command(&dash, &ctx).unwrap();
        assert_eq!(program3, "lua");
        assert_eq!(cmd_args3, vec!["--", "-dash.lua"]);
    }

    #[test]
    fn run_rejects_unmatched_quotes_in_args() {
        let (_dir, ctx) = test_ctx();
        std::fs::write(ctx.root.join("hello.lua"), "print('hi')\n").unwrap();

        let mut a = lua_args("run");
        a.script = "hello.lua".into();
        a.args = r#"--msg "unterminated"#.into();
        assert!(build_command(&a, &ctx).is_err());
    }

    #[test]
    fn lint_uses_no_color_and_scopes_path() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("lint");
        let (program, cmd_args, _, _) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luacheck");
        assert_eq!(cmd_args, vec!["--no-color", "."]);

        std::fs::create_dir(ctx.root.join("src")).unwrap();
        std::fs::write(ctx.root.join("src/app.lua"), "return {}\n").unwrap();
        let mut scoped = lua_args("lint");
        scoped.path = "src/app.lua".into();
        let (_, scoped_args, _, _) = build_command(&scoped, &ctx).unwrap();
        assert_eq!(scoped_args, vec!["--no-color", "src/app.lua"]);
    }

    #[test]
    fn fmt_check_and_format_use_stylua() {
        let (_dir, ctx) = test_ctx();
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
    fn test_uses_busted_plain_terminal() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("test");
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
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
                    build_command(&a, &ctx).is_err(),
                    "expected action={action} path={bad_path:?} to be rejected"
                );
            }

            // `.` and `./` normalize to `.`.
            for root_path in [".", "./"] {
                let mut a = lua_args(action);
                a.path = root_path.into();
                let (_, cmd_args, _, _) = build_command(&a, &ctx).unwrap();
                assert_eq!(cmd_args.last().map(String::as_str), Some("."));
            }

            // Existing leading-dash file via `./-weird.lua` stays prefixed with `./`.
            let mut dash = lua_args(action);
            dash.path = "./-weird.lua".into();
            let (_, cmd_args, _, _) = build_command(&dash, &ctx).unwrap();
            assert_eq!(cmd_args.last().map(String::as_str), Some("./-weird.lua"));
        }
    }

    #[test]
    fn rocks_add_uses_install_and_respects_project_tree() {
        let (_dir, ctx) = test_ctx();
        let mut a = lua_args("rocks_add");
        a.package = "lua-cjson".into();
        a.version = "2.1".into();
        let (program, cmd_args, _, timeout) = build_command(&a, &ctx).unwrap();
        assert_eq!(program, "luarocks");
        assert_eq!(cmd_args, vec!["install", "--local", "lua-cjson", "2.1"]);
        assert_eq!(timeout, super::LUA_NETWORK_TIMEOUT_SECS);

        // When `.luarocks/` exists in the workspace (e.g. via `luarocks init`),
        // omit `--local` so LuaRocks installs into the project-local tree.
        std::fs::create_dir(ctx.root.join(".luarocks")).unwrap();
        let (_, proj_args, _, _) = build_command(&a, &ctx).unwrap();
        assert_eq!(proj_args, vec!["install", "lua-cjson", "2.1"]);

        // Missing package fails.
        let no_pkg = lua_args("rocks_add");
        assert!(build_command(&no_pkg, &ctx).is_err());

        // Flag injection in package or version is rejected.
        let mut evil_pkg = lua_args("rocks_add");
        evil_pkg.package = "--config=evil".into();
        assert!(build_command(&evil_pkg, &ctx).is_err());

        let mut evil_ver = lua_args("rocks_add");
        evil_ver.package = "lua-cjson".into();
        evil_ver.version = "--tree=/tmp/evil".into();
        assert!(build_command(&evil_ver, &ctx).is_err());
    }

    #[test]
    fn rocks_list_builds_argv() {
        let (_dir, ctx) = test_ctx();
        let a = lua_args("rocks_list");
        let (program, cmd_args, _, _) = build_command(&a, &ctx).unwrap();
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
