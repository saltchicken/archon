use super::{AsyncTool, ToolContext, ToolMeta, executor::utils::http::SsrfPolicy};
use crate::processes::{ProcessRegistry, SpawnOptions};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::{
    fmt::Write as _,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    path::Path,
    time::{Duration, Instant},
};
use tokio::net::TcpStream;

const CARGO_TIMEOUT_SECS: u64 = 120;
/// `cargo test` compiles test harnesses (and their dependencies) before running,
/// so it is given a more generous timeout than the other diagnostics.
const CARGO_TEST_TIMEOUT_SECS: u64 = 300;
/// Internal raw capture cap when parsing `cargo test` output into a compact
/// summary, ensuring large passing-test logs don't cut off `failures:` blocks.
const CARGO_TEST_RAW_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of individual failure output blocks included in a summary.
const MAX_FAILURE_BLOCKS: usize = 20;
/// Maximum lines kept per failure output block (head + tail).
const MAX_FAILURE_LINES: usize = 80;
/// Maximum lines kept for compiler build errors when `cargo test` fails to compile.
const MAX_BUILD_ERROR_LINES: usize = 120;
/// `cargo build --all-targets` performs full codegen and linking for every target
/// and the dependency tree, making it heavier than `check`/`clippy`; it gets the
/// same generous budget as `test`.
const CARGO_BUILD_TIMEOUT_SECS: u64 = 300;
/// `add` and `update` fetch the registry index and re-resolve the dependency
/// graph, so they are network-bound; give them a generous budget to avoid
/// spurious timeouts.
const CARGO_NETWORK_TIMEOUT_SECS: u64 = 300;
/// Max time to wait for a `cargo run` target to open its readiness port. This
/// covers compile + startup (matching the build budget); the wait bails early if
/// the process exits first.
const CARGO_RUN_READY_TIMEOUT_SECS: u64 = CARGO_BUILD_TIMEOUT_SECS;
/// Per-attempt timeout for localhost TCP readiness probes so a dropped packet
/// or stalled listener cannot hang past the readiness deadline.
const LOCAL_PORT_PROBE_TIMEOUT: Duration = Duration::from_millis(250);

pub struct Tool;

#[derive(Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum CargoAction {
    /// Check the package and all targets for compilation errors (`cargo check --all-targets`).
    Check,
    /// Run Clippy lints without modifying code (`cargo clippy --all-targets`).
    Clippy,
    /// Run all tests for the package and its targets (`cargo test --color never`).
    Test,
    /// Verify code formatting without modifying files (`cargo fmt --all --check`).
    FmtCheck,
    /// Format all workspace Rust code in-place (`cargo fmt --all`).
    Fmt,
    /// Build package documentation without dependencies (`cargo doc --no-deps`) to verify doc comments and intra-doc links.
    Doc,
    /// Inspect workspace packages and resolved metadata (`cargo metadata --no-deps --format-version 1`).
    Metadata,
    /// Display information about a package in the registry or dependency graph (`cargo info <package>`).
    Info,
    /// Display the dependency tree (`cargo tree`).
    Tree,
    /// Build the package and all targets (`cargo build --all-targets`).
    Build,
    /// Build and run a binary as a managed background job (`cargo run`), optionally waiting for it to open a port.
    Run,
    /// Add a dependency to `Cargo.toml` (`cargo add <name>[@<version>]`).
    Add,
    /// Update dependencies in `Cargo.lock` (`cargo update [<name>] [--precise <version>]`).
    Update,
}

impl CargoAction {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Clippy => "clippy",
            Self::Test => "test",
            Self::FmtCheck => "fmt_check",
            Self::Fmt => "fmt",
            Self::Doc => "doc",
            Self::Metadata => "metadata",
            Self::Info => "info",
            Self::Tree => "tree",
            Self::Build => "build",
            Self::Run => "run",
            Self::Add => "add",
            Self::Update => "update",
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CargoArgs {
    /// The Cargo action to run.
    action: CargoAction,
    /// Workspace package name (`--package <name>`) for build actions, or the
    /// dependency/crate name (required for `add`, optional for `update`,
    /// required for `info`).
    #[serde(default)]
    package: String,
    /// Optional binary target name (`--bin <name>`).
    #[serde(default)]
    bin: String,
    /// For `test`: optional test name filter substring (`cargo test <filter>`).
    #[serde(default)]
    filter: String,
    /// For `run`: arguments passed to the binary after `--` (split using POSIX shell quoting rules).
    #[serde(default)]
    args: String,
    /// For `run`: if set, wait until the process opens this local port (1-65535) before reporting ready.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u16"
    )]
    port: Option<u16>,
    /// For `test`: return raw, unsummarized Cargo/libtest output instead of a compact summary.
    #[serde(default)]
    raw: bool,
    /// Optional version: `@version` for `add`, or `--precise` for `update`.
    #[serde(default)]
    version: String,
    /// For `add`: register as a dev-dependency (`--dev`).
    #[serde(default)]
    dev: bool,
    /// For `add`: register as a build-dependency (`--build`).
    #[serde(default)]
    build_dep: bool,
    /// Comma-separated Cargo feature names to enable (`--features <f>`) for
    /// `check`, `clippy`, `test`, `build`, `run`, `doc`, `tree`, and `add`.
    /// Supports `pkg/feature` syntax.
    #[serde(default)]
    features: String,
    /// Enable all available features (`--all-features`) for `check`, `clippy`,
    /// `test`, `build`, `run`, `doc`, and `tree` (not valid for `add`).
    #[serde(default)]
    all_features: bool,
    /// Do not activate the `default` feature (`--no-default-features`) for
    /// `check`, `clippy`, `test`, `build`, `run`, `doc`, `tree`, and `add`.
    #[serde(default)]
    no_default_features: bool,
}

fn validate_identifier<'a>(raw: &'a str, field: &str) -> Result<Option<&'a str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: '{field}' cannot start with '-': '{trimmed}'");
    }
    if trimmed.contains(['\0', '\n', '\r', ' ', '\t', '/', '\\']) {
        bail!("Invalid characters in '{field}': '{trimmed}'");
    }
    Ok(Some(trimmed))
}

/// Validate a `cargo test` filter string (allows module paths like `a::b` and
/// doc-test paths like `src/lib.rs`, while blocking flag injection and whitespace).
fn validate_test_filter(raw: &str) -> Result<Option<&str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: 'filter' cannot start with '-': '{trimmed}'");
    }
    if trimmed.contains(['\0', '\n', '\r', ' ', '\t', '\\']) {
        bail!("Invalid characters in 'filter': '{trimmed}'");
    }
    Ok(Some(trimmed))
}

/// Validate a single Cargo feature name, allowing either a bare feature
/// identifier (`voice`) or a dependency/package-qualified name
/// (`transcribe-rs/whisper-cuda`), while blocking flag injection, whitespace,
/// control characters, and path-traversal segments.
fn validate_feature_name(raw: &str) -> Result<&str> {
    if raw.chars().any(|c| c.is_control() || c.is_whitespace()) || raw.contains('\\') {
        bail!("Invalid characters in 'features': '{raw}'");
    }
    if let Some((pkg, feat)) = raw.split_once('/') {
        if pkg.is_empty() || feat.is_empty() || feat.contains('/') {
            bail!("Invalid feature syntax in 'features': '{raw}'");
        }
        if matches!(pkg, "." | "..") || matches!(feat, "." | "..") {
            bail!("Invalid feature syntax in 'features': '{raw}'");
        }
        validate_identifier(pkg, "features")?;
        validate_identifier(feat, "features")?;
        Ok(raw)
    } else {
        if matches!(raw, "." | "..") {
            bail!("Invalid feature syntax in 'features': '{raw}'");
        }
        let Some(validated) = validate_identifier(raw, "features")? else {
            bail!("empty feature name in '{raw}'");
        };
        Ok(validated)
    }
}

/// Split a comma-separated `features` list into validated, non-empty names.
fn validate_features(raw: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(validate_feature_name(trimmed)?.to_string());
    }
    Ok(out)
}

/// Split an `args` string into the binary's argv using POSIX shell quoting
/// rules. These are passed after `--`, so cargo never interprets them as its
/// own flags (leading `-` is allowed). Control characters are rejected to keep
/// the argv well-formed.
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

/// Validate an optional readiness port (1-65535).
fn validate_port(port: Option<u16>) -> Result<Option<u16>> {
    match port {
        None => Ok(None),
        Some(0) => bail!("'port' must be between 1 and 65535"),
        Some(p) => Ok(Some(p)),
    }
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

/// Launch `cargo run` as a managed background job and (optionally) wait for it
/// to open its readiness port. Returns a message telling the agent how to watch,
/// talk to, and stop the job.
async fn spawn_run(args: &CargoArgs, http_policy: &SsrfPolicy, cwd: &Path) -> Result<String> {
    let (cmd_args, _empty_msg) = build_command_args(args)?;
    let port = validate_port(args.port)?;

    if let Some(port) = port
        && probe_local_port(port, LOCAL_PORT_PROBE_TIMEOUT)
            .await
            .is_some()
    {
        bail!("Port {port} is already in use on localhost before starting `cargo run`.");
    }

    let reg = ProcessRegistry::global();
    let job = reg
        .start_with(&SpawnOptions {
            command: "cargo".into(),
            args: cmd_args,
            cwd: Some(cwd.to_string_lossy().into_owned()),
            env: vec![],
            source: "cargo".into(),
        })
        .await?;

    match port {
        Some(port) => {
            let mut cleanup_guard = KillOnDrop::new(job.id.clone());
            let host_ip = match wait_for_port_with_timeout(
                port,
                Some(&job.id),
                Duration::from_secs(CARGO_RUN_READY_TIMEOUT_SECS),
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
                "Started `cargo run` as background job {} (pid {}) — ready on port {port}.\n\
                 Watch output: process action=output|poll id={}\n\
                 {talk_line}\n\
                 Stop it:      process action=kill id={}",
                job.id, job.pid, job.id, job.id
            ))
        }
        None => Ok(format!(
            "Started `cargo run` as background job {} (pid {}) — running.\n\
             Watch output: process action=output|poll id={}\n\
             Stop it:      process action=kill id={}",
            job.id, job.pid, job.id, job.id
        )),
    }
}

/// Poll until localhost (`127.0.0.1` or `::1`) accepts a TCP connection on `port`,
/// or the tracked job exits/disappears, or `timeout` elapses. Returns the
/// loopback IP that accepted the connection. Mirrors the browser tool's CDP
/// readiness wait.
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

impl ToolMeta for Tool {
    const NAME: &'static str = "cargo";
    const DESCRIPTION: &'static str = "Executes Cargo commands (check, clippy, test, fmt_check, fmt, doc, metadata, info, tree, build, run, add, update) within the workspace. `run` launches a binary as a managed background job.";
    const SUBACTIONS: &'static [&'static str] = &[
        "check",
        "clippy",
        "test",
        "fmt_check",
        "fmt",
        "doc",
        "metadata",
        "info",
        "tree",
        "build",
        "run",
        "add",
        "update",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("check");
    const PARAM_HINT: &'static str = "<check|clippy|test|fmt|fmt_check|doc|metadata|info|tree|build|run|add|update> [package] [bin=...] [features=...] [args=...] [port=...]";
    const SHORT_SUMMARY: &'static str = "Run Cargo commands (check, clippy, test, fmt, doc, build, run, add, update, metadata, info, tree). `run` starts a managed background job.";
    type Args = CargoArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "package"]
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        let package = args
            .get("package")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if action.is_empty() {
            return None;
        }
        if package.is_empty() {
            Some(action.to_string())
        } else {
            Some(format!("{action} {package}"))
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if matches!(args.action, CargoAction::Run) {
            let policy = SsrfPolicy::from_config(
                ctx.config.app.http_allow_private,
                &ctx.config.app.http_allowed_cidrs,
            );
            return spawn_run(&args, &policy, &ctx.root).await;
        }

        let (cmd_args, empty_msg) = build_command_args(&args)?;

        let has_extra_features = args.all_features || !args.features.trim().is_empty();
        let timeout_secs = match args.action {
            CargoAction::Test => CARGO_TEST_TIMEOUT_SECS,
            CargoAction::Build => CARGO_BUILD_TIMEOUT_SECS,
            CargoAction::Add | CargoAction::Update => CARGO_NETWORK_TIMEOUT_SECS,
            CargoAction::Check | CargoAction::Clippy | CargoAction::Doc if has_extra_features => {
                CARGO_BUILD_TIMEOUT_SECS
            }
            _ => CARGO_TIMEOUT_SECS,
        };

        if matches!(args.action, CargoAction::Test) && !args.raw {
            let mut cmd = tokio::process::Command::new("cargo");
            cmd.current_dir(&ctx.root).args(&cmd_args);
            let cap = (CARGO_TEST_RAW_CAPTURE_BYTES as u64).saturating_add(1);
            let (out_bytes, err_bytes, status) =
                super::run_captured_command(cmd, "cargo", cap, timeout_secs).await?;
            let stdout = String::from_utf8_lossy(&out_bytes);
            let stderr = String::from_utf8_lossy(&err_bytes);
            let filter = validate_test_filter(&args.filter)?;
            return Ok(format_test_output(
                &stdout,
                &stderr,
                status.success(),
                status.code(),
                filter,
            ));
        }

        ctx.run_command_with_timeout("cargo", &cmd_args, empty_msg, timeout_secs)
            .await
    }
}

struct ActionSpec {
    subcommand: &'static str,
    extra_base_flags: &'static [&'static str],
    default_all_targets: bool,
    allow_targets: bool,
    allow_bin: bool,
    allow_features: bool,
    allow_all_features: bool,
    empty_msg: &'static str,
}

/// Assemble the full `cargo` argv for a request, returning the arguments and the
/// message to report when the command produces no output.
fn build_command_args(args: &CargoArgs) -> Result<(Vec<String>, &'static str)> {
    let spec = match args.action {
        CargoAction::Check => ActionSpec {
            subcommand: "check",
            extra_base_flags: &["--color", "never"],
            default_all_targets: true,
            allow_targets: true,
            allow_bin: true,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "cargo check passed with no warnings or errors.",
        },
        CargoAction::Clippy => ActionSpec {
            subcommand: "clippy",
            extra_base_flags: &["--color", "never"],
            default_all_targets: true,
            allow_targets: true,
            allow_bin: true,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "cargo clippy passed with no warnings or errors.",
        },
        CargoAction::Test => ActionSpec {
            subcommand: "test",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: true,
            allow_bin: true,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "All cargo tests passed.",
        },
        CargoAction::FmtCheck => ActionSpec {
            subcommand: "fmt",
            extra_base_flags: &["--all", "--check"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: false,
            allow_all_features: false,
            empty_msg: "All files are properly formatted.",
        },
        CargoAction::Fmt => ActionSpec {
            subcommand: "fmt",
            extra_base_flags: &["--all"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: false,
            allow_all_features: false,
            empty_msg: "Formatted all workspace packages.",
        },
        CargoAction::Doc => ActionSpec {
            subcommand: "doc",
            extra_base_flags: &["--no-deps", "--color", "never"],
            default_all_targets: false,
            allow_targets: true,
            allow_bin: false,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "Documentation built successfully with no warnings or errors.",
        },
        CargoAction::Metadata => ActionSpec {
            subcommand: "metadata",
            extra_base_flags: &["--no-deps", "--format-version", "1"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: false,
            allow_all_features: false,
            empty_msg: "No metadata output.",
        },
        CargoAction::Info => ActionSpec {
            subcommand: "info",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: false,
            allow_all_features: false,
            empty_msg: "No package information output.",
        },
        CargoAction::Tree => ActionSpec {
            subcommand: "tree",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: true,
            allow_bin: false,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "No dependency tree output.",
        },
        CargoAction::Build => ActionSpec {
            subcommand: "build",
            extra_base_flags: &["--color", "never"],
            default_all_targets: true,
            allow_targets: true,
            allow_bin: true,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "cargo build completed successfully.",
        },
        CargoAction::Run => ActionSpec {
            subcommand: "run",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: true,
            allow_bin: true,
            allow_features: true,
            allow_all_features: true,
            empty_msg: "cargo run started.",
        },
        CargoAction::Add => ActionSpec {
            subcommand: "add",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: true,
            allow_all_features: false,
            empty_msg: "Dependency added.",
        },
        CargoAction::Update => ActionSpec {
            subcommand: "update",
            extra_base_flags: &["--color", "never"],
            default_all_targets: false,
            allow_targets: false,
            allow_bin: false,
            allow_features: false,
            allow_all_features: false,
            empty_msg: "Dependencies updated.",
        },
    };

    let features = validate_features(&args.features)?;
    if !spec.allow_features && (!features.is_empty() || args.no_default_features) {
        let extra = if matches!(args.action, CargoAction::Metadata) {
            " (cargo metadata runs with --no-deps)"
        } else {
            ""
        };
        bail!(
            "Feature flags (`features` / `no_default_features`) are not supported for cargo {}{extra}",
            args.action.as_str()
        );
    }
    if !spec.allow_all_features && args.all_features {
        let extra = if matches!(args.action, CargoAction::Metadata) {
            " (cargo metadata runs with --no-deps)"
        } else {
            ""
        };
        bail!(
            "'all_features' is not supported for cargo {}{extra}",
            args.action.as_str()
        );
    }

    let bin = if spec.allow_targets && spec.allow_bin {
        validate_identifier(&args.bin, "bin")?
    } else {
        None
    };

    let mut cmd_args: Vec<String> = vec![spec.subcommand.into()];
    // Omit `--all-targets` when a specific `--bin` target is requested: combining
    // both builds every target anyway and makes Cargo silently skip targets whose
    // `required-features` are unmet instead of reporting the error.
    if spec.default_all_targets && bin.is_none() {
        cmd_args.push("--all-targets".into());
    }
    cmd_args.extend(spec.extra_base_flags.iter().map(|&s| s.into()));

    if spec.allow_targets {
        if let Some(pkg) = validate_identifier(&args.package, "package")? {
            cmd_args.extend(["--package".into(), pkg.into()]);
        }
        if let Some(bin) = bin {
            cmd_args.extend(["--bin".into(), bin.into()]);
        }
    }

    if spec.allow_features && !matches!(args.action, CargoAction::Add) {
        if args.no_default_features {
            cmd_args.push("--no-default-features".into());
        }
        if args.all_features {
            cmd_args.push("--all-features".into());
        }
        if !features.is_empty() {
            cmd_args.extend(["--features".into(), features.join(",")]);
        }
    }

    match args.action {
        CargoAction::Test => {
            if let Some(filter) = validate_test_filter(&args.filter)? {
                cmd_args.push(filter.into());
            }
        }
        CargoAction::Info => {
            let Some(pkg) = validate_identifier(&args.package, "package")? else {
                bail!("'package' is required for cargo info");
            };
            cmd_args.push(pkg.into());
        }
        CargoAction::Add => {
            let Some(pkg) = validate_identifier(&args.package, "package")? else {
                bail!("'package' is required for cargo add");
            };
            let spec = if args.version.trim().is_empty() {
                pkg.to_string()
            } else {
                let Some(ver) = validate_identifier(&args.version, "version")? else {
                    bail!("'version' is empty");
                };
                format!("{pkg}@{ver}")
            };
            cmd_args.push(spec);
            if args.dev {
                cmd_args.push("--dev".into());
            }
            if args.build_dep {
                cmd_args.push("--build".into());
            }
            if args.no_default_features {
                cmd_args.push("--no-default-features".into());
            }
            for feat in features {
                cmd_args.extend(["--features".into(), feat]);
            }
        }
        CargoAction::Update => {
            if let Some(pkg) = validate_identifier(&args.package, "package")? {
                cmd_args.push(pkg.into());
            }
            if let Some(ver) = validate_identifier(&args.version, "version")? {
                cmd_args.extend(["--precise".into(), ver.into()]);
            }
        }
        CargoAction::Run => {
            let extra = validate_run_args(&args.args)?;
            if !extra.is_empty() {
                cmd_args.push("--".into());
                cmd_args.extend(extra);
            }
        }
        _ => {}
    }

    Ok((cmd_args, spec.empty_msg))
}

#[derive(Debug, Default)]
struct SuiteSummary {
    label: Option<String>,
    passed: usize,
    failed: usize,
    ignored: usize,
    measured: usize,
    filtered_out: usize,
    duration_secs: f64,
}

#[derive(Debug)]
struct FailureBlock {
    suite: Option<String>,
    name: String,
    lines: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TestParseSection {
    Tests,
    FailureOutputs,
    FailureList,
}

struct ParsedStderr {
    suite_labels: Vec<String>,
    warning_count: usize,
    compile_errors: Vec<String>,
}

fn parse_test_stderr(stderr: &str, succeeded: bool) -> ParsedStderr {
    let mut suite_labels = Vec::new();
    let mut warning_count = 0usize;
    let mut has_compile_error = false;
    let mut filtered_error_lines = Vec::new();

    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Running ") {
            let label = rest
                .rsplit_once(" (")
                .filter(|(_, suffix)| suffix.ends_with(')'))
                .map_or(rest, |(left, _)| left);
            suite_labels.push(label.to_string());
            continue;
        }
        if trimmed.starts_with("Doc-tests ") {
            suite_labels.push(trimmed.to_string());
            continue;
        }
        if is_cargo_progress_line(trimmed) {
            continue;
        }
        if trimmed.starts_with("warning: ") && !is_warning_summary_line(trimmed) {
            warning_count += 1;
        }
        if trimmed.starts_with("error[")
            || trimmed.starts_with("error: could not compile ")
            || trimmed.starts_with("error: aborting due to ")
        {
            has_compile_error = true;
        }
        filtered_error_lines.push(line.to_string());
    }

    // Also catch top-level `error:` lines (e.g. manifest/feature/resolution errors)
    // when the command failed without reaching test execution.
    if !succeeded
        && !has_compile_error
        && suite_labels.is_empty()
        && filtered_error_lines
            .iter()
            .any(|l| l.trim_start().starts_with("error:"))
    {
        has_compile_error = true;
    }

    let compile_errors = if !succeeded && has_compile_error {
        trim_blank_edges(filtered_error_lines)
    } else {
        Vec::new()
    };

    ParsedStderr {
        suite_labels,
        warning_count,
        compile_errors,
    }
}

fn is_cargo_progress_line(trimmed: &str) -> bool {
    [
        "Compiling ",
        "Checking ",
        "Fresh ",
        "Finished ",
        "Locking ",
        "Updating ",
        "Downloading ",
        "Downloaded ",
        "Blocking waiting for file lock ",
    ]
    .iter()
    .any(|prefix| trimmed.starts_with(prefix))
}

fn is_warning_summary_line(trimmed: &str) -> bool {
    trimmed.starts_with("warning: ")
        && trimmed.contains(" generated ")
        && (trimmed.ends_with(" warning") || trimmed.ends_with(" warnings"))
}

fn parse_running_count(trimmed: &str) -> Option<usize> {
    let rest = trimmed.strip_prefix("running ")?;
    let num = rest
        .strip_suffix(" tests")
        .or_else(|| rest.strip_suffix(" test"))?;
    num.trim().parse().ok()
}

fn parse_test_result_line(trimmed: &str) -> Option<SuiteSummary> {
    let rest = trimmed.strip_prefix("test result: ")?;
    let (_, stats) = rest.split_once(". ")?;

    let mut summary = SuiteSummary::default();
    for part in stats.split(';') {
        let p = part.trim();
        if let Some(n) = p.strip_suffix(" passed") {
            summary.passed = n.trim().parse().unwrap_or(0);
        } else if let Some(n) = p.strip_suffix(" failed") {
            summary.failed = n.trim().parse().unwrap_or(0);
        } else if let Some(n) = p.strip_suffix(" ignored") {
            summary.ignored = n.trim().parse().unwrap_or(0);
        } else if let Some(n) = p.strip_suffix(" measured") {
            summary.measured = n.trim().parse().unwrap_or(0);
        } else if let Some(n) = p.strip_suffix(" filtered out") {
            summary.filtered_out = n.trim().parse().unwrap_or(0);
        } else if let Some(s) = p
            .strip_prefix("finished in ")
            .and_then(|s| s.strip_suffix('s'))
        {
            summary.duration_secs = s.trim().parse().unwrap_or(0.0);
        }
    }
    Some(summary)
}

fn parse_failure_stdout_header(trimmed: &str) -> Option<&str> {
    trimmed
        .strip_prefix("---- ")
        .and_then(|s| s.strip_suffix(" stdout ----"))
}

fn trim_blank_edges(mut lines: Vec<String>) -> Vec<String> {
    while lines.first().is_some_and(|l| l.trim().is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }
    lines
}

fn cap_block_lines(lines: Vec<String>, max_lines: usize, hint: &str) -> Vec<String> {
    let trimmed = trim_blank_edges(lines);
    if trimmed.len() <= max_lines {
        return trimmed;
    }
    let head_len = (max_lines * 2) / 3;
    let tail_len = max_lines.saturating_sub(head_len + 1).max(1);
    let omitted = trimmed.len().saturating_sub(head_len + tail_len);
    let mut out = Vec::with_capacity(max_lines);
    out.extend(trimmed[..head_len].iter().cloned());
    out.push(format!("... ({omitted} lines omitted{hint}) ..."));
    out.extend(trimmed[trimmed.len() - tail_len..].iter().cloned());
    out
}

fn tail_lines(text: &str, max_lines: usize) -> Vec<String> {
    let all: Vec<String> = text.lines().map(ToString::to_string).collect();
    let trimmed = trim_blank_edges(all);
    if trimmed.len() <= max_lines {
        trimmed
    } else {
        let start = trimmed.len() - max_lines;
        let mut out = vec![format!("... ({start} earlier lines omitted) ...")];
        out.extend(trimmed[start..].iter().cloned());
        out
    }
}

fn format_test_output(
    stdout: &str,
    stderr: &str,
    succeeded: bool,
    exit_code: Option<i32>,
    filter: Option<&str>,
) -> String {
    let stderr_info = parse_test_stderr(stderr, succeeded);

    let mut suites: Vec<SuiteSummary> = Vec::new();
    let mut failure_blocks: Vec<FailureBlock> = Vec::new();
    let mut all_failed_names: Vec<(Option<String>, String)> = Vec::new();

    let mut section = TestParseSection::Tests;
    let mut suite_idx = 0usize;
    let mut current_label: Option<String> = stderr_info.suite_labels.first().cloned();
    let mut current_failed_names: Vec<String> = Vec::new();
    let mut current_failure: Option<(String, Vec<String>)> = None;
    let mut saw_suite_start = false;

    for line in stdout.lines() {
        let trimmed = line.trim();

        if section != TestParseSection::FailureOutputs && parse_running_count(trimmed).is_some() {
            current_label = stderr_info.suite_labels.get(suite_idx).cloned();
            current_failed_names.clear();
            section = TestParseSection::Tests;
            saw_suite_start = true;
            continue;
        }

        match section {
            TestParseSection::Tests => {
                if let Some(rest) = trimmed.strip_prefix("test ")
                    && let Some((name, outcome)) = rest.rsplit_once(" ... ")
                {
                    if outcome == "FAILED" {
                        let name_str = name.to_string();
                        current_failed_names.push(name_str.clone());
                        all_failed_names.push((current_label.clone(), name_str));
                    }
                    continue;
                }
                if trimmed == "failures:" {
                    section = TestParseSection::FailureOutputs;
                    continue;
                }
                if let Some(mut summary) = parse_test_result_line(trimmed) {
                    summary.label = current_label.take();
                    suites.push(summary);
                    suite_idx += 1;
                    saw_suite_start = false;
                    current_failed_names.clear();
                    section = TestParseSection::Tests;
                }
            }
            TestParseSection::FailureOutputs => {
                if let Some(name) = parse_failure_stdout_header(trimmed)
                    && (current_failure.is_none() || current_failed_names.iter().any(|f| f == name))
                {
                    if let Some((prev_name, prev_lines)) = current_failure.take() {
                        failure_blocks.push(FailureBlock {
                            suite: current_label.clone(),
                            name: prev_name,
                            lines: prev_lines,
                        });
                    }
                    current_failure = Some((name.to_string(), Vec::new()));
                    continue;
                }
                if trimmed == "failures:" {
                    if let Some((prev_name, prev_lines)) = current_failure.take() {
                        failure_blocks.push(FailureBlock {
                            suite: current_label.clone(),
                            name: prev_name,
                            lines: prev_lines,
                        });
                    }
                    section = TestParseSection::FailureList;
                    continue;
                }
                if let Some(mut summary) = parse_test_result_line(trimmed) {
                    if let Some((prev_name, prev_lines)) = current_failure.take() {
                        failure_blocks.push(FailureBlock {
                            suite: current_label.clone(),
                            name: prev_name,
                            lines: prev_lines,
                        });
                    }
                    summary.label = current_label.take();
                    suites.push(summary);
                    suite_idx += 1;
                    saw_suite_start = false;
                    current_failed_names.clear();
                    section = TestParseSection::Tests;
                    continue;
                }
                if let Some((_, ref mut lines)) = current_failure {
                    lines.push(line.to_string());
                }
            }
            TestParseSection::FailureList => {
                if let Some(mut summary) = parse_test_result_line(trimmed) {
                    summary.label = current_label.take();
                    suites.push(summary);
                    suite_idx += 1;
                    saw_suite_start = false;
                    current_failed_names.clear();
                    section = TestParseSection::Tests;
                }
            }
        }
    }

    if let Some((prev_name, prev_lines)) = current_failure.take() {
        failure_blocks.push(FailureBlock {
            suite: current_label.clone(),
            name: prev_name,
            lines: prev_lines,
        });
    }

    let total_passed: usize = suites.iter().map(|s| s.passed).sum();
    let total_failed: usize = suites
        .iter()
        .map(|s| s.failed)
        .sum::<usize>()
        .max(all_failed_names.len());
    let total_ignored: usize = suites.iter().map(|s| s.ignored).sum();
    let total_filtered: usize = suites.iter().map(|s| s.filtered_out).sum();
    let total_secs: f64 = suites.iter().map(|s| s.duration_secs).sum();

    let mut out = String::new();
    let status_word = if succeeded { "PASSED" } else { "FAILED" };

    if suites.is_empty() && !succeeded && !stderr_info.compile_errors.is_empty() {
        out.push_str("cargo test: FAILED (compilation error)");
    } else if suites.is_empty() && !succeeded {
        out.push_str("cargo test: FAILED");
        if saw_suite_start && let Some(ref lbl) = current_label {
            out.push_str(&format!(" (aborted in {lbl})"));
        }
    } else {
        let _ = write!(
            out,
            "cargo test: {status_word} — {total_passed} passed, {total_failed} failed, {total_ignored} ignored"
        );
        if total_filtered > 0 {
            let _ = write!(out, ", {total_filtered} filtered out");
        }
        let suite_word = if suites.len() == 1 { "suite" } else { "suites" };
        let _ = write!(out, " ({} {suite_word}, {total_secs:.2}s)", suites.len());
    }

    if let Some(f) = filter {
        let _ = write!(out, " [filter: {f}]");
    }
    if stderr_info.warning_count > 0 {
        let w_word = if stderr_info.warning_count == 1 {
            "warning"
        } else {
            "warnings"
        };
        let _ = write!(out, " | {} compiler {w_word}", stderr_info.warning_count);
    }

    if suites.len() > 1 {
        let non_empty: Vec<&SuiteSummary> = suites
            .iter()
            .filter(|s| s.passed > 0 || s.failed > 0 || s.ignored > 0)
            .collect();
        if !non_empty.is_empty() {
            out.push_str("\n\nSuites:");
            for s in non_empty {
                let label = s.label.as_deref().unwrap_or("suite");
                let _ = write!(
                    out,
                    "\n  {label}: {} passed, {} failed, {} ignored ({:.2}s)",
                    s.passed, s.failed, s.ignored, s.duration_secs
                );
            }
        }
    }

    if succeeded
        && total_passed == 0
        && total_failed == 0
        && total_ignored == 0
        && total_filtered > 0
    {
        out.push_str("\nNo tests matched the filter.");
    }

    // Append detailed failure blocks (up to MAX_FAILURE_BLOCKS), plus any failed
    // test names that lacked a `---- ... stdout ----` block.
    let mut rendered_names: Vec<String> = Vec::new();
    let total_failures = failure_blocks.len().max(all_failed_names.len());
    if total_failures > 0 {
        let _ = write!(out, "\n\nFailures ({total_failures}):");
        for (idx, block) in failure_blocks.iter().take(MAX_FAILURE_BLOCKS).enumerate() {
            rendered_names.push(block.name.clone());
            let prefix = block
                .suite
                .as_deref()
                .map_or_else(String::new, |s| format!("[{s}] "));
            let _ = write!(out, "\n\n{}. {prefix}{}", idx + 1, block.name);
            let hint = format!("; re-run with filter=\"{}\" raw=true", block.name);
            let capped = cap_block_lines(block.lines.clone(), MAX_FAILURE_LINES, &hint);
            for line in capped {
                out.push_str("\n   ");
                out.push_str(&line);
            }
        }

        let mut next_idx = failure_blocks.len().min(MAX_FAILURE_BLOCKS);
        for (suite, name) in &all_failed_names {
            if rendered_names.iter().any(|r| r == name) {
                continue;
            }
            next_idx += 1;
            let prefix = suite
                .as_deref()
                .map_or_else(String::new, |s| format!("[{s}] "));
            let _ = write!(out, "\n{next_idx}. {prefix}{name}");
        }
    }

    let has_compile_errors = !stderr_info.compile_errors.is_empty();
    if has_compile_errors {
        out.push_str("\n\nBuild errors:\n");
        let capped = cap_block_lines(
            stderr_info.compile_errors,
            MAX_BUILD_ERROR_LINES,
            "; re-run with raw=true for full stderr",
        );
        out.push_str(&capped.join("\n"));
    }

    // Fallback: non-zero exit with no parsed test failures and no compile errors
    // (e.g. a test aborted/segfaulted or called `process::exit`).
    if !succeeded && failure_blocks.is_empty() && all_failed_names.is_empty() && !has_compile_errors
    {
        if !stderr.trim().is_empty() {
            out.push_str("\n\n[STDERR tail]\n");
            out.push_str(&tail_lines(stderr, 40).join("\n"));
        }
        if !stdout.trim().is_empty() {
            out.push_str("\n\n[STDOUT tail]\n");
            out.push_str(&tail_lines(stdout, 40).join("\n"));
        }
        match exit_code {
            Some(code) => out.push_str(&format!("\n[Exit code: {code}]")),
            None => out.push_str("\n[Process terminated by signal]"),
        }
    }

    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{
        CargoArgs, KillOnDrop, build_command_args, format_test_output, spawn_run, validate_port,
        wait_for_port_with_timeout,
    };
    use crate::{
        processes::{ProcessRegistry, SpawnOptions},
        tools::executor::utils::http::SsrfPolicy,
    };
    use std::{
        net::{IpAddr, Ipv4Addr, Ipv6Addr},
        time::Duration,
    };
    use tokio::net::TcpListener;

    fn cargo_args(
        action: &str,
        package: &str,
        version: &str,
        dev: bool,
        build_dep: bool,
        features: &str,
    ) -> CargoArgs {
        CargoArgs {
            action: serde_json::from_value(serde_json::json!(action)).unwrap(),
            package: package.into(),
            bin: String::new(),
            filter: String::new(),
            args: String::new(),
            port: None,
            raw: false,
            version: version.into(),
            dev,
            build_dep,
            features: features.into(),
            all_features: false,
            no_default_features: false,
        }
    }

    #[test]
    fn cargo_args_rejects_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "cargo",
            &serde_json::json!({
                "action": "info",
                "crate_name": "eframe"
            }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Invalid arguments provided to cargo"),
            "unexpected error: {msg}"
        );
        assert!(
            msg.contains(
                "unknown field `crate_name`, expected one of `action`, `package`, `bin`, `filter`, `args`, `port`, `raw`, `version`, `dev`, `build_dep`, `features`, `all_features`, `no_default_features`"
            ),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn add_builds_expected_argv() {
        let args = cargo_args("add", "serde", "1.0", true, false, "derive, alloc");
        let (argv, empty_msg) = build_command_args(&args).unwrap();
        assert_eq!(
            argv,
            vec![
                "add",
                "--color",
                "never",
                "serde@1.0",
                "--dev",
                "--features",
                "derive",
                "--features",
                "alloc",
            ]
        );
        assert_eq!(empty_msg, "Dependency added.");
    }

    #[test]
    fn add_without_version_or_flags() {
        let args = cargo_args("add", "serde", "", false, false, "");
        let (argv, _) = build_command_args(&args).unwrap();
        assert_eq!(argv, vec!["add", "--color", "never", "serde"]);
    }

    #[test]
    fn update_all_and_precise() {
        let all = cargo_args("update", "", "", false, false, "");
        assert_eq!(
            build_command_args(&all).unwrap().0,
            vec!["update", "--color", "never"]
        );

        let precise = cargo_args("update", "serde", "1.0.200", false, false, "");
        assert_eq!(
            build_command_args(&precise).unwrap().0,
            vec![
                "update",
                "--color",
                "never",
                "serde",
                "--precise",
                "1.0.200"
            ]
        );
    }

    #[test]
    fn add_rejects_flag_injection() {
        // A package name that would inject a flag.
        let evil_pkg = cargo_args("add", "--config=evil", "", false, false, "");
        assert!(build_command_args(&evil_pkg).is_err());

        // A feature entry that would inject a flag.
        let evil_feat = cargo_args("add", "serde", "", false, false, "derive,--features=x");
        assert!(build_command_args(&evil_feat).is_err());
    }

    #[test]
    fn add_requires_package() {
        let no_pkg = cargo_args("add", "", "", false, false, "");
        assert!(build_command_args(&no_pkg).is_err());
    }

    #[test]
    fn run_builds_expected_argv() {
        let mut args = cargo_args("run", "archon", "", false, false, "");
        args.bin = "cli".into();
        args.args = "--port 8080 --verbose".into();
        let (argv, _) = build_command_args(&args).unwrap();
        assert_eq!(
            argv,
            vec![
                "run",
                "--color",
                "never",
                "--package",
                "archon",
                "--bin",
                "cli",
                "--",
                "--port",
                "8080",
                "--verbose",
            ]
        );

        // No package/bin/args → bare `cargo run`.
        let plain = cargo_args("run", "", "", false, false, "");
        assert_eq!(
            build_command_args(&plain).unwrap().0,
            vec!["run", "--color", "never"]
        );

        // Quoted args preserve spaces via shlex splitting; unmatched quotes error.
        let mut quoted = cargo_args("run", "", "", false, false, "");
        quoted.args = r#"--msg "hello world" --flag='a b'"#.into();
        assert_eq!(
            build_command_args(&quoted).unwrap().0,
            vec![
                "run",
                "--color",
                "never",
                "--",
                "--msg",
                "hello world",
                "--flag=a b"
            ]
        );

        let mut unclosed = cargo_args("run", "", "", false, false, "");
        unclosed.args = r#"--msg "unterminated"#.into();
        assert!(build_command_args(&unclosed).is_err());

        let mut trailing_escape = cargo_args("run", "", "", false, false, "");
        trailing_escape.args = r"foo\".into();
        assert!(build_command_args(&trailing_escape).is_err());

        // Control characters in args are rejected.
        for bad in ["a\nb", "a\x1bb", "a\0b"] {
            let mut evil = cargo_args("run", "", "", false, false, "");
            evil.args = bad.into();
            assert!(
                build_command_args(&evil).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn port_deserialization_and_validation() {
        assert!(validate_port(Some(0)).is_err());
        assert_eq!(validate_port(Some(8080)).unwrap(), Some(8080));

        // JSON accepts integer or numeric string.
        for (raw, expected) in [
            (
                serde_json::json!({"action": "run", "port": 8080}),
                Some(8080),
            ),
            (
                serde_json::json!({"action": "run", "port": "8080"}),
                Some(8080),
            ),
            (serde_json::json!({"action": "run", "port": null}), None),
            (serde_json::json!({"action": "run"}), None),
        ] {
            let parsed: CargoArgs = serde_json::from_value(raw.clone()).unwrap();
            assert_eq!(parsed.port, expected, "unexpected port for {raw}");
        }

        // Invalid numeric/string ports fail deserialization.
        for bad in [
            serde_json::json!({"action": "run", "port": -1}),
            serde_json::json!({"action": "run", "port": 70000}),
            serde_json::json!({"action": "run", "port": "not-a-port"}),
        ] {
            assert!(
                serde_json::from_value::<CargoArgs>(bad.clone()).is_err(),
                "expected error for {bad}"
            );
        }

        // Manual `#cargo run port=8080` parses numeric port into JSON number and deserializes cleanly.
        let (call, _) = crate::tools::manual::parse_manual_tool_call("cargo run port=8080")
            .expect("manual call should parse");
        crate::tools::deserialize_tool_args(&call.function.name, &call.function.arguments)
            .expect("manual `#cargo run port=8080` should deserialize");
    }

    #[tokio::test]
    async fn spawn_run_rejects_invalid_and_occupied_ports_without_spawning() {
        let reg = ProcessRegistry::global();
        let cargo_job_ids = || async {
            reg.list()
                .await
                .into_iter()
                .filter(|j| j.source == "cargo")
                .map(|j| j.id)
                .collect::<std::collections::HashSet<String>>()
        };
        let before_ids = cargo_job_ids().await;
        let policy = SsrfPolicy::default();

        let root = std::env::current_dir().unwrap();
        let mut invalid = cargo_args("run", "", "", false, false, "");
        invalid.port = Some(0);
        assert!(spawn_run(&invalid, &policy, &root).await.is_err());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let occupied_port = listener.local_addr().unwrap().port();
        let mut occupied = cargo_args("run", "", "", false, false, "");
        occupied.port = Some(occupied_port);
        let err = spawn_run(&occupied, &policy, &root)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("already in use"), "unexpected error: {err}");
        drop(listener);

        let after_ids = cargo_job_ids().await;
        assert_eq!(before_ids, after_ids);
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
                source: "cargo-test".into(),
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
                source: "cargo-test".into(),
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

        // Wait briefly for the spawned kill task and drain_task to mark the job finished.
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
    fn test_filter_builds_argv_and_rejects_flag_injection() {
        let mut args = cargo_args("test", "archon", "", false, false, "");
        args.filter = "engine::runner::tests::handles_abort".into();
        let (argv, _) = build_command_args(&args).unwrap();
        assert_eq!(
            argv,
            vec![
                "test",
                "--color",
                "never",
                "--package",
                "archon",
                "engine::runner::tests::handles_abort",
            ]
        );

        let mut evil = cargo_args("test", "", "", false, false, "");
        evil.filter = "--nocapture".into();
        assert!(build_command_args(&evil).is_err());
    }

    #[test]
    fn features_passed_to_supported_actions() {
        // check/clippy/build without `bin` keep `--all-targets` and emit comma-joined `--features`.
        for action in ["check", "clippy", "build"] {
            let mut args = cargo_args(action, "", "", false, false, "voice, transcribe-rs/cuda");
            args.no_default_features = true;
            let (argv, _) = build_command_args(&args).unwrap();
            assert_eq!(
                argv,
                vec![
                    action,
                    "--all-targets",
                    "--color",
                    "never",
                    "--no-default-features",
                    "--features",
                    "voice,transcribe-rs/cuda",
                ]
            );
        }

        // `test` places feature flags before the positional test filter.
        let mut test_args = cargo_args("test", "archon", "", false, false, "voice");
        test_args.bin = "archon-voice".into();
        test_args.filter = "vad_segmenter".into();
        assert_eq!(
            build_command_args(&test_args).unwrap().0,
            vec![
                "test",
                "--color",
                "never",
                "--package",
                "archon",
                "--bin",
                "archon-voice",
                "--features",
                "voice",
                "vad_segmenter",
            ]
        );

        // `run` places feature flags before `--` binary args.
        let mut run_args = cargo_args("run", "", "", false, false, "voice");
        run_args.bin = "archon-voice".into();
        run_args.args = "--json".into();
        assert_eq!(
            build_command_args(&run_args).unwrap().0,
            vec![
                "run",
                "--color",
                "never",
                "--bin",
                "archon-voice",
                "--features",
                "voice",
                "--",
                "--json",
            ]
        );

        // `doc` and `tree` accept feature flags and `--all-features`.
        let mut doc_args = cargo_args("doc", "", "", false, false, "voice");
        doc_args.all_features = true;
        assert_eq!(
            build_command_args(&doc_args).unwrap().0,
            vec![
                "doc",
                "--no-deps",
                "--color",
                "never",
                "--all-features",
                "--features",
                "voice",
            ]
        );

        let tree_args = cargo_args("tree", "archon", "", false, false, "voice");
        assert_eq!(
            build_command_args(&tree_args).unwrap().0,
            vec![
                "tree",
                "--color",
                "never",
                "--package",
                "archon",
                "--features",
                "voice",
            ]
        );

        // `add` supports `--no-default-features` alongside repeated `--features`.
        let mut add_args = cargo_args("add", "serde", "", false, false, "derive");
        add_args.no_default_features = true;
        assert_eq!(
            build_command_args(&add_args).unwrap().0,
            vec![
                "add",
                "--color",
                "never",
                "serde",
                "--no-default-features",
                "--features",
                "derive",
            ]
        );
    }

    #[test]
    fn bin_omits_all_targets_on_check_clippy_and_build() {
        for action in ["check", "clippy", "build"] {
            let mut with_bin = cargo_args(action, "", "", false, false, "voice");
            with_bin.bin = "archon-voice".into();
            let argv = build_command_args(&with_bin).unwrap().0;
            assert_eq!(
                argv,
                vec![
                    action,
                    "--color",
                    "never",
                    "--bin",
                    "archon-voice",
                    "--features",
                    "voice",
                ]
            );
            assert!(!argv.iter().any(|a| a == "--all-targets"));

            let without_bin = cargo_args(action, "", "", false, false, "");
            let argv_all = build_command_args(&without_bin).unwrap().0;
            assert_eq!(argv_all, vec![action, "--all-targets", "--color", "never"]);
        }
    }

    #[test]
    fn features_validation_allows_pkg_slash_feat_and_rejects_invalid() {
        let ok = cargo_args(
            "check",
            "",
            "",
            false,
            false,
            "voice, transcribe-rs/whisper-cuda, ",
        );
        assert_eq!(
            build_command_args(&ok).unwrap().0,
            vec![
                "check",
                "--all-targets",
                "--color",
                "never",
                "--features",
                "voice,transcribe-rs/whisper-cuda",
            ]
        );

        for bad in [
            "-flag",
            "--features=x",
            "pkg/-flag",
            "-pkg/feat",
            "a/b/c",
            "/feat",
            "pkg/",
            ".",
            "..",
            "../feat",
            "pkg/..",
            "serde / derive",
            "foo bar",
            "a\\b",
            "a\nb",
        ] {
            let args = cargo_args("check", "", "", false, false, bad);
            assert!(
                build_command_args(&args).is_err(),
                "expected invalid feature {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn features_rejected_on_unsupported_actions() {
        for action in ["fmt", "fmt_check", "metadata", "info", "update"] {
            let with_feat = cargo_args(action, "serde", "", false, false, "voice");
            let err = build_command_args(&with_feat).unwrap_err().to_string();
            assert!(
                err.contains("not supported"),
                "unexpected error for {action} with features: {err}"
            );
            if action == "metadata" {
                assert!(
                    err.contains("--no-deps"),
                    "expected --no-deps hint for metadata: {err}"
                );
            }

            let mut with_no_default = cargo_args(action, "serde", "", false, false, "");
            with_no_default.no_default_features = true;
            assert!(
                build_command_args(&with_no_default).is_err(),
                "expected no_default_features to fail for {action}"
            );

            let mut with_all = cargo_args(action, "serde", "", false, false, "");
            with_all.all_features = true;
            assert!(
                build_command_args(&with_all).is_err(),
                "expected all_features to fail for {action}"
            );
        }

        // `cargo add` does not support `--all-features`.
        let mut add_all = cargo_args("add", "serde", "", false, false, "");
        add_all.all_features = true;
        let err = build_command_args(&add_all).unwrap_err().to_string();
        assert!(
            err.contains("all_features") && err.contains("add"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn format_test_output_summarizes_multi_suite_passes_and_warnings() {
        let stderr = "\
   Compiling archon v0.3.0 (/repo)
warning: unused variable: `x`
  --> src/lib.rs:10:9
warning: `archon` (lib test) generated 1 warning
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.23s
     Running unittests src/lib.rs (target/debug/deps/archon-1234)
     Running tests/cli.rs (target/debug/deps/cli-5678)
   Doc-tests archon
";
        let stdout = "\
running 3 tests
test alpha::one ... ok
test alpha::two ... ok
test alpha::three ... ignored, slow

test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.12s

running 2 tests
test cli_help ... ok
test cli_version ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
";
        let formatted = format_test_output(stdout, stderr, true, Some(0), None);
        assert!(formatted.contains(
            "cargo test: PASSED — 4 passed, 0 failed, 1 ignored (3 suites, 0.20s) | 1 compiler warning"
        ));
        assert!(formatted.contains("unittests src/lib.rs: 2 passed, 0 failed, 1 ignored (0.12s)"));
        assert!(formatted.contains("tests/cli.rs: 2 passed, 0 failed, 0 ignored (0.08s)"));
        assert!(!formatted.contains("alpha::one"));
        assert!(!formatted.contains("Compiling archon"));
    }

    #[test]
    fn format_test_output_includes_failure_blocks_and_ignores_fake_headers() {
        let stderr = "\
     Running unittests src/lib.rs (target/debug/deps/archon-1234)
     Running tests/cli.rs (target/debug/deps/cli-5678)
";
        let stdout = "\
running 2 tests
test alpha::passes ... ok
test alpha::breaks ... FAILED

failures:

---- alpha::breaks stdout ----
---- fake_nested_header stdout ----
thread 'alpha::breaks' panicked at src/lib.rs:42:5:
assertion `left == right` failed
  left: 1
 right: 2

failures:
    alpha::breaks

test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s

running 1 test
test cli_ok ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
";
        let formatted = format_test_output(stdout, stderr, false, Some(101), None);
        assert!(
            formatted
                .contains("cargo test: FAILED — 2 passed, 1 failed, 0 ignored (2 suites, 0.06s)")
        );
        assert!(formatted.contains("Failures (1):"));
        assert!(formatted.contains("1. [unittests src/lib.rs] alpha::breaks"));
        assert!(formatted.contains("---- fake_nested_header stdout ----"));
        assert!(formatted.contains("left: 1"));
        assert!(!formatted.contains("alpha::passes"));
        assert!(!formatted.contains("cli_ok"));
    }

    #[test]
    fn format_test_output_surfaces_compile_errors() {
        let stderr = "\
   Compiling archon v0.3.0 (/repo)
error[E0308]: mismatched types
  --> src/lib.rs:5:12
   |
 5 |     return 42;
   |            ^^ expected `()`, found integer

error: could not compile `archon` (lib test) due to 1 previous error
";
        let formatted = format_test_output("", stderr, false, Some(101), None);
        assert!(formatted.starts_with("cargo test: FAILED (compilation error)"));
        assert!(formatted.contains("Build errors:"));
        assert!(formatted.contains("error[E0308]: mismatched types"));
        assert!(!formatted.contains("Compiling archon"));
    }

    #[test]
    fn format_test_output_handles_unparsed_abort_and_zero_filter_matches() {
        let aborted = format_test_output(
            "running 1 test\n",
            "Running unittests src/lib.rs (target/debug/deps/archon-1)\nfatal runtime error: abort\n",
            false,
            None,
            Some("abort_test"),
        );
        assert!(
            aborted.contains(
                "cargo test: FAILED (aborted in unittests src/lib.rs) [filter: abort_test]"
            )
        );
        assert!(aborted.contains("fatal runtime error: abort"));
        assert!(aborted.contains("[Process terminated by signal]"));

        let no_matches = format_test_output(
            "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.00s\n",
            "Running unittests src/lib.rs (target/debug/deps/archon-1)\n",
            true,
            Some(0),
            Some("nonexistent"),
        );
        assert!(no_matches.contains("0 passed, 0 failed, 0 ignored, 1 filtered out"));
        assert!(no_matches.contains("No tests matched the filter."));
    }
}
