use super::{
    BlockingTool, ToolContext, ToolMeta, display, executor::utils::fs::read_file_contents,
};
use anyhow::Result;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct ReadFileArgs {
    /// Path to the file in the workspace (or inside a skill directory). Also
    /// accepts an absolute path into a directory configured via
    /// `app.read_roots` (e.g. `~/.cargo/registry/src`).
    file_path: String,
    /// Optional 1-based starting line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    start_line: Option<usize>,
    /// Optional 1-based ending line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    end_line: Option<usize>,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "read_file";
    const DESCRIPTION: &'static str = "Read the contents of a file in the workspace or inside a skill directory (e.g. SKILL.md), optionally restricted to a 1-based line range [start_line, end_line].";
    const PARAM_HINT: &'static str = "<file_path> [start_line] [end_line]";
    const SHORT_SUMMARY: &'static str =
        "Read a workspace, active-skill, or read_roots file with optional 1-based line range.";
    type Args = ReadFileArgs;

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        if map.contains_key("file_path") {
            if let Ok(n) = token.parse::<usize>()
                && let Some(&k) = ["start_line", "end_line"]
                    .iter()
                    .find(|&&k| !map.contains_key(k))
            {
                map.insert(k.into(), serde_json::Value::Number(n.into()));
            }
        } else {
            map.insert(
                "file_path".into(),
                serde_json::Value::String(token.to_string()),
            );
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("file_path")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
    }

    fn format_result(args: &Value, result: &str, is_error: bool) -> String {
        if is_error || result.trim().is_empty() {
            return result.to_string();
        }
        let path = args.get("file_path").and_then(Value::as_str).unwrap_or("");
        let lang = display::lang_for_path(path);
        let fence = display::fence_for_content(result);
        format!("{fence}{lang}\n{result}\n{fence}")
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let target_path = ctx.resolve_readable_path(&args.file_path)?;
        // Tag lines with `LINE#HASH:` anchors only when `edit_file` is usable this
        // turn; otherwise keep the plain (unhashed) output for read-only contexts.
        let hash_mode = super::is_tool_enabled_for_turn(
            "edit_file",
            &ctx.config,
            &ctx.session_tools,
            ctx.active_skill.as_deref(),
        );
        read_file_contents(
            &target_path,
            args.file_path.trim(),
            args.start_line,
            args.end_line,
            ctx.max_output_size,
            hash_mode,
        )
    }
}
