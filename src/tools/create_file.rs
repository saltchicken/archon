use super::{
    BlockingTool, ToolContext, ToolMeta,
    executor::utils::{
        fs::atomic_write_file,
        hashline,
        path::ensure_parent_dir,
    },
};
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::fs;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct CreateFileArgs {
    /// Relative path for the file in the workspace. Must not already exist unless you pass a matching `expected_hash` to overwrite it.
    file_path: String,
    /// Complete contents of the file (full-file write).
    content: String,
    /// Optional staleness guard for overwriting an existing file: the `[file_hash:]` value shown by `read_file`. When the target already exists, this must match its current hash or the write is rejected. Omit to create a brand-new file only.
    #[serde(default)]
    expected_hash: Option<String>,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "create_file";
    const DESCRIPTION: &'static str = "Create a file in the workspace with the given full contents. By default this fails if the file already exists — use `edit_file` for targeted changes. To do a guarded whole-file rewrite of an existing file, pass `expected_hash` (the `[file_hash:]` value from `read_file`); the write is rejected if the file changed since you read it.";
    const PARAM_HINT: &'static str = "<file_path> <content> [expected_hash=...]";
    const SHORT_SUMMARY: &'static str =
        "Create a new workspace file, or overwrite one guarded by expected_hash.";
    type Args = CreateFileArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["file_path", "content"]
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("file_path")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let target_path = ctx.resolve_writable_path(&args.file_path)?;
        let path = args.file_path.trim();

        if target_path.exists() || target_path.symlink_metadata().is_ok() {
            // Overwrite mode: requires a matching `expected_hash` (from read_file's
            // `[file_hash:]`) so we never clobber a file that changed since it was read.
            let expected = args
                .expected_hash
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "File already exists: {path}. Use edit_file to modify it, or pass `expected_hash` (the `[file_hash:]` from read_file) to overwrite the whole file."
                    )
                })?;

            let current = fs::read_to_string(&target_path).context("Error reading existing file")?;
            let actual = hashline::file_hash(&current);
            if !hashline::file_hash_matches(expected, &actual) {
                bail!(
                    "Stale overwrite rejected: {path} changed since it was read (expected hash {expected}, current {actual}). Re-read the file and retry."
                );
            }

            ensure_parent_dir(&target_path, &ctx.root, "created path")?;
            atomic_write_file(&target_path, &args.content).context("Error overwriting file")?;
            Ok(format!("Overwrote {path} (full-file rewrite)"))
        } else {
            ensure_parent_dir(&target_path, &ctx.root, "created path")?;
            atomic_write_file(&target_path, &args.content).context("Error writing new file")?;
            Ok(format!("Successfully created {path}"))
        }
    }
}
