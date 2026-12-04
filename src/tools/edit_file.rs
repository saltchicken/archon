use super::{
    BlockingTool, SessionToolState, ToolContext, ToolMeta, display,
    executor::approval,
    executor::utils::{
        edit::{HashEdit, apply_hash_edits},
        fs::atomic_write_file,
    },
    parse_args,
};
use crate::config::Config;
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write as _, fs, path::PathBuf};

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct EditFileArgs {
    /// Relative path to the file in the workspace.
    file_path: String,
    /// Disjoint hash-anchored edits (see `HashEdit`) to apply atomically in a single pass.
    #[serde(deserialize_with = "super::executor::utils::serde_helpers::deserialize_json_object_list")]
    edits: Vec<HashEdit>,
}

fn preview_edits(args: &EditFileArgs, ctx: &ToolContext) -> Result<(PathBuf, String, String)> {
    if args.edits.is_empty() {
        bail!("'edits' array cannot be empty");
    }

    let target_path = ctx.resolve_existing_path(&args.file_path)?;
    let original = fs::read_to_string(&target_path).context("Error reading file")?;
    let updated = apply_hash_edits(&original, args.file_path.trim(), &args.edits)?;

    Ok((target_path, original, updated))
}

impl ToolMeta for Tool {
    const NAME: &'static str = "edit_file";
    const DESCRIPTION: &'static str = "Modify an existing file in the workspace by applying one or more disjoint, hash-anchored edits atomically. Each edit targets a line (or line range) by its `LINE#HASH` anchor exactly as printed by `read_file`/`search`, so edits are robust to whitespace drift and unambiguous even when the same text repeats. Always use this instead of `create_file` when the file already exists.";
    const PARAM_HINT: &'static str = "{\"file_path\": \"...\", \"edits\": [{\"op\": \"replace\", \"pos\": \"42#a3\", \"lines\": [\"...\"]}]}";
    const SHORT_SUMMARY: &'static str =
        "Apply hash-anchored (LINE#HASH) edits to an existing workspace file.";
    type Args = EditFileArgs;

    fn format_approval(
        out: &mut String,
        args: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        config: &Config,
        active_skill: Option<&str>,
    ) {
        let file_path = obj
            .get("file_path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let _ = writeln!(out, "  file_path: {file_path}");
        approval::append_filtered_kvs(out, obj, &["file_path", "edits"]);

        let preview = parse_args::<EditFileArgs>(args, Self::NAME).and_then(|parsed| {
            preview_edits(
                &parsed,
                &ToolContext::new(config, active_skill, None, &SessionToolState::default(), 0)?,
            )
        });

        match preview {
            Ok((_, original, updated)) => {
                let edit_count = args
                    .get("edits")
                    .and_then(serde_json::Value::as_array)
                    .map(|e| e.len())
                    .unwrap_or(0);
                let _ = writeln!(out, "  edits: {edit_count}");
                approval::append_unified_diff(out, file_path, &original, &updated);
            }
            Err(e) => {
                approval::append_warning(out, &e);
            }
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("file_path")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
    }

    fn format_result(args: &Value, result: &str, is_error: bool) -> String {
        let edits = args.get("edits").and_then(Value::as_array);
        let Some(edits) = edits.filter(|e| !e.is_empty()) else {
            return result.to_string();
        };
        let summary = display::format_hash_edits(edits);
        if is_error && !result.trim().is_empty() {
            format!("{result}\n\n{summary}")
        } else {
            format!("{summary}{result}")
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let (target_path, _, updated) = preview_edits(&args, ctx)?;
        atomic_write_file(&target_path, updated).context("Error writing file")?;

        let path = args.file_path.trim();
        if args.edits.len() == 1 {
            Ok(format!("Successfully edited {path}"))
        } else {
            Ok(format!("Successfully applied {} edits to {path}", args.edits.len()))
        }
    }
}
