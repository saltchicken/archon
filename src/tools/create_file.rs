use super::{
    BlockingTool, SessionToolState, ToolContext, ToolMeta,
    executor::{
        approval,
        utils::{fs::atomic_write_file, path::ensure_parent_dir},
    },
    parse_args,
};
use crate::config::Config;
use anyhow::{Context, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use similar::{ChangeTag, TextDiff};
use std::{fmt::Write as _, fs};

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct CreateFileArgs {
    /// Relative path for the file in the workspace.
    file_path: String,
    /// Complete contents to write to the file.
    content: String,
    /// If true, overwrites the file if it already exists. Defaults to false (prefer `edit_file` for targeted changes; use `overwrite: true` only for full-file rewrites).
    #[serde(default)]
    overwrite: bool,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "create_file";
    const DESCRIPTION: &'static str = "Create a new file in the workspace, or replace an existing file when `overwrite: true` is passed. Fails by default if the file already exists—prefer `edit_file` for targeted edits, and use `overwrite: true` when rewriting most or all of a file.";
    const PARAM_HINT: &'static str = "<file_path> <content> [overwrite=true]";
    const SHORT_SUMMARY: &'static str =
        "Create a new workspace file (or overwrite an existing file with overwrite=true).";
    type Args = CreateFileArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["file_path", "content"]
    }

    fn format_approval(
        out: &mut String,
        args: &Value,
        obj: &serde_json::Map<String, Value>,
        config: &Config,
        active_skill: Option<&str>,
    ) {
        let parsed = parse_args::<CreateFileArgs>(args, Self::NAME);
        let Ok(parsed) = parsed else {
            approval::format_generic_approval(out, obj);
            return;
        };

        let ctx_res = ToolContext::new(
            config,
            active_skill,
            None,
            &SessionToolState::default(),
            0,
            Vec::new(),
        )
        .and_then(|ctx| ctx.resolve_writable_path(&parsed.file_path, parsed.overwrite));

        match ctx_res {
            Ok((target_path, true)) => {
                let file_path = parsed.file_path.trim();
                let _ = writeln!(out, "  file_path: {file_path}");
                let _ = writeln!(out, "  overwrite: true");
                approval::append_filtered_kvs(out, obj, &["file_path", "content", "overwrite"]);
                match fs::read_to_string(&target_path) {
                    Ok(original) => {
                        approval::append_unified_diff(out, file_path, &original, &parsed.content);
                    }
                    Err(_) => {
                        let _ = write!(out, "\n--- CONTENT ---\n{}\n", parsed.content);
                    }
                }
            }
            Ok((_, false)) => {
                approval::format_generic_approval(out, obj);
            }
            Err(e) => {
                let file_path = parsed.file_path.trim();
                let _ = writeln!(out, "  file_path: {file_path}");
                approval::append_filtered_kvs(out, obj, &["file_path", "content"]);
                approval::append_warning(out, &e);
            }
        }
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
        let (target_path, existed) = ctx.resolve_writable_path(&args.file_path, args.overwrite)?;
        let old_content = existed
            .then(|| fs::read_to_string(&target_path).ok())
            .flatten();
        ensure_parent_dir(&target_path, &ctx.root, "created path")?;
        atomic_write_file(&target_path, &args.content).context("Error writing file")?;

        let path = args.file_path.trim();
        if existed {
            if let Some(old) = old_content {
                let diff = TextDiff::from_lines(&old, &args.content);
                let mut added = 0usize;
                let mut removed = 0usize;
                for change in diff.iter_all_changes() {
                    match change.tag() {
                        ChangeTag::Insert => added += 1,
                        ChangeTag::Delete => removed += 1,
                        ChangeTag::Equal => {}
                    }
                }
                Ok(format!(
                    "Successfully overwrote {path} (+{added} -{removed} lines)"
                ))
            } else {
                Ok(format!("Successfully overwrote {path}"))
            }
        } else {
            Ok(format!("Successfully created {path}"))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    fn test_ctx(dir: &TempDir) -> (Config, ToolContext) {
        let cfg = Config {
            workspace: Some(dir.path().to_string_lossy().into_owned()),
            ..Config::default()
        };
        let ctx = ToolContext::new(
            &cfg,
            None,
            None,
            &SessionToolState::default(),
            4096,
            Vec::new(),
        )
        .unwrap();
        (cfg, ctx)
    }

    #[test]
    fn create_file_blocks_existing_by_default_and_overwrites_with_flag() {
        let dir = TempDir::new().unwrap();
        let (cfg, ctx) = test_ctx(&dir);

        let out = Tool::execute(
            CreateFileArgs {
                file_path: "src/demo.rs".into(),
                content: "fn a() {}\n".into(),
                overwrite: false,
            },
            &ctx,
        )
        .unwrap();
        assert_eq!(out, "Successfully created src/demo.rs");

        // Default overwrite=false fails safely.
        let err = Tool::execute(
            CreateFileArgs {
                file_path: "src/demo.rs".into(),
                content: "fn b() {}\n".into(),
                overwrite: false,
            },
            &ctx,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("overwrite: true"), "{err}");

        // Approval preview renders a unified diff when overwrite=true.
        let overwrite_args = json!({
            "file_path": "src/demo.rs",
            "content": "fn b() {}\nfn c() {}\n",
            "overwrite": true
        });
        let mut preview = String::new();
        Tool::format_approval(
            &mut preview,
            &overwrite_args,
            overwrite_args.as_object().unwrap(),
            &cfg,
            None,
        );
        assert!(preview.contains("--- UNIFIED DIFF ---"), "{preview}");
        assert!(preview.contains("-fn a() {}"), "{preview}");
        assert!(preview.contains("+fn b() {}"), "{preview}");

        // Overwrite succeeds cleanly without ENOTDIR.
        let ok = Tool::execute(
            CreateFileArgs {
                file_path: "src/demo.rs".into(),
                content: "fn b() {}\nfn c() {}\n".into(),
                overwrite: true,
            },
            &ctx,
        )
        .unwrap();
        assert!(
            ok.contains("Successfully overwrote src/demo.rs (+2 -1 lines)"),
            "{ok}"
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("src/demo.rs")).unwrap(),
            "fn b() {}\nfn c() {}\n"
        );
    }
}
