use super::{
    BlockingTool, SessionToolState, ToolContext, ToolMeta, display,
    executor::approval,
    executor::utils::{
        edit::{ApplyEditsResult, EditHunk, apply_hunks_detailed},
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

/// Accepts an integer or numeric string for the legacy flat `start_line` field
/// on `RawEditFileArgs` (which is intentionally omitted from `EditFileArgs`'s
/// public JSON Schema and therefore not covered by schema-driven coercion).
fn deserialize_flat_start_line<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<Value>::deserialize(deserializer)? {
        None => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom("expected a non-negative integer")),
        Some(Value::String(s)) => s
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| serde::de::Error::custom("expected a non-negative integer")),
        Some(_) => Err(serde::de::Error::custom("expected a non-negative integer")),
    }
}

#[derive(Deserialize)]
struct RawEditFileArgs {
    file_path: String,
    #[serde(default)]
    edits: Vec<EditHunk>,
    #[serde(default)]
    search_string: Option<String>,
    #[serde(default)]
    end_search_string: Option<String>,
    #[serde(default)]
    replace_string: Option<String>,
    #[serde(default, deserialize_with = "deserialize_flat_start_line")]
    start_line: Option<usize>,
    #[serde(default)]
    replace_all: bool,
}

impl From<RawEditFileArgs> for EditFileArgs {
    fn from(mut raw: RawEditFileArgs) -> Self {
        if raw.edits.is_empty()
            && let Some(search_string) = raw.search_string
        {
            raw.edits.push(EditHunk {
                search_string,
                end_search_string: raw.end_search_string,
                replace_string: raw.replace_string.unwrap_or_default(),
                start_line: raw.start_line,
                replace_all: raw.replace_all,
            });
        }
        Self {
            file_path: raw.file_path,
            edits: raw.edits,
        }
    }
}

#[derive(JsonSchema)]
pub struct EditFileArgs {
    /// Path to the file (relative to CWD, or absolute/`~/` under `app.write_roots`).
    file_path: String,
    /// Disjoint search/replace hunks to apply atomically to the file in a single pass.
    edits: Vec<EditHunk>,
}

impl<'de> Deserialize<'de> for EditFileArgs {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        RawEditFileArgs::deserialize(deserializer).map(Into::into)
    }
}

fn preview_edits(
    args: &EditFileArgs,
    ctx: &ToolContext,
) -> Result<(PathBuf, String, ApplyEditsResult)> {
    if args.edits.is_empty() {
        bail!("'edits' array cannot be empty");
    }

    let target_path = ctx.resolve_existing_writable_path(&args.file_path)?;
    let original = fs::read_to_string(&target_path).context("Error reading file")?;
    let applied = apply_hunks_detailed(&original, args.file_path.trim(), &args.edits)?;

    Ok((target_path, original, applied))
}

fn fallback_hunk_preview(args: &EditFileArgs) -> (String, String) {
    let join_field = |f: fn(&EditHunk) -> &str| {
        args.edits
            .iter()
            .map(f)
            .collect::<Vec<_>>()
            .join("\n// ---\n")
    };
    (
        join_field(|h| &h.search_string),
        join_field(|h| &h.replace_string),
    )
}

impl ToolMeta for Tool {
    const NAME: &'static str = "edit_file";
    const DESCRIPTION: &'static str = "Modify an existing file in the workspace by applying one or more disjoint search/replace hunks atomically. Prefer focused, unique hunks (or pass `start_line` on a hunk to disambiguate duplicates); use `end_search_string` to replace a large block using only its opening and closing anchor lines, or `replace_all: true` to replace every occurrence of a pattern in the file. For rewriting an entire file from scratch, use `create_file` with `overwrite: true`.";
    const PARAM_HINT: &'static str = "{\"file_path\": \"...\", \"edits\": [...]}";
    const SHORT_SUMMARY: &'static str =
        "Apply exact search/replace edits to an existing workspace file.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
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
        approval::append_filtered_kvs(
            out,
            obj,
            &[
                "file_path",
                "edits",
                "search_string",
                "end_search_string",
                "replace_string",
                "start_line",
                "replace_all",
            ],
        );

        let preview = parse_args::<EditFileArgs>(args, Self::NAME).and_then(|parsed| {
            preview_edits(
                &parsed,
                &ToolContext::new(config, active_skill, None, &SessionToolState::default(), 0)?,
            )
        });

        match preview {
            Ok((_, original, applied)) => {
                let _ = writeln!(out, "  hunks: {}", applied.hunk_count);
                approval::append_unified_diff(out, file_path, &original, &applied.updated);
            }
            Err(e) => {
                approval::append_warning(out, &e);
                let (raw_search, raw_replace) = parse_args::<EditFileArgs>(args, Self::NAME)
                    .map(|parsed| fallback_hunk_preview(&parsed))
                    .unwrap_or_default();
                approval::append_unified_diff(out, file_path, &raw_search, &raw_replace);
            }
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("file_path")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
    }

    fn format_result(args: &Value, result: &str, is_error: bool) -> String {
        if is_error {
            return result.to_string();
        }
        let Ok(parsed) = parse_args::<EditFileArgs>(args, Self::NAME) else {
            return result.to_string();
        };
        if parsed.edits.is_empty() {
            return result.to_string();
        }
        let diff_body = display::format_edit_hunks_diff(&parsed.edits);
        let fence = display::fence_for_content(&diff_body);
        format!("{result}\n{fence}diff\n{diff_body}\n{fence}")
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let (target_path, _, applied) = preview_edits(&args, ctx)?;
        atomic_write_file(&target_path, &applied.updated).context("Error writing file")?;

        Ok(applied.format_summary(args.file_path.trim()))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn deserializes_flat_and_double_serialized_edits() {
        let flat: EditFileArgs = parse_args(
            &json!({
                "file_path": "src/a.rs",
                "search_string": "old",
                "replace_string": "new",
                "start_line": "12"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(flat.edits.len(), 1);
        assert_eq!(flat.edits[0].search_string, "old");
        assert_eq!(flat.edits[0].replace_string, "new");
        assert_eq!(flat.edits[0].start_line, Some(12));

        let stringified: EditFileArgs = parse_args(
            &json!({
                "file_path": "src/a.rs",
                "edits": "[{\"search_string\": \"a\", \"replace_string\": \"b\", \"start_line\": \"7\"}]"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(stringified.edits.len(), 1);
        assert_eq!(stringified.edits[0].replace_string, "b");
        assert_eq!(stringified.edits[0].start_line, Some(7));
    }

    #[test]
    fn format_result_omits_fake_diff_on_error_and_renders_coerced_diff_on_success() {
        let args = json!({
            "file_path": "src/a.rs",
            "edits": "[{\"search_string\": \"let a = 1;\", \"replace_string\": \"let a = 2;\"}]"
        });
        let err_out = Tool::format_result(&args, "Error: search_string not found", true);
        assert_eq!(err_out, "Error: search_string not found");

        let ok_out = Tool::format_result(
            &args,
            "Successfully edited src/a.rs (L1 -> L1; 1 lines total)",
            false,
        );
        assert!(
            ok_out.starts_with("Successfully edited src/a.rs (L1 -> L1; 1 lines total)\n"),
            "{ok_out}"
        );
        assert!(ok_out.contains("-let a = 1;"), "{ok_out}");
        assert!(ok_out.contains("+let a = 2;"), "{ok_out}");
    }

    #[test]
    fn deserializes_end_search_string_and_replace_all_and_formats_diff() {
        let args_val = json!({
            "file_path": "src/a.rs",
            "edits": [
                {
                    "search_string": "fn start() {",
                    "end_search_string": "} // end",
                    "replace_string": "fn start() {}"
                },
                {
                    "search_string": "old_tok",
                    "replace_string": "new_tok",
                    "replace_all": true
                }
            ]
        });
        let parsed: EditFileArgs = parse_args(&args_val, Tool::NAME).unwrap();
        assert_eq!(parsed.edits.len(), 2);
        assert_eq!(
            parsed.edits[0].end_search_string.as_deref(),
            Some("} // end")
        );
        assert!(!parsed.edits[0].replace_all);
        assert!(parsed.edits[1].replace_all);

        let rendered = Tool::format_result(
            &args_val,
            "Successfully applied 2 edits to src/a.rs (hunk 1: L1..5 -> L1; hunk 2: 2 replacements at lines 6, 8; 8 lines total)",
            false,
        );
        assert!(
            rendered.contains("Successfully applied 2 edits to src/a.rs"),
            "{rendered}"
        );
        assert!(
            rendered.contains("- ... (through end_search_string) ..."),
            "{rendered}"
        );
        assert!(
            rendered.contains("@@ edit 2/2 (replace_all) @@"),
            "{rendered}"
        );
    }
}
