//! Shared display helpers for tool result formatting.
//! Used by both trait `format_result` overrides and the UI render layer.

use super::executor::utils::edit::EditHunk;
use serde_json::Value;
use similar::{ChangeTag, TextDiff};
use std::path::Path;

/// Truncate a string to `max_chars` characters, appending "..." if truncated.
fn truncate(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", &s[..idx]),
        None => s.to_string(),
    }
}

/// Format a single parameter value for display in the "Parameters:" block.
pub fn format_param_value(v: &Value) -> String {
    match v {
        Value::String(s) => truncate(&s.replace('\n', "\\n"), 120),
        Value::Array(arr) if arr.iter().all(Value::is_object) => {
            format!("[{} items]", arr.len())
        }
        _ => {
            let s = serde_json::to_string(v).unwrap_or_default();
            truncate(&s.replace('\n', "\\n"), 120)
        }
    }
}

/// Default body formatting: "Parameters:\n  k: v\n\n{result}".
pub fn default_format_result(args: &Value, result: &str) -> String {
    let Some(obj) = args.as_object().filter(|o| !o.is_empty()) else {
        return result.to_string();
    };
    let mut param_lines = vec![String::from("Parameters:")];
    for (k, v) in obj {
        let val_str = format_param_value(v);
        param_lines.push(format!("  {k}: {val_str}"));
    }
    let params_block = param_lines.join("\n");
    if result.trim().is_empty() {
        params_block
    } else {
        format!("{params_block}\n\n{result}")
    }
}

/// Compute a code fence that won't collide with backticks in the content.
pub fn fence_for_content(content: &str) -> String {
    let mut max_run = 2usize;
    let mut cur = 0usize;
    for b in content.bytes() {
        if b == b'`' {
            cur += 1;
            if cur > max_run {
                max_run = cur;
            }
        } else {
            cur = 0;
        }
    }
    "`".repeat(max_run + 1)
}

/// Map a file extension to a syntax-highlighting language tag.
pub fn lang_for_path(path: &str) -> &'static str {
    match Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("rs") => "rs",
        Some("toml") => "toml",
        Some("json" | "jsonc" | "jsonl") => "json",
        Some("yaml" | "yml") => "yaml",
        Some("sh" | "bash" | "zsh" | "fish") => "sh",
        Some("py") => "py",
        Some("ts" | "tsx") => "ts",
        Some("js" | "jsx") => "js",
        Some("go") => "go",
        Some("lua") => "lua",
        Some("sql") => "sql",
        Some("diff" | "patch") => "diff",
        Some("c" | "h" | "cpp" | "hpp" | "cc" | "cxx") => "cpp",
        Some("css" | "scss") => "css",
        _ => "",
    }
}

/// Render edit hunks as a unified-diff-style string.
pub fn format_edit_hunks_diff(edits: &[EditHunk]) -> String {
    let mut sections = Vec::with_capacity(edits.len());
    for (idx, hunk) in edits.iter().enumerate() {
        let mut hunk_lines = Vec::new();
        match (edits.len() > 1, hunk.replace_all) {
            (true, true) => {
                hunk_lines.push(format!(
                    "@@ edit {}/{} (replace_all) @@",
                    idx + 1,
                    edits.len()
                ));
            }
            (true, false) => {
                hunk_lines.push(format!("@@ edit {}/{} @@", idx + 1, edits.len()));
            }
            (false, true) => {
                hunk_lines.push("@@ replace_all @@".to_string());
            }
            (false, false) => {}
        }

        if let Some(end_anchor) = hunk.end_search_string.as_deref() {
            for line in hunk.search_string.lines() {
                hunk_lines.push(format!("-{}", line.trim_end_matches('\r')));
            }
            hunk_lines.push("- ... (through end_search_string) ...".to_string());
            for line in end_anchor.lines() {
                hunk_lines.push(format!("-{}", line.trim_end_matches('\r')));
            }
            for line in hunk.replace_string.lines() {
                hunk_lines.push(format!("+{}", line.trim_end_matches('\r')));
            }
        } else {
            let diff = TextDiff::from_lines(&hunk.search_string, &hunk.replace_string);
            for change in diff.iter_all_changes() {
                let prefix = match change.tag() {
                    ChangeTag::Delete => "-",
                    ChangeTag::Insert => "+",
                    ChangeTag::Equal => " ",
                };
                let line = change.value().trim_end_matches(['\r', '\n']);
                hunk_lines.push(format!("{prefix}{line}"));
            }
        }
        sections.push(hunk_lines.join("\n"));
    }
    sections.join("\n")
}
