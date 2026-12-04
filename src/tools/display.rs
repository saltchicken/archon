//! Shared display helpers for tool result formatting.
//! Used by both trait `format_result` overrides and the UI render layer.

use serde_json::Value;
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

/// Render a compact, ordered summary of hash-anchored (`HashEdit`) operations
/// for the `edit_file` result/approval display.
pub fn format_hash_edits(edits: &[Value]) -> String {
    let mut out = String::new();
    for (idx, edit) in edits.iter().enumerate() {
        let op = edit.get("op").and_then(Value::as_str).unwrap_or("?");
        let pos = edit.get("pos").and_then(Value::as_str).unwrap_or("");
        let end = edit.get("end").and_then(Value::as_str);
        let line_count = edit
            .get("lines")
            .and_then(Value::as_array)
            .map(|l| l.len())
            .unwrap_or(0);
        match op {
            "replace" => match end {
                Some(e) => out.push_str(&format!("  {}. replace {}..{} ({} line(s))\n", idx + 1, pos, e, line_count)),
                None => out.push_str(&format!("  {}. replace {} ({} line(s))\n", idx + 1, pos, line_count)),
            },
            "delete" => match end {
                Some(e) => out.push_str(&format!("  {}. delete {}..{}\n", idx + 1, pos, e)),
                None => out.push_str(&format!("  {}. delete {}\n", idx + 1, pos)),
            },
            "insert_after" => {
                let target = if pos.is_empty() { "EOF" } else { pos };
                out.push_str(&format!("  {}. insert_after {} ({} line(s))\n", idx + 1, target, line_count));
            }
            "insert_before" => {
                let target = if pos.is_empty() { "BOF" } else { pos };
                out.push_str(&format!("  {}. insert_before {} ({} line(s))\n", idx + 1, target, line_count));
            }
            _ => out.push_str(&format!("  {}. {op}\n", idx + 1)),
        }
    }
    out
}
