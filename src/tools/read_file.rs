use super::{
    BlockingTool, ToolContext, ToolMeta, display,
    executor::{approval, utils::fs::read_file_contents},
    parse_args,
};
use crate::config::Config;
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{fmt::Write as _, fs, path::PathBuf};

pub struct Tool;

/// Minimum byte budget needed for `read_file_contents` to emit at least one line
/// plus its pagination footer (`64` content floor + `160` footer reserve).
const MIN_FILE_READ_BUDGET: usize = 224;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
pub struct FileReadRequest {
    /// Path to the file in the workspace (or inside a skill directory). Also
    /// accepts an absolute path into a directory configured via
    /// `app.read_roots` (e.g. `~/.cargo/registry/src`).
    #[serde(alias = "path")]
    pub file_path: String,
    /// Optional 1-based starting line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub start_line: Option<usize>,
    /// Optional 1-based ending line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub end_line: Option<usize>,
}

#[derive(Deserialize)]
struct RawReadFileArgs {
    #[serde(default, alias = "path")]
    file_path: Option<String>,
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    start_line: Option<usize>,
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    end_line: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_file_requests")]
    files: Vec<FileReadRequest>,
}

#[derive(Debug, Clone, JsonSchema)]
pub struct ReadFileArgs {
    /// Path to a single file in the workspace (or inside a skill directory). Also
    /// accepts an absolute path into a directory configured via
    /// `app.read_roots` (e.g. `~/.cargo/registry/src`). Omit when using `files`.
    #[serde(default)]
    pub file_path: Option<String>,
    /// Optional 1-based starting line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-based ending line number (inclusive). If set, output lines are prefixed with line numbers.
    #[serde(default)]
    pub end_line: Option<usize>,
    /// Multiple files to read in a single call, each with its own `file_path` and optional `[start_line, end_line]` range.
    #[serde(default)]
    pub files: Vec<FileReadRequest>,
}

impl<'de> Deserialize<'de> for ReadFileArgs {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawReadFileArgs::deserialize(deserializer)?;
        if raw.file_path.is_none() && raw.files.is_empty() {
            return Err(serde::de::Error::custom(
                "missing required argument: provide `file_path` or a non-empty `files` array",
            ));
        }
        Ok(Self {
            file_path: raw.file_path,
            start_line: raw.start_line,
            end_line: raw.end_line,
            files: raw.files,
        })
    }
}

impl ReadFileArgs {
    fn into_requests(self) -> Vec<FileReadRequest> {
        let has_top_file = self.file_path.is_some();
        let mut requests = Vec::with_capacity(usize::from(has_top_file) + self.files.len());
        if let Some(file_path) = self.file_path {
            requests.push(FileReadRequest {
                file_path,
                start_line: self.start_line,
                end_line: self.end_line,
            });
        }
        for mut req in self.files {
            if !has_top_file {
                req.start_line = req.start_line.or(self.start_line);
                req.end_line = req.end_line.or(self.end_line);
            }
            requests.push(req);
        }
        requests
    }
}

fn parse_file_requests_value(
    value: Value,
    idx_ctx: Option<usize>,
) -> std::result::Result<Vec<FileReadRequest>, String> {
    let prefix = match idx_ctx {
        Some(i) => format!("files[{i}]: "),
        None => String::new(),
    };

    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                let mut parsed = parse_file_requests_value(item, Some(idx_ctx.unwrap_or(i)))?;
                out.append(&mut parsed);
            }
            Ok(out)
        }
        Value::Object(_) => serde_json::from_value::<FileReadRequest>(value)
            .map(|req| vec![req])
            .map_err(|e| format!("{prefix}{e}")),
        Value::String(s) => {
            let trimmed = s.trim();
            if ((trimmed.starts_with('[') && trimmed.ends_with(']'))
                || (trimmed.starts_with('{') && trimmed.ends_with('}')))
                && let Ok(parsed_json) = serde_json::from_str::<Value>(trimmed)
                && matches!(parsed_json, Value::Array(_) | Value::Object(_))
            {
                return parse_file_requests_value(parsed_json, idx_ctx);
            }
            Ok(vec![FileReadRequest {
                file_path: s,
                start_line: None,
                end_line: None,
            }])
        }
        _ => Err(format!(
            "{prefix}expected a file path string, a file request object, or an array of them"
        )),
    }
}

fn deserialize_file_requests<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<FileReadRequest>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Value::deserialize(deserializer)?;
    parse_file_requests_value(raw, None).map_err(serde::de::Error::custom)
}

fn format_range_suffix(start_line: Option<usize>, end_line: Option<usize>) -> String {
    match (start_line, end_line) {
        (Some(s), Some(e)) => format!(" (lines {s}..{e})"),
        (Some(s), None) => format!(" (from line {s})"),
        (None, Some(e)) => format!(" (lines 1..{e})"),
        (None, None) => String::new(),
    }
}

fn section_title(req: &FileReadRequest) -> String {
    let path = req.file_path.trim();
    let range = format_range_suffix(req.start_line, req.end_line);
    format!("{path}{range}")
}

fn section_header(req: &FileReadRequest) -> String {
    format!("=== {} ===", section_title(req))
}

fn normalize_multi_file_body(content: String) -> String {
    if content.is_empty() {
        "(Empty file)".to_string()
    } else {
        content.trim_end_matches('\n').to_string()
    }
}

/// Computes the water-filling per-file byte cap so small files keep their full
/// content while larger files split the remaining budget evenly.
fn water_fill_cap(sizes: &[usize], budget: usize) -> usize {
    if sizes.is_empty() {
        return budget;
    }
    let mut sorted = sizes.to_vec();
    sorted.sort_unstable();
    let mut remaining = budget;
    for (idx, &sz) in sorted.iter().enumerate() {
        let left = sorted.len() - idx;
        let share = remaining / left;
        if sz <= share {
            remaining = remaining.saturating_sub(sz);
        } else {
            return share;
        }
    }
    budget
}

enum SlotState {
    Ready {
        body: String,
        is_error: bool,
        reread_path: Option<PathBuf>,
    },
    NeedsCap(PathBuf),
}

impl SlotState {
    fn is_ok(&self) -> bool {
        match self {
            Self::Ready { is_error, .. } => !is_error,
            Self::NeedsCap(_) => true,
        }
    }

    fn ok_demand(&self) -> Option<usize> {
        match self {
            Self::Ready {
                body,
                is_error: false,
                ..
            } => Some(body.len()),
            Self::NeedsCap(_) => Some(usize::MAX),
            Self::Ready { is_error: true, .. } => None,
        }
    }
}

fn execute_multi_file(requests: &[FileReadRequest], ctx: &ToolContext) -> Result<String> {
    let headers: Vec<String> = requests.iter().map(section_header).collect();
    let total_overhead: usize =
        headers.iter().map(|h| h.len() + 1).sum::<usize>() + 2 * (requests.len() - 1);
    let content_budget = ctx.max_output_size.saturating_sub(total_overhead);
    let initial_read_budget = content_budget.max(MIN_FILE_READ_BUDGET);

    let mut slots: Vec<SlotState> = Vec::with_capacity(requests.len());

    for req in requests {
        let display_path = req.file_path.trim();
        let target_path = match ctx.resolve_readable_path(&req.file_path) {
            Ok(p) => p,
            Err(e) => {
                slots.push(SlotState::Ready {
                    body: format!("Error: {e:#}"),
                    is_error: true,
                    reread_path: None,
                });
                continue;
            }
        };

        if !target_path.is_file() {
            slots.push(SlotState::Ready {
                body: format!("Error: Target is not a file: {display_path}"),
                is_error: true,
                reread_path: None,
            });
            continue;
        }

        let unranged = req.start_line.is_none() && req.end_line.is_none();
        if unranged
            && fs::metadata(&target_path)
                .map(|m| m.len())
                .unwrap_or(u64::MAX)
                > content_budget as u64
        {
            slots.push(SlotState::NeedsCap(target_path));
            continue;
        }

        match read_file_contents(
            &target_path,
            display_path,
            req.start_line,
            req.end_line,
            initial_read_budget,
        ) {
            Ok(content) => slots.push(SlotState::Ready {
                body: normalize_multi_file_body(content),
                is_error: false,
                reread_path: Some(target_path),
            }),
            Err(e) => slots.push(SlotState::Ready {
                body: format!("Error: {e:#}"),
                is_error: true,
                reread_path: None,
            }),
        }
    }

    let ok_demands: Vec<usize> = slots.iter().filter_map(SlotState::ok_demand).collect();
    if ok_demands.is_empty() {
        let details = requests
            .iter()
            .zip(slots.iter())
            .map(|(req, slot)| match slot {
                SlotState::Ready { body, .. } => format!("- {}: {body}", section_title(req)),
                SlotState::NeedsCap(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        bail!(
            "Failed to read all {} requested files:\n{details}",
            requests.len()
        );
    }

    let error_bytes: usize = slots
        .iter()
        .filter_map(|slot| match slot {
            SlotState::Ready {
                body,
                is_error: true,
                ..
            } => Some(body.len()),
            _ => None,
        })
        .sum();
    let avail_for_ok = content_budget.saturating_sub(error_bytes);

    let has_uncapped = slots.iter().any(|s| matches!(s, SlotState::NeedsCap(_)));
    let total_ok_bytes: usize = ok_demands
        .iter()
        .fold(0usize, |acc, &sz| acc.saturating_add(sz));

    if has_uncapped || total_ok_bytes > avail_for_ok {
        let cap = water_fill_cap(&ok_demands, avail_for_ok);

        // Track remaining budget for capped files when the per-file cap is below
        // `MIN_FILE_READ_BUDGET` so we never silently exceed `ctx.max_output_size`.
        let small_kept_bytes: usize = slots
            .iter()
            .filter_map(|s| match s {
                SlotState::Ready {
                    body,
                    is_error: false,
                    ..
                } if body.len() <= cap => Some(body.len()),
                _ => None,
            })
            .sum();
        let mut remaining_for_capped = avail_for_ok.saturating_sub(small_kept_bytes);

        for (req, slot) in requests.iter().zip(slots.iter_mut()) {
            let needs_reread = match slot {
                SlotState::NeedsCap(_) => true,
                SlotState::Ready {
                    body,
                    is_error: false,
                    reread_path: Some(_),
                } => body.len() > cap,
                _ => false,
            };
            if !needs_reread {
                continue;
            }

            let target_path = match slot {
                SlotState::NeedsCap(p) => p.clone(),
                SlotState::Ready {
                    reread_path: Some(p),
                    ..
                } => p.clone(),
                _ => continue,
            };

            let display_path = req.file_path.trim();
            let file_budget = if cap >= MIN_FILE_READ_BUDGET {
                cap
            } else if remaining_for_capped >= MIN_FILE_READ_BUDGET {
                MIN_FILE_READ_BUDGET
            } else {
                *slot = SlotState::Ready {
                    body: format!(
                        "[Skipped: output budget exhausted — read '{display_path}' separately]"
                    ),
                    is_error: false,
                    reread_path: None,
                };
                continue;
            };

            match read_file_contents(
                &target_path,
                display_path,
                req.start_line,
                req.end_line,
                file_budget,
            ) {
                Ok(content) => {
                    let body = normalize_multi_file_body(content);
                    remaining_for_capped = remaining_for_capped.saturating_sub(body.len());
                    *slot = SlotState::Ready {
                        body,
                        is_error: false,
                        reread_path: None,
                    };
                }
                Err(e) => {
                    *slot = SlotState::Ready {
                        body: format!("Error: {e:#}"),
                        is_error: true,
                        reread_path: None,
                    };
                }
            }
        }
    }

    if !slots.iter().any(SlotState::is_ok) {
        let details = requests
            .iter()
            .zip(slots.iter())
            .map(|(req, slot)| match slot {
                SlotState::Ready { body, .. } => format!("- {}: {body}", section_title(req)),
                SlotState::NeedsCap(_) => unreachable!(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        bail!(
            "Failed to read all {} requested files:\n{details}",
            requests.len()
        );
    }

    let sections: Vec<String> = headers
        .iter()
        .zip(slots)
        .map(|(header, slot)| match slot {
            SlotState::Ready { body, .. } => format!("{header}\n{body}"),
            SlotState::NeedsCap(_) => unreachable!(),
        })
        .collect();

    Ok(sections.join("\n\n"))
}

fn format_multi_file_result(requests: &[FileReadRequest], result: &str) -> Option<String> {
    let first_prefix = format!("{}\n", section_header(&requests[0]));
    if !result.starts_with(&first_prefix) {
        return None;
    }

    let mut bodies: Vec<&str> = Vec::with_capacity(requests.len());
    let mut cursor = first_prefix.len();

    for req in &requests[1..] {
        let sep = format!("\n\n{}\n", section_header(req));
        let rel_idx = result[cursor..].find(&sep)?;
        bodies.push(&result[cursor..cursor + rel_idx]);
        cursor += rel_idx + sep.len();
    }
    bodies.push(&result[cursor..]);

    let rendered: Vec<String> = requests
        .iter()
        .zip(bodies)
        .map(|(req, body)| {
            let title = section_title(req);
            if body.starts_with("Error: ")
                || body == "(Empty file)"
                || body.starts_with("[Skipped: ")
            {
                format!("**{title}**\n{body}")
            } else {
                let lang = display::lang_for_path(req.file_path.trim());
                let fence = display::fence_for_content(body);
                format!("**{title}**\n{fence}{lang}\n{body}\n{fence}")
            }
        })
        .collect();

    Some(rendered.join("\n\n"))
}

fn promote_single_to_files(map: &mut Map<String, Value>) {
    let Some(first_path) = map.remove("file_path") else {
        return;
    };
    let mut item = Map::new();
    item.insert("file_path".into(), first_path);
    if let Some(s) = map.remove("start_line") {
        item.insert("start_line".into(), s);
    }
    if let Some(e) = map.remove("end_line") {
        item.insert("end_line".into(), e);
    }
    map.insert("files".into(), Value::Array(vec![Value::Object(item)]));
}

fn append_positional_to_files(token: &str, map: &mut Map<String, Value>) {
    if let Some(Value::Array(arr)) = map.get_mut("files") {
        if let Ok(n) = token.parse::<usize>()
            && let Some(Value::Object(last)) = arr.last_mut()
            && let Some(&k) = ["start_line", "end_line"]
                .iter()
                .find(|&&k| !last.contains_key(k))
        {
            last.insert(k.into(), Value::Number(n.into()));
            return;
        }
        let mut item = Map::new();
        item.insert("file_path".into(), Value::String(token.to_string()));
        arr.push(Value::Object(item));
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "read_file";
    const DESCRIPTION: &'static str = "Read the contents of one or more files in the workspace, inside an active skill directory (e.g. SKILL.md), or under a configured `app.read_roots` directory, optionally restricted to 1-based line ranges `[start_line, end_line]`. Pass `file_path` for a single file, or `files` to batch multiple files (or multiple ranges) in one call.";
    const PARAM_HINT: &'static str = "<file_path> [start_line] [end_line] | <file1> <file2> ...";
    const SHORT_SUMMARY: &'static str = "Read one or more workspace, active-skill, or read_roots files with optional 1-based line ranges.";
    type Args = ReadFileArgs;

    fn apply_positional_arg(token: &str, map: &mut Map<String, Value>) {
        if map.contains_key("files") {
            append_positional_to_files(token, map);
        } else if map.contains_key("file_path") {
            if let Ok(n) = token.parse::<usize>()
                && let Some(&k) = ["start_line", "end_line"]
                    .iter()
                    .find(|&&k| !map.contains_key(k))
            {
                map.insert(k.into(), Value::Number(n.into()));
            } else {
                promote_single_to_files(map);
                append_positional_to_files(token, map);
            }
        } else {
            map.insert("file_path".into(), Value::String(token.to_string()));
        }
    }

    fn format_approval(
        out: &mut String,
        args: &Value,
        obj: &Map<String, Value>,
        _config: &Config,
        _active_skill: Option<&str>,
    ) {
        if obj.contains_key("files")
            && let Ok(parsed) = parse_args::<ReadFileArgs>(args, Self::NAME)
        {
            let requests = parsed.into_requests();
            let _ = writeln!(out, "  files ({}):", requests.len());
            for req in &requests {
                let _ = writeln!(out, "    - {}", section_title(req));
            }
            approval::append_filtered_kvs(
                out,
                obj,
                &["file_path", "path", "start_line", "end_line", "files"],
            );
            return;
        }
        approval::format_generic_approval(out, obj);
    }

    fn header_label(args: &Value) -> Option<String> {
        if let Ok(parsed) = parse_args::<ReadFileArgs>(args, Self::NAME) {
            let paths: Vec<String> = parsed
                .into_requests()
                .into_iter()
                .map(|r| r.file_path.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect();
            return match paths.as_slice() {
                [] => None,
                [single] => Some(single.clone()),
                [a, b] => Some(format!("{a}, {b}")),
                [a, b, c] => Some(format!("{a}, {b}, {c}")),
                [a, b, rest @ ..] => Some(format!("{a}, {b} (+{} more)", rest.len())),
            };
        }

        args.get("file_path")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
    }

    fn format_result(args: &Value, result: &str, is_error: bool) -> String {
        if is_error || result.trim().is_empty() {
            return result.to_string();
        }
        if let Ok(parsed) = parse_args::<ReadFileArgs>(args, Self::NAME) {
            let requests = parsed.into_requests();
            if requests.len() > 1 {
                return format_multi_file_result(&requests, result)
                    .unwrap_or_else(|| result.to_string());
            }
            if let Some(req) = requests.first() {
                let lang = display::lang_for_path(req.file_path.trim());
                let fence = display::fence_for_content(result);
                return format!("{fence}{lang}\n{result}\n{fence}");
            }
        }
        let path = args.get("file_path").and_then(Value::as_str).unwrap_or("");
        let lang = display::lang_for_path(path);
        let fence = display::fence_for_content(result);
        format!("{fence}{lang}\n{result}\n{fence}")
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let requests = args.into_requests();
        if requests.is_empty() {
            bail!("Provide `file_path` or a non-empty `files` array.");
        }
        if requests.len() == 1 {
            let req = &requests[0];
            let target_path = ctx.resolve_readable_path(&req.file_path)?;
            return read_file_contents(
                &target_path,
                req.file_path.trim(),
                req.start_line,
                req.end_line,
                ctx.max_output_size,
            );
        }
        execute_multi_file(&requests, ctx)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::tools::SessionToolState;
    use serde_json::json;

    fn test_ctx(tmp: &tempfile::TempDir, max_output_size: usize) -> ToolContext {
        ToolContext {
            root: dunce::canonicalize(tmp.path()).unwrap(),
            max_output_size,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: Config::default(),
        }
    }

    #[test]
    fn deserializes_single_multi_string_and_double_serialized_args() {
        // Legacy single file with stringified line numbers
        let single: ReadFileArgs = serde_json::from_value(json!({
            "file_path": "src/a.rs",
            "start_line": "2",
            "end_line": 10
        }))
        .unwrap();
        assert_eq!(
            single.into_requests(),
            vec![FileReadRequest {
                file_path: "src/a.rs".into(),
                start_line: Some(2),
                end_line: Some(10),
            }]
        );

        // Structured multi-file + `path` alias + bare string element + bracketed filename
        let multi: ReadFileArgs = serde_json::from_value(json!({
            "files": [
                { "file_path": "src/a.rs", "start_line": 1, "end_line": 5 },
                { "path": "src/b.rs", "start_line": "10" },
                "src/routes/[id].tsx"
            ]
        }))
        .unwrap();
        assert_eq!(
            multi.into_requests(),
            vec![
                FileReadRequest {
                    file_path: "src/a.rs".into(),
                    start_line: Some(1),
                    end_line: Some(5),
                },
                FileReadRequest {
                    file_path: "src/b.rs".into(),
                    start_line: Some(10),
                    end_line: None,
                },
                FileReadRequest {
                    file_path: "src/routes/[id].tsx".into(),
                    start_line: None,
                    end_line: None,
                },
            ]
        );

        // Double-serialized JSON array in `files` + top-level fallback range
        let stringified: ReadFileArgs = serde_json::from_value(json!({
            "files": "[{\"file_path\": \"a.rs\"}, \"b.rs\"]",
            "start_line": 1,
            "end_line": 20
        }))
        .unwrap();
        assert_eq!(
            stringified.into_requests(),
            vec![
                FileReadRequest {
                    file_path: "a.rs".into(),
                    start_line: Some(1),
                    end_line: Some(20),
                },
                FileReadRequest {
                    file_path: "b.rs".into(),
                    start_line: Some(1),
                    end_line: Some(20),
                },
            ]
        );

        // Empty args or empty `files` array must fail deserialization
        assert!(serde_json::from_value::<ReadFileArgs>(json!({})).is_err());
        assert!(serde_json::from_value::<ReadFileArgs>(json!({ "files": [] })).is_err());
    }

    #[test]
    fn single_file_execution_matches_legacy_verbatim_output() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("a.rs"), "fn a() {}\n").unwrap();
        let ctx = test_ctx(&tmp, 4096);

        let via_file_path: ReadFileArgs =
            serde_json::from_value(json!({ "file_path": "a.rs" })).unwrap();
        assert_eq!(Tool::execute(via_file_path, &ctx).unwrap(), "fn a() {}\n");

        let via_single_files: ReadFileArgs =
            serde_json::from_value(json!({ "files": [{ "file_path": "a.rs" }] })).unwrap();
        assert_eq!(
            Tool::execute(via_single_files, &ctx).unwrap(),
            "fn a() {}\n"
        );
    }

    #[test]
    fn multi_file_reads_full_ranged_empty_and_duplicate_ranges() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("a.rs"), "line1\nline2\nline3\nline4\n").unwrap();
        fs::write(tmp.path().join("b.toml"), "[pkg]\nname = \"demo\"\n").unwrap();
        fs::write(tmp.path().join("empty.txt"), "").unwrap();
        let ctx = test_ctx(&tmp, 8192);

        let args: ReadFileArgs = serde_json::from_value(json!({
            "files": [
                { "file_path": "a.rs", "start_line": 1, "end_line": 2 },
                { "file_path": "a.rs", "start_line": 4, "end_line": 4 },
                { "file_path": "b.toml" },
                { "file_path": "empty.txt" }
            ]
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).unwrap();
        assert!(out.contains("=== a.rs (lines 1..2) ===\n   1: line1\n   2: line2"));
        assert!(out.contains("=== a.rs (lines 4..4) ===\n   4: line4"));
        assert!(out.contains("=== b.toml ===\n[pkg]\nname = \"demo\""));
        assert!(out.contains("=== empty.txt ===\n(Empty file)"));
    }

    #[test]
    fn multi_file_partial_error_returns_valid_files_and_inline_error() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("ok.rs"), "pub const X: u8 = 1;\n").unwrap();
        fs::write(tmp.path().join("secrets.json"), "{}\n").unwrap();
        let ctx = test_ctx(&tmp, 4096);

        let args: ReadFileArgs = serde_json::from_value(json!({
            "files": ["ok.rs", "missing.rs", "secrets.json"]
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).unwrap();
        assert!(out.contains("=== ok.rs ===\npub const X: u8 = 1;"));
        assert!(out.contains("=== missing.rs ===\nError: Target path does not exist"));
        assert!(out.contains("=== secrets.json ===\nError:"));
        assert!(out.contains("excluded pattern"));
    }

    #[test]
    fn multi_file_all_errors_returns_err() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp, 4096);

        let args: ReadFileArgs = serde_json::from_value(json!({
            "files": ["nope1.rs", "nope2.rs"]
        }))
        .unwrap();

        let err = Tool::execute(args, &ctx).unwrap_err().to_string();
        assert!(
            err.contains("Failed to read all 2 requested files"),
            "{err}"
        );
        assert!(err.contains("nope1.rs"), "{err}");
        assert!(err.contains("nope2.rs"), "{err}");
    }

    #[test]
    fn multi_file_water_filling_preserves_small_files_and_paginates_large_file_within_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let big: String = (1..=100)
            .map(|i| format!("pub fn big_helper_{i:03}() -> usize {{ {i} }}\n"))
            .collect();
        fs::write(tmp.path().join("big.rs"), &big).unwrap();
        fs::write(tmp.path().join("small1.rs"), "fn s1() {}\n").unwrap();
        fs::write(tmp.path().join("small2.rs"), "fn s2() {}\n").unwrap();

        let max_out = 900;
        let ctx = test_ctx(&tmp, max_out);
        let args: ReadFileArgs = serde_json::from_value(json!({
            "files": ["big.rs", "small1.rs", "small2.rs"]
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).unwrap();
        assert!(
            out.len() <= max_out,
            "multi-file output ({}) exceeded budget ({max_out}):\n{out}",
            out.len()
        );
        assert!(out.contains("=== small1.rs ===\nfn s1() {}"));
        assert!(out.contains("=== small2.rs ===\nfn s2() {}"));
        assert!(out.contains("pub fn big_helper_001()"));
        assert!(
            out.contains("output capped at line boundary; pass start_line="),
            "expected pagination footer for big.rs:\n{out}"
        );
    }

    #[test]
    fn multi_file_tiny_budget_skips_overflow_files_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let big: String = (1..=40)
            .map(|i| format!("let line_{i:02} = \"payload\";\n"))
            .collect();
        for name in ["f1.rs", "f2.rs", "f3.rs", "f4.rs"] {
            fs::write(tmp.path().join(name), &big).unwrap();
        }

        let ctx = test_ctx(&tmp, 360);
        let args: ReadFileArgs = serde_json::from_value(json!({
            "files": ["f1.rs", "f2.rs", "f3.rs", "f4.rs"]
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).unwrap();
        assert!(out.contains("=== f1.rs ==="), "{out}");
        assert!(
            out.contains("[Skipped: output budget exhausted"),
            "expected later files to be cleanly skipped:\n{out}"
        );
    }

    #[test]
    fn header_label_formats_single_pair_triple_and_overflow() {
        assert_eq!(
            Tool::header_label(&json!({ "file_path": "src/main.rs" })),
            Some("src/main.rs".into())
        );
        assert_eq!(
            Tool::header_label(&json!({ "files": [{ "file_path": "src/main.rs" }] })),
            Some("src/main.rs".into())
        );
        assert_eq!(
            Tool::header_label(&json!({ "files": ["a.rs", "b.rs"] })),
            Some("a.rs, b.rs".into())
        );
        assert_eq!(
            Tool::header_label(&json!({ "files": ["a.rs", "b.rs", "c.rs"] })),
            Some("a.rs, b.rs, c.rs".into())
        );
        assert_eq!(
            Tool::header_label(&json!({ "files": ["a.rs", "b.rs", "c.rs", "d.rs", "e.rs"] })),
            Some("a.rs, b.rs (+3 more)".into())
        );
    }

    #[test]
    fn format_result_renders_single_fence_and_multi_file_language_fences() {
        let single_args = json!({ "file_path": "src/a.rs" });
        let single = Tool::format_result(&single_args, "fn a() {}", false);
        assert_eq!(single, "```rs\nfn a() {}\n```");

        let multi_args = json!({
            "files": [
                { "file_path": "src/a.rs", "start_line": 1, "end_line": 2 },
                { "file_path": "Cargo.toml" },
                { "file_path": "missing.rs" }
            ]
        });
        let raw = concat!(
            "=== src/a.rs (lines 1..2) ===\n",
            "   1: fn a() {}\n\n",
            "=== Cargo.toml ===\n",
            "[package]\n",
            "name = \"demo\"\n\n",
            "=== missing.rs ===\n",
            "Error: Target path does not exist: 'missing.rs'"
        );
        let formatted = Tool::format_result(&multi_args, raw, false);
        assert!(formatted.contains("**src/a.rs (lines 1..2)**\n```rs\n   1: fn a() {}\n```"));
        assert!(formatted.contains("**Cargo.toml**\n```toml\n[package]\nname = \"demo\"\n```"));
        assert!(formatted.contains("**missing.rs**\nError: Target path does not exist"));
        assert!(!formatted.contains("```\nError:"));

        // Error results pass through verbatim
        assert_eq!(
            Tool::format_result(&multi_args, "Error: boom", true),
            "Error: boom"
        );
    }

    #[test]
    fn format_approval_lists_multi_file_requests_with_ranges() {
        let args = json!({
            "files": [
                { "file_path": "src/a.rs", "start_line": 1, "end_line": 25 },
                { "file_path": "src/b.rs" }
            ]
        });
        let mut out = String::new();
        Tool::format_approval(
            &mut out,
            &args,
            args.as_object().unwrap(),
            &Config::default(),
            None,
        );
        assert!(out.contains("files (2):"), "{out}");
        assert!(out.contains("- src/a.rs (lines 1..25)"), "{out}");
        assert!(out.contains("- src/b.rs"), "{out}");
    }
}
