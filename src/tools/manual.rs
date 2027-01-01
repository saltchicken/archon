//! Manual tool invocation parsing & schema metadata: converts `:tool args` (or
//! `::tool args` for +CTX) user input into a `ToolCall` with positional argument
//! mapping, and exposes cached [`ToolArgSpec`] definitions derived from each
//! tool's JSON Schema for interactive completion and parameter help.

use super::{
    ALL_TOOL_NAMES, LOAD_TOOLS_NAME, ToolCall, ToolFunction, apply_positional_manual_arg,
    canonical_tool_name, format_call_summary, tool_default_action, tool_schema_by_name,
    tool_subactions,
};
use anyhow::{Context, bail};
use serde_json::{Map, Value};
use std::{
    collections::{HashMap, HashSet},
    sync::OnceLock,
};

/// Structured metadata for a single tool parameter, extracted from its JSON Schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolArgSpec {
    pub name: String,
    pub arg_type: String,
    pub required: bool,
    pub choices: Vec<String>,
    pub description: String,
    pub is_path: bool,
}

impl ToolArgSpec {
    /// Formats a compact signature token (e.g. `action=<query|get|...>` or `[limit=<int>]`).
    pub fn usage_token(&self) -> String {
        let rhs = if !self.choices.is_empty() {
            if self.choices.len() <= 4 {
                self.choices.join("|")
            } else {
                format!(
                    "{}|…",
                    self.choices
                        .iter()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("|")
                )
            }
        } else {
            format!("<{}>", self.arg_type)
        };
        if self.required {
            format!("{}={rhs}", self.name)
        } else {
            format!("[{}={rhs}]", self.name)
        }
    }
}

fn first_sentence(raw: &str, max_chars: usize) -> String {
    let cleaned = raw
        .replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let slice = trimmed.find(". ").map_or(trimmed, |idx| &trimmed[..=idx]);
    let count = slice.chars().count();
    if count <= max_chars {
        slice.to_string()
    } else {
        let truncated: String = slice.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", truncated.trim_end())
    }
}

fn resolve_schema_ref<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    let Some(ref_str) = schema.get("$ref").and_then(Value::as_str) else {
        return schema;
    };
    let Some(name) = ref_str
        .strip_prefix("#/definitions/")
        .or_else(|| ref_str.strip_prefix("#/$defs/"))
    else {
        return schema;
    };
    root.get("definitions")
        .and_then(|d| d.get(name))
        .or_else(|| root.get("$defs").and_then(|d| d.get(name)))
        .unwrap_or(schema)
}

fn unwrap_nullable_schema<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    let resolved = resolve_schema_ref(root, schema);
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = resolved.get(key).and_then(Value::as_array) {
            let non_null: Vec<&Value> = arr
                .iter()
                .map(|v| resolve_schema_ref(root, v))
                .filter(|v| v.get("type").and_then(Value::as_str) != Some("null"))
                .collect();
            if non_null.len() == 1 {
                return non_null[0];
            }
        }
    }
    resolved
}

fn extract_schema_choices(root: &Value, schema: &Value) -> Vec<String> {
    let resolved = unwrap_nullable_schema(root, schema);
    let mut choices = Vec::new();
    if let Some(arr) = resolved.get("enum").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                choices.push(s.to_string());
            }
        }
    } else if let Some(arr) = resolved.get("oneOf").and_then(Value::as_array) {
        for branch in arr {
            let b = resolve_schema_ref(root, branch);
            if let Some(s) = b.get("const").and_then(Value::as_str) {
                choices.push(s.to_string());
            } else if let Some(enums) = b.get("enum").and_then(Value::as_array) {
                for v in enums {
                    if let Some(s) = v.as_str() {
                        choices.push(s.to_string());
                    }
                }
            }
        }
    }
    choices
}

fn extract_schema_type(root: &Value, schema: &Value) -> String {
    let resolved = unwrap_nullable_schema(root, schema);
    if let Some(t) = resolved.get("type").and_then(Value::as_str) {
        return match t {
            "integer" => "int".to_string(),
            "boolean" => "bool".to_string(),
            other => other.to_string(),
        };
    }
    if let Some(arr) = resolved.get("type").and_then(Value::as_array) {
        for item in arr {
            if let Some(t) = item.as_str()
                && t != "null"
            {
                return match t {
                    "integer" => "int".to_string(),
                    "boolean" => "bool".to_string(),
                    other => other.to_string(),
                };
            }
        }
    }
    "value".to_string()
}

fn looks_like_path_arg(name: &str, arg_type: &str) -> bool {
    if arg_type != "string" {
        return false;
    }
    matches!(
        name,
        "path"
            | "file_path"
            | "dir"
            | "directory"
            | "target_path"
            | "source"
            | "dest"
            | "output"
            | "output_path"
            | "input"
            | "image"
            | "video"
            | "audio"
            | "abc_file"
    ) || name.ends_with("_path")
        || name.ends_with("_file")
        || name.ends_with("_dir")
}

fn parse_tool_arg_specs(tool_name: &str) -> Vec<ToolArgSpec> {
    let Some(schema) = tool_schema_by_name(tool_name) else {
        return Vec::new();
    };
    let Some(params) = schema.get("function").and_then(|f| f.get("parameters")) else {
        return Vec::new();
    };
    let Some(props) = params.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    let required_set: HashSet<&str> = params
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let subactions = tool_subactions(tool_name);

    let mut specs: Vec<ToolArgSpec> = props
        .iter()
        .map(|(name, prop_schema)| {
            let mut choices = extract_schema_choices(params, prop_schema);
            if name == "action" && choices.is_empty() && !subactions.is_empty() {
                choices = subactions.iter().map(|&s| s.to_string()).collect();
            }
            let arg_type = if !choices.is_empty() {
                "enum".to_string()
            } else {
                extract_schema_type(params, prop_schema)
            };
            let description = prop_schema
                .get("description")
                .and_then(Value::as_str)
                .or_else(|| {
                    unwrap_nullable_schema(params, prop_schema)
                        .get("description")
                        .and_then(Value::as_str)
                })
                .map(|d| first_sentence(d, 76))
                .unwrap_or_default();
            let is_path = looks_like_path_arg(name, &arg_type);
            ToolArgSpec {
                name: name.clone(),
                arg_type,
                required: required_set.contains(name.as_str()),
                choices,
                description,
                is_path,
            }
        })
        .collect();

    specs.sort_by(|a, b| {
        let rank = |s: &ToolArgSpec| -> u8 {
            if s.name == "action" {
                0
            } else if s.required {
                1
            } else {
                2
            }
        };
        rank(a).cmp(&rank(b)).then_with(|| a.name.cmp(&b.name))
    });
    specs
}

/// Returns cached structured argument specs for a tool (derived from its JSON Schema).
pub fn tool_arg_specs(tool_name: &str) -> &'static [ToolArgSpec] {
    static CACHE: OnceLock<HashMap<&'static str, Vec<ToolArgSpec>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| {
        let mut m = HashMap::new();
        for &name in std::iter::once(&LOAD_TOOLS_NAME).chain(ALL_TOOL_NAMES.iter()) {
            m.insert(name, parse_tool_arg_specs(name));
        }
        m
    });
    let Some(canonical) = canonical_tool_name(tool_name) else {
        return &[];
    };
    map.get(canonical).map_or(&[], Vec::as_slice)
}

fn parse_manual_arg_value(raw: &str) -> Value {
    match raw {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        "null" => Value::Null,
        _ => {
            if let Ok(n) = raw.parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(n) = raw.parse::<u64>() {
                Value::Number(n.into())
            } else if let Ok(f) = raw.parse::<f64>()
                && let Some(num) = serde_json::Number::from_f64(f)
            {
                Value::Number(num)
            } else if (raw.starts_with('[') && raw.ends_with(']'))
                || (raw.starts_with('{') && raw.ends_with('}'))
            {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

pub fn parse_manual_tool_call(raw_after_slash: &str) -> Result<(ToolCall, String), anyhow::Error> {
    let trimmed = raw_after_slash.trim();
    if trimmed.is_empty() {
        bail!("Manual tool invocation cannot be empty");
    }

    let (tool_token, args_str) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };

    let (raw_name, colon_action) = match tool_token.split_once(':') {
        Some((n, a)) => (
            n.trim(),
            Some(a.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase),
        ),
        None => (tool_token.trim(), None),
    };

    let Some(tool_name) = canonical_tool_name(raw_name) else {
        bail!(
            "Unknown tool '{}'. Available tools: {}",
            raw_name,
            ALL_TOOL_NAMES.join(", ")
        );
    };

    let mut map = if args_str.starts_with('{') {
        serde_json::from_str::<Map<String, Value>>(args_str)
            .with_context(|| format!("Invalid JSON arguments for :{tool_name}"))?
    } else {
        let mut m = Map::new();
        if let Some(ref act) = colon_action {
            m.insert("action".into(), Value::String(act.clone()));
        }
        if !args_str.is_empty() {
            let tokens = shlex::split(args_str)
                .ok_or_else(|| anyhow::anyhow!("Unmatched quotes in arguments for :{tool_name}"))?;
            for token in tokens {
                if let Some((k, v)) = token.split_once('=')
                    && !k.is_empty()
                    && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    m.insert(k.to_string(), parse_manual_arg_value(v));
                } else {
                    apply_positional_manual_arg(tool_name, &token, &mut m);
                }
            }
        }
        m
    };

    if let Some(act) = colon_action {
        map.entry("action".to_string())
            .or_insert_with(|| Value::String(act));
    }

    if !map.contains_key("action")
        && let Some(act) = tool_default_action(tool_name)
    {
        map.insert("action".into(), Value::String(act.into()));
    }

    let call = ToolCall {
        function: ToolFunction {
            name: tool_name.to_string(),
            arguments: Value::Object(map),
        },
        thought_signature: None,
    };
    let summary = format_call_summary(&call);
    Ok((call, summary))
}

fn is_safe_unquoted_manual_value(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '_' | '-' | '.' | '/' | ':' | '@' | '+' | ',' | '#')
        })
}

fn format_manual_string_value(s: &str) -> String {
    if is_safe_unquoted_manual_value(s) {
        s.to_string()
    } else {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                _ => out.push(ch),
            }
        }
        out.push('"');
        out
    }
}

fn is_flat_action_suffix(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
}

fn try_format_flat_manual_call(tool_name: &str, map: &Map<String, Value>) -> Option<String> {
    if map.is_empty() {
        return Some(format!(":{tool_name}"));
    }

    let folded_action = map
        .get("action")
        .and_then(Value::as_str)
        .filter(|s| is_flat_action_suffix(s));

    let specs = tool_arg_specs(tool_name);
    let required_pos = |key: &str| -> Option<usize> {
        specs
            .iter()
            .position(|spec| spec.required && spec.name == key)
    };

    let mut keys: Vec<&String> = map
        .keys()
        .filter(|k| !(folded_action.is_some() && k.as_str() == "action"))
        .collect();
    keys.sort_by(|a, b| {
        let rank = |k: &str| -> (u8, usize) {
            if k == "prompt" {
                (0, 0)
            } else if let Some(pos) = required_pos(k) {
                (1, pos)
            } else {
                (2, 0)
            }
        };
        rank(a.as_str())
            .cmp(&rank(b.as_str()))
            .then_with(|| a.as_str().cmp(b.as_str()))
    });

    let mut tokens = Vec::with_capacity(keys.len());
    for key in keys {
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return None;
        }
        let val = map.get(key)?;
        let formatted_val = match val {
            Value::Bool(b) => {
                if *b {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
            Value::Null => "null".to_string(),
            Value::Number(n) => {
                let s = n.to_string();
                if parse_manual_arg_value(&s) != *val {
                    return None;
                }
                s
            }
            Value::String(s) => {
                if s.chars().any(|c| matches!(c, '\n' | '\r' | '\0')) {
                    return None;
                }
                if parse_manual_arg_value(s) != *val {
                    return None;
                }
                format_manual_string_value(s)
            }
            Value::Array(_) | Value::Object(_) => return None,
        };
        tokens.push(format!("{key}={formatted_val}"));
    }

    let head = match folded_action {
        Some(act) => format!(":{tool_name}:{act}"),
        None => format!(":{tool_name}"),
    };
    if tokens.is_empty() {
        Some(head)
    } else {
        Some(format!("{head} {}", tokens.join(" ")))
    }
}

/// Formats a [`ToolCall`] into a repeatable manual `:tool ...` prompt command.
///
/// Uses human-editable `:tool:action key=value ...` syntax when all arguments
/// are flat single-line scalars that round-trip losslessly through
/// [`parse_manual_tool_call`], and falls back to compact single-line JSON
/// (`:tool {...}`) for nested objects/arrays, multiline strings, or strings
/// whose unquoted text would be re-parsed as a non-string scalar.
#[must_use]
pub fn format_manual_tool_call(call: &ToolCall) -> String {
    let tool_name = canonical_tool_name(&call.function.name).unwrap_or(call.function.name.as_str());

    if let Some(map) = call.function.arguments.as_object()
        && let Some(flat) = try_format_flat_manual_call(tool_name, map)
    {
        return flat;
    }

    let json = serde_json::to_string(&call.function.arguments).unwrap_or_else(|_| "{}".into());
    format!(":{tool_name} {json}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn parsed_action(raw: &str) -> Option<String> {
        let (call, _) = parse_manual_tool_call(raw).expect("manual invocation should parse");
        call.function
            .arguments
            .get("action")
            .and_then(Value::as_str)
            .map(str::to_owned)
    }

    #[test]
    fn manual_browser_defaults_to_open_and_accepts_explicit_open() {
        assert_eq!(parsed_action("browser"), Some("open".into()));
        assert_eq!(parsed_action("browser open"), Some("open".into()));
        assert_eq!(parsed_action("browser:open"), Some("open".into()));
    }

    #[test]
    fn manual_browser_positional_actions_map_to_action_key() {
        for action in [
            "goto",
            "read",
            "click",
            "type",
            "paste",
            "eval",
            "extract",
            "find",
            "screenshot",
            "snapshot",
            "status",
            "close",
            "quit",
        ] {
            assert_eq!(
                parsed_action(&format!("browser {action}")),
                Some(action.to_string()),
                "positional token '{action}' should map to action"
            );
        }
    }

    #[test]
    fn manual_browser_positional_extract_keeps_selector() {
        let (call, _) = parse_manual_tool_call("browser extract selector=#main")
            .expect("manual invocation should parse");
        assert_eq!(
            call.function
                .arguments
                .get("action")
                .and_then(Value::as_str),
            Some("extract")
        );
        assert_eq!(
            call.function
                .arguments
                .get("selector")
                .and_then(Value::as_str),
            Some("#main")
        );
    }

    #[test]
    fn manual_browser_positional_paste_maps_selector_text_source() {
        let (call, _) = parse_manual_tool_call("browser paste '#inp' hello clipboard")
            .expect("manual invocation should parse");
        assert_eq!(
            call.function
                .arguments
                .get("action")
                .and_then(Value::as_str),
            Some("paste")
        );
        assert_eq!(
            call.function
                .arguments
                .get("selector")
                .and_then(Value::as_str),
            Some("#inp")
        );
        assert_eq!(
            call.function.arguments.get("text").and_then(Value::as_str),
            Some("hello")
        );
        assert_eq!(
            call.function
                .arguments
                .get("source")
                .and_then(Value::as_str),
            Some("clipboard")
        );
    }

    #[test]
    fn manual_browser_colon_action_still_works() {
        assert_eq!(parsed_action("browser:snapshot"), Some("snapshot".into()));
    }

    #[test]
    fn manual_load_tools_positional_args_collect_into_names_array() {
        let (call, _) =
            parse_manual_tool_call("load_tools git @web").expect("manual invocation should parse");
        assert_eq!(call.function.name, "load_tools");
        assert_eq!(
            call.function.arguments,
            serde_json::json!({ "names": ["git", "@web"] })
        );
    }

    #[test]
    fn manual_repo_map_tree_and_actions() {
        assert_eq!(parsed_action("repo_map tree"), Some("tree".into()));
        assert_eq!(parsed_action("repo_map:tree"), Some("tree".into()));

        let (call, _) =
            parse_manual_tool_call("repo_map tree src").expect("manual invocation should parse");
        assert_eq!(
            call.function
                .arguments
                .get("action")
                .and_then(Value::as_str),
            Some("tree")
        );
        assert_eq!(
            call.function
                .arguments
                .get("target_path")
                .and_then(Value::as_str),
            Some("src")
        );

        let (colon_call, _) =
            parse_manual_tool_call("repo_map:tree src").expect("manual invocation should parse");
        assert_eq!(
            colon_call
                .function
                .arguments
                .get("action")
                .and_then(Value::as_str),
            Some("tree")
        );
        assert_eq!(
            colon_call
                .function
                .arguments
                .get("target_path")
                .and_then(Value::as_str),
            Some("src")
        );
    }

    #[test]
    fn manual_read_file_single_ranged_and_multi_file_positional_args() {
        let (single, _) = parse_manual_tool_call("read_file src/a.rs 10 20").expect("should parse");
        assert_eq!(
            single.function.arguments,
            serde_json::json!({
                "files": [
                    { "file_path": "src/a.rs", "start_line": 10, "end_line": 20 }
                ]
            })
        );

        let (multi, _) =
            parse_manual_tool_call("read_file src/a.rs src/b.rs src/c.rs").expect("should parse");
        assert_eq!(
            multi.function.arguments,
            serde_json::json!({
                "files": [
                    { "file_path": "src/a.rs" },
                    { "file_path": "src/b.rs" },
                    { "file_path": "src/c.rs" }
                ]
            })
        );

        let (multi_ranged, _) =
            parse_manual_tool_call("read_file src/a.rs 1 10 src/b.rs 5 15").expect("should parse");
        assert_eq!(
            multi_ranged.function.arguments,
            serde_json::json!({
                "files": [
                    { "file_path": "src/a.rs", "start_line": 1, "end_line": 10 },
                    { "file_path": "src/b.rs", "start_line": 5, "end_line": 15 }
                ]
            })
        );
    }

    fn make_call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            function: ToolFunction {
                name: name.to_string(),
                arguments,
            },
            thought_signature: None,
        }
    }

    fn assert_manual_roundtrip(call: &ToolCall) -> String {
        let formatted = format_manual_tool_call(call);
        assert!(
            !formatted.contains('\n'),
            "formatted command must be single-line: {formatted}"
        );
        let body = formatted
            .strip_prefix(':')
            .expect("formatted command must start with ':'");
        let (parsed, _) = parse_manual_tool_call(body)
            .unwrap_or_else(|e| panic!("failed to re-parse `{formatted}`: {e}"));
        assert_eq!(parsed.function.name, call.function.name);
        assert_eq!(
            parsed.function.arguments, call.function.arguments,
            "round-trip mismatch for `{formatted}`"
        );
        formatted
    }

    #[test]
    fn format_manual_tool_call_uses_readable_flat_syntax_for_scalar_args() {
        let call = make_call(
            "image_gen",
            serde_json::json!({
                "action": "txt2img",
                "prompt": "cyberpunk cat in neon rain",
                "preset": "krea2",
                "aspect_ratio": "16:9",
                "steps": 20,
                "cfg": 3.5,
                "width": 1024
            }),
        );
        let formatted = assert_manual_roundtrip(&call);
        assert_eq!(
            formatted,
            ":image_gen:txt2img prompt=\"cyberpunk cat in neon rain\" aspect_ratio=16:9 cfg=3.5 preset=krea2 steps=20 width=1024"
        );
    }

    #[test]
    fn format_manual_tool_call_quotes_special_chars_and_roundtrips() {
        let call = make_call(
            "image_gen",
            serde_json::json!({
                "action": "edit",
                "image": "i#1",
                "prompt": "say \"hello\" with \\slash, 'single', $var and `tick`",
                "negative_prompt": ""
            }),
        );
        let formatted = assert_manual_roundtrip(&call);
        assert!(formatted.starts_with(":image_gen:edit prompt="));
        assert!(formatted.contains("image=i#1"));
        assert!(formatted.contains("negative_prompt=\"\""));
    }

    #[test]
    fn format_manual_tool_call_falls_back_to_json_for_nested_multiline_or_ambiguous_strings() {
        // Nested array/object (e.g. read_file files array)
        let nested = make_call(
            "read_file",
            serde_json::json!({
                "files": [{ "file_path": "src/main.rs", "start_line": 1, "end_line": 20 }]
            }),
        );
        let nested_fmt = assert_manual_roundtrip(&nested);
        assert!(nested_fmt.starts_with(":read_file {"));

        // Multiline string
        let multiline = make_call(
            "image_gen",
            serde_json::json!({
                "action": "txt2img",
                "prompt": "line one\nline two"
            }),
        );
        let multi_fmt = assert_manual_roundtrip(&multiline);
        assert!(multi_fmt.starts_with(":image_gen {"));

        // String whose text looks like a number / bool / JSON
        let ambiguous = make_call(
            "search",
            serde_json::json!({
                "pattern": "12345"
            }),
        );
        let ambig_fmt = assert_manual_roundtrip(&ambiguous);
        assert!(ambig_fmt.starts_with(":search {"));
    }

    #[test]
    fn format_manual_tool_call_handles_empty_args_and_action_only() {
        let action_only = make_call("plan", serde_json::json!({ "action": "list" }));
        assert_eq!(assert_manual_roundtrip(&action_only), ":plan:list");

        let empty = make_call("memory", serde_json::json!({}));
        assert_eq!(format_manual_tool_call(&empty), ":memory");
    }
}
