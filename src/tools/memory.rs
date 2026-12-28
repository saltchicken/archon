use super::{BlockingTool, ToolContext, ToolMeta, executor::approval, parse_args};
use crate::config::{
    Config, Memory, clean_memory_item, format_tilde_path, global_memory_path, load_memory_file,
    save_memory_file,
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::Path;

pub struct Tool;

#[derive(Deserialize, JsonSchema, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryAction {
    /// List all persistent memory items and enabled status.
    List,
    /// Read persistent memory items (alias for `list`).
    #[serde(alias = "get")]
    Read,
    /// Add a new persistent fact or note to memory.
    Add,
    /// Remove a persistent fact by 1-based index or substring match.
    #[serde(alias = "delete", alias = "rm")]
    Remove,
    /// Replace all persistent memory items.
    Set,
    /// Clear all persistent memory items.
    Clear,
    /// Enable persistent memory injection into the system prompt.
    Enable,
    /// Disable persistent memory injection into the system prompt.
    Disable,
}

#[derive(Deserialize, JsonSchema)]
pub struct MemoryArgs {
    /// The memory operation to perform.
    pub action: MemoryAction,
    /// Fact text to add (for `add`), or query/1-based index to remove (for `remove`), or newline-separated facts (for `set`).
    #[serde(default, alias = "fact", alias = "text", alias = "content")]
    pub item: String,
    /// Optional list of facts for `add` or `set`.
    #[serde(default, alias = "facts", alias = "entries")]
    pub items: Vec<String>,
}

fn collect_input_items(args: &MemoryArgs) -> Vec<String> {
    let mut raw = Vec::new();
    if !args.item.trim().is_empty() {
        raw.push(args.item.clone());
    }
    raw.extend(args.items.iter().cloned());
    Memory::new(raw, true).items
}

fn preview_mutation_at(
    args: &MemoryArgs,
    mem_path: &Path,
) -> Result<(String, String, String, Memory)> {
    let display = format_tilde_path(mem_path);
    let (original, mut mem) = load_memory_file(mem_path)?;

    match args.action {
        MemoryAction::List | MemoryAction::Read => {
            bail!("Read-only action does not mutate memory");
        }
        MemoryAction::Add => {
            let incoming = collect_input_items(args);
            if incoming.is_empty() {
                bail!("'item' or 'items' is required for memory:add");
            }
            let mut combined = mem.items;
            combined.extend(incoming);
            mem = Memory::new(combined, mem.enabled);
        }
        MemoryAction::Remove => {
            let target = clean_memory_item(&args.item);
            if target.is_empty() {
                bail!("'item' (1-based index or text match) is required for memory:remove");
            }
            if let Ok(idx) = target.parse::<usize>() {
                if idx == 0 || idx > mem.items.len() {
                    bail!("Index {idx} is out of range (1..={})", mem.items.len());
                }
                mem.items.remove(idx - 1);
            } else {
                let q = target.to_ascii_lowercase();
                let before = mem.items.len();
                mem.items
                    .retain(|existing| !existing.to_ascii_lowercase().contains(&q));
                if mem.items.len() == before {
                    bail!("No memory item matched '{target}'");
                }
            }
        }
        MemoryAction::Set => {
            let incoming = collect_input_items(args);
            mem = Memory::new(incoming, mem.enabled);
        }
        MemoryAction::Clear => {
            mem.items.clear();
        }
        MemoryAction::Enable => {
            mem.enabled = true;
        }
        MemoryAction::Disable => {
            mem.enabled = false;
        }
    }

    let updated = mem.to_markdown_file();
    Ok((display, original, updated, mem))
}

fn execute_at(args: &MemoryArgs, mem_path: &Path) -> Result<String> {
    match args.action {
        MemoryAction::List | MemoryAction::Read => {
            let display = format_tilde_path(mem_path);
            let (_, mem) = load_memory_file(mem_path)?;
            let status_str = if mem.enabled { "ENABLED" } else { "DISABLED" };

            let mut out = format!("Memory ({display}) [{status_str}]:\n");
            if mem.items.is_empty() {
                out.push_str("  (empty)\n");
            } else {
                for (i, item) in mem.items.iter().enumerate() {
                    out.push_str(&format!("  {}. {item}\n", i + 1));
                }
            }
            Ok(out.trim_end().to_string())
        }
        _ => {
            let (display, _, _, mem) = preview_mutation_at(args, mem_path)?;
            save_memory_file(mem_path, &mem)?;
            Ok(format!(
                "Updated {display} (enabled: {}, items: {}).",
                mem.enabled,
                mem.items.len()
            ))
        }
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "memory";
    const DESCRIPTION: &'static str = "Reads or updates persistent user memory (`MEMORY.md`) that is automatically injected into the system prompt across sessions.";
    const SUBACTIONS: &'static [&'static str] = &[
        "list", "read", "add", "remove", "set", "clear", "enable", "disable",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "<list|read|add|remove|set|clear|enable|disable> [item]";
    const SHORT_SUMMARY: &'static str = "Read or update persistent user memory.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = MemoryArgs;

    fn positional_keys(
        _token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") {
            &["action"]
        } else {
            &["item"]
        }
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        if !map.contains_key("action") {
            map.insert(
                "action".into(),
                serde_json::Value::String(token.to_ascii_lowercase()),
            );
            return;
        }
        match map.get_mut("item") {
            Some(serde_json::Value::String(existing)) if !existing.is_empty() => {
                existing.push(' ');
                existing.push_str(token);
            }
            _ => {
                map.insert("item".into(), serde_json::Value::String(token.to_string()));
            }
        }
    }

    fn format_approval(
        out: &mut String,
        args: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        _config: &Config,
        _active_skill: Option<&str>,
    ) {
        approval::append_filtered_kvs(out, obj, &[]);

        if let Ok(parsed) = parse_args::<MemoryArgs>(args, Self::NAME)
            && !matches!(parsed.action, MemoryAction::List | MemoryAction::Read)
        {
            let mem_path = global_memory_path();
            approval::append_diff_result(
                out,
                preview_mutation_at(&parsed, &mem_path).map(|(d, o, u, _)| (d, o, u, None)),
            );
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, _ctx: &ToolContext) -> Result<String> {
        let mem_path = global_memory_path();
        execute_at(&args, &mem_path)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn run(action: MemoryAction, item: &str, items: Vec<&str>, mem_path: &Path) -> Result<String> {
        execute_at(
            &MemoryArgs {
                action,
                item: item.into(),
                items: items.into_iter().map(String::from).collect(),
            },
            mem_path,
        )
    }

    #[test]
    fn memory_tool_crud_persists_in_memory_md() {
        let tmp = tempfile::tempdir().unwrap();
        let mem_path = tmp.path().join("MEMORY.md");

        run(
            MemoryAction::Add,
            "Uses Cargo workspace",
            vec!["Runs on Linux"],
            &mem_path,
        )
        .unwrap();
        let (_, mem) = load_memory_file(&mem_path).unwrap();
        assert!(mem.enabled);
        assert_eq!(mem.items, vec!["Uses Cargo workspace", "Runs on Linux"]);

        run(MemoryAction::Remove, "1", vec![], &mem_path).unwrap();
        let (_, mem) = load_memory_file(&mem_path).unwrap();
        assert_eq!(mem.items, vec!["Runs on Linux"]);

        run(MemoryAction::Disable, "", vec![], &mem_path).unwrap();
        let (_, mem) = load_memory_file(&mem_path).unwrap();
        assert!(!mem.enabled);
        assert_eq!(mem.items, vec!["Runs on Linux"]);

        run(MemoryAction::Set, "Single fact", vec![], &mem_path).unwrap();
        let (_, mem) = load_memory_file(&mem_path).unwrap();
        assert!(!mem.enabled);
        assert_eq!(mem.items, vec!["Single fact"]);

        run(MemoryAction::Enable, "", vec![], &mem_path).unwrap();
        run(MemoryAction::Clear, "", vec![], &mem_path).unwrap();
        let (_, mem) = load_memory_file(&mem_path).unwrap();
        assert!(mem.enabled);
        assert!(mem.items.is_empty());
    }

    #[test]
    fn positional_manual_invocations_normalize_action_and_join_words() {
        let parse = |raw: &str| -> MemoryArgs {
            let (call, _) = crate::tools::parse_manual_tool_call(raw)
                .unwrap_or_else(|e| panic!("failed to parse `{raw}`: {e}"));
            assert_eq!(call.function.name, "memory");
            serde_json::from_value(call.function.arguments)
                .unwrap_or_else(|e| panic!("failed to deserialize `{raw}`: {e}"))
        };

        let listed = parse("memory LIST");
        assert!(listed.action == MemoryAction::List);

        let removed = parse("memory remove Uses Cargo workspace");
        assert!(removed.action == MemoryAction::Remove);
        assert_eq!(removed.item, "Uses Cargo workspace");

        let set_args = parse("memory:set Always use Rust");
        assert!(set_args.action == MemoryAction::Set);
        assert_eq!(set_args.item, "Always use Rust");
    }
}
