//! Persistent global memory (`~/.config/archon/MEMORY.md`) storage and formatting.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Memory {
    pub enabled: bool,
    pub items: Vec<String>,
}

impl Default for Memory {
    fn default() -> Self {
        Self::empty()
    }
}

pub fn clean_memory_item(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') {
        return "";
    }
    let unbulleted = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))
        .map_or(trimmed, str::trim);
    if unbulleted.starts_with('#') {
        return "";
    }
    unbulleted
}

impl Memory {
    pub fn empty() -> Self {
        Self {
            enabled: true,
            items: Vec::new(),
        }
    }

    pub fn new(raw_items: Vec<String>, enabled: bool) -> Self {
        let mut items: Vec<String> = Vec::new();
        for raw in raw_items {
            for line in raw.lines().map(clean_memory_item) {
                if !line.is_empty()
                    && !items
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(line))
                {
                    items.push(line.to_string());
                }
            }
        }
        Self { enabled, items }
    }

    pub fn count(&self) -> usize {
        self.items.len()
    }

    pub fn to_editor_text(&self) -> String {
        self.items.join("\n")
    }

    pub fn from_editor_text(raw: &str, enabled: bool) -> Self {
        Self::new(vec![raw.to_string()], enabled)
    }

    pub fn from_markdown(raw: &str) -> Self {
        let (fm_opt, body) = crate::skills::split_toml_frontmatter(raw);
        let enabled = fm_opt
            .and_then(|fm| toml::from_str::<toml::Table>(fm).ok())
            .and_then(|t| t.get("enabled")?.as_bool())
            .unwrap_or(true);
        Self::new(vec![body.to_string()], enabled)
    }

    pub fn to_markdown_file(&self) -> String {
        let mut out = if self.enabled {
            String::new()
        } else {
            String::from("+++\nenabled = false\n+++\n\n")
        };
        for item in &self.items {
            out.push_str("- ");
            out.push_str(item);
            out.push('\n');
        }
        out
    }

    /// Formats the `<memory>` system-prompt block. When `include_date` is `true`,
    /// a "Current date" line is prepended; when `false`, only the memory items are
    /// rendered. Splitting the date out from the clock is a seam: production calls
    /// [`Memory::format_for_prompt`] (which supplies `Local::now()`), while tests can
    /// pin the date so the composed system prompt — and therefore the KV-cache
    /// prefix — is deterministic instead of silently changing at midnight.
    pub fn format_for_prompt_with_date(&self, today: &str, include_date: bool) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let mut bullets = Vec::new();
        if include_date {
            bullets.push(format!("- Current date: {today}"));
        }
        bullets.extend(self.items.iter().map(|s| format!("- {s}")));
        if bullets.is_empty() {
            return None;
        }
        Some(format!(
            "<memory>\nPersistent user context and environment facts (always apply):\n{}\n</memory>",
            bullets.join("\n")
        ))
    }

    /// Formats the `<memory>` block using the real current date.
    pub fn format_for_prompt(&self, include_date: bool) -> Option<String> {
        let today = chrono::Local::now().format("%A, %B %-d, %Y").to_string();
        self.format_for_prompt_with_date(&today, include_date)
    }
}

pub fn archon_config_root() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".config"))
        .join("archon")
}

pub fn global_memory_path() -> PathBuf {
    archon_config_root().join("MEMORY.md")
}

pub fn load_memory_file(mem_path: &Path) -> Result<(String, Memory)> {
    if !mem_path.exists() {
        return Ok((String::new(), Memory::default()));
    }

    let raw = fs::read_to_string(mem_path)
        .with_context(|| format!("Failed to read {}", mem_path.display()))?;
    let mem = Memory::from_markdown(&raw);
    Ok((raw, mem))
}

pub fn save_memory_file(mem_path: &Path, mem: &Memory) -> Result<String> {
    if let Some(parent) = mem_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }

    let rendered = mem.to_markdown_file();
    crate::tools::executor::utils::fs::atomic_write_file(mem_path, &rendered)
        .with_context(|| format!("Failed to write {}", mem_path.display()))?;
    Ok(rendered)
}

pub fn load_memory() -> Memory {
    let path = global_memory_path();
    load_memory_file(&path)
        .map(|(_, m)| m)
        .unwrap_or_else(|_| Memory::default())
}

pub fn save_memory(mem: &Memory) -> Result<()> {
    save_memory_file(&global_memory_path(), mem).map(|_| ())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn memory_file_roundtrip_and_disabled_state() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("MEMORY.md");

        let (_, initial) = load_memory_file(&path).unwrap();
        assert_eq!(initial, Memory::empty());

        let mem = Memory::new(
            vec!["Fact one".into(), "Fact two".into(), "fact one".into()],
            true,
        );
        save_memory_file(&path, &mem).unwrap();
        let (_, loaded) = load_memory_file(&path).unwrap();
        assert!(loaded.enabled);
        assert_eq!(loaded.items, vec!["Fact one", "Fact two"]);

        let disabled = Memory::new(vec!["Still kept".into()], false);
        save_memory_file(&path, &disabled).unwrap();
        let (_, loaded_disabled) = load_memory_file(&path).unwrap();
        assert!(!loaded_disabled.enabled);
        assert_eq!(loaded_disabled.items, vec!["Still kept"]);
    }

    #[test]
    fn format_for_prompt_with_date_is_deterministic() {
        let mem = Memory::new(vec!["User prefers concise answers".into()], true);
        let date = "Thursday, December 3, 2026";
        assert_eq!(
            mem.format_for_prompt_with_date(date, true),
            mem.format_for_prompt_with_date(date, true)
        );
        let block = mem.format_for_prompt_with_date(date, true).unwrap();
        assert!(block.contains(&format!("- Current date: {date}")));
        assert!(block.contains("- User prefers concise answers"));
    }

    #[test]
    fn format_for_prompt_reflects_the_date() {
        let mem = Memory::new(vec!["Fact".into()], true);
        assert_ne!(
            mem.format_for_prompt_with_date("Thursday, December 3, 2026", true),
            mem.format_for_prompt_with_date("Friday, December 4, 2026", true)
        );
    }

    #[test]
    fn format_for_prompt_returns_none_when_disabled() {
        let mem = Memory::new(vec!["Fact".into()], false);
        assert!(
            mem.format_for_prompt_with_date("Thursday, December 3, 2026", true)
                .is_none()
        );
    }

    #[test]
    fn format_for_prompt_omits_date_when_disabled() {
        let mem = Memory::new(vec!["User prefers concise answers".into()], true);
        let date = "Thursday, December 3, 2026";
        let block = mem.format_for_prompt_with_date(date, false).unwrap();
        assert!(!block.contains("Current date"));
        assert!(block.contains("- User prefers concise answers"));
    }
}
