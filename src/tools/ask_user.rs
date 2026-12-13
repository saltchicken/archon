//! Interactive tool that pauses execution to ask the user a clarifying question.

use super::BlockingTool;
use super::ToolContext;
use super::ToolMeta;
use crate::config::Config;
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::fmt::Write as _;

pub struct Tool;

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct AskUserArgs {
    /// The concise question to ask the user.
    pub question: String,
    /// Optional list of suggested choices the user can pick from (by number or text).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    pub options: Option<Vec<String>>,
    /// Optional default answer to use if the user confirms without typing a response or in non-interactive mode.
    #[serde(default)]
    pub default: Option<String>,
}

/// Resolves the user's response from the approval/prompt flow into the tool output
/// string returned to the model.
pub fn resolve_user_answer(args: &Value, approved: bool, feedback: &str) -> String {
    let parsed = serde_json::from_value::<AskUserArgs>(args.clone()).ok();
    let trimmed = feedback.trim();

    if !approved {
        if trimmed.is_empty() {
            return "The user declined to answer this question.".to_string();
        }
        return format!("The user declined to answer this question. Note: {trimmed}");
    }

    if !trimmed.is_empty() {
        if let Some(ref p) = parsed
            && let Some(ref opts) = p.options
            && let Ok(idx) = trimmed.parse::<usize>()
            && idx >= 1
            && idx <= opts.len()
        {
            return format!("User selected option {idx}: {}", opts[idx - 1]);
        }
        return format!("User answered: {trimmed}");
    }

    if let Some(default_val) = parsed
        .and_then(|p| p.default)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return format!("User accepted default: {default_val}");
    }

    "No answer provided (user confirmed without text or running non-interactively). Proceed with a sensible default or explain the ambiguity."
        .to_string()
}

impl ToolMeta for Tool {
    const NAME: &'static str = "ask_user";
    const DESCRIPTION: &'static str = "Pause and ask the user a clarifying question when a decision genuinely blocks progress or has high-impact ambiguity. Provide concise options and a sensible default when possible. Do not use for trivial details.";
    const PARAM_HINT: &'static str = "<question> [options=[...]] [default=...]";
    const SHORT_SUMMARY: &'static str =
        "Pause and ask the user a clarifying question (with optional choices and default).";
    type Args = AskUserArgs;

    fn positional_keys(_token: &str, _map: &Map<String, Value>) -> &'static [&'static str] {
        &["question"]
    }

    fn format_approval(
        out: &mut String,
        args: &Value,
        obj: &Map<String, Value>,
        _config: &Config,
        _active_skill: Option<&str>,
    ) {
        let Ok(parsed) = serde_json::from_value::<AskUserArgs>(args.clone()) else {
            super::executor::approval::format_generic_approval(out, obj);
            return;
        };

        let _ = writeln!(out, "\n--- QUESTION ---\n{}", parsed.question.trim());

        if let Some(ref opts) = parsed.options
            && !opts.is_empty()
        {
            out.push_str("\n--- OPTIONS ---\n");
            for (i, opt) in opts.iter().enumerate() {
                let _ = writeln!(out, "  {}. {opt}", i + 1);
            }
        }

        if let Some(ref def) = parsed.default
            && !def.trim().is_empty()
        {
            let _ = writeln!(out, "\nDefault: {}", def.trim());
        }

        out.push_str(
            "\nEnter your answer (or option number) in the feedback field and approve, or approve empty to accept the default.\n",
        );
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, _ctx: &ToolContext) -> Result<String> {
        let q = args.question.trim();
        if q.is_empty() {
            bail!("'question' cannot be empty");
        }
        if let Some(def) = args
            .default
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(format!("Default answer: {def}"));
        }
        Ok(format!(
            "Question recorded: {q} (no interactive prompt active in this context)."
        ))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn resolve_user_answer_handles_option_index_freeform_default_and_decline() {
        let args = json!({
            "question": "Which database?",
            "options": ["SQLite", "Postgres"],
            "default": "SQLite"
        });

        assert_eq!(
            resolve_user_answer(&args, true, "2"),
            "User selected option 2: Postgres"
        );
        assert_eq!(
            resolve_user_answer(&args, true, "DuckDB"),
            "User answered: DuckDB"
        );
        assert_eq!(
            resolve_user_answer(&args, true, ""),
            "User accepted default: SQLite"
        );
        assert_eq!(
            resolve_user_answer(&args, false, "Not now"),
            "The user declined to answer this question. Note: Not now"
        );
    }
}
