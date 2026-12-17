use super::{AsyncTool, ToolContext, ToolMeta};
use crate::subagent::{self, SubAgentSpec};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

const SUBAGENT_NO_REPEAT_NOTE: &str = "\n\n[Note: This report is already in the conversation context and accessible to the user. Do not repeat, copy, or reformat it in your reply—summarize key takeaways briefly or proceed with the next step.]";

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct SubAgentArgs {
    /// The task the subagent must accomplish. Must be fully self-contained: the subagent cannot see this conversation.
    task: String,
    /// Optional role or behavior guidance for the subagent (e.g. "focus on security implications").
    #[serde(default)]
    instructions: Option<String>,
    /// Optional model override for the subagent run (defaults to `app.subagents.model`, then the active session model).
    #[serde(default)]
    model: Option<String>,
    /// Optional subset of allowed tools or `tool:action` rules (must be within `app.subagents.allowed_tools`; `subagent` and `ask_user` are always excluded).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_optional_string_list"
    )]
    tools: Option<Vec<String>>,
    /// Optional maximum number of model turns before a final report is forced.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    max_turns: Option<u32>,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "subagent";
    const DESCRIPTION: &'static str = "Spawns an isolated subagent that runs its own bounded agent loop in a fresh context window (restricted read-only toolset by default) and returns only a final markdown report. Use it for research, codebase exploration, or analysis tasks whose intermediate tool output would flood the main conversation. The returned report is already in this conversation's context and accessible to the user; do not repeat, copy, or reformat it in your reply—summarize key takeaways briefly or proceed with the next action.";
    const PARAM_HINT: &'static str =
        "<task> [instructions=...] [model=...] [tools=a,b,c] [max_turns=N]";
    const SHORT_SUMMARY: &'static str =
        "Run an isolated subagent loop and return only its final report.";
    type Args = SubAgentArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        &["task"]
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("task")
            .and_then(Value::as_str)
            .map(|t| t.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.replace(SUBAGENT_NO_REPEAT_NOTE, "")
    }
}

fn normalize_requested_tools(raw: Option<&[String]>) -> Option<Vec<String>> {
    let items: Vec<String> = raw?
        .iter()
        .flat_map(|entry| entry.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    (!items.is_empty()).then_some(items)
}

fn format_subagent_output(res: &subagent::SubAgentResult) -> String {
    format!(
        "Subagent finished ({} turns, {} input / {} output tokens).\n\n{}{SUBAGENT_NO_REPEAT_NOTE}",
        res.turns_used, res.prompt_tokens, res.eval_tokens, res.summary
    )
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if !ctx.config.app.subagents.enabled {
            bail!(
                "The subagent tool is disabled. Set `app.subagents.enabled = true` in config.toml to enable it."
            );
        }
        let task = args.task.trim().to_string();
        if task.is_empty() {
            bail!(
                "'task' must be a non-empty, self-contained description of what the subagent should accomplish."
            );
        }
        let requested_tools = normalize_requested_tools(args.tools.as_deref());
        let allowed_tools =
            subagent::resolve_allowed_tools(&ctx.config, requested_tools.as_deref())?;
        let max_turns = args
            .max_turns
            .unwrap_or(ctx.config.app.subagents.max_turns)
            .clamp(1, 32);
        let spec = SubAgentSpec {
            task,
            instructions: args.instructions,
            model: args.model,
            allowed_tools,
            max_turns,
        };
        let res = subagent::run_subagent(&ctx.config, spec).await?;
        Ok(format_subagent_output(&res))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn subagent_description_warns_against_repeating_report() {
        assert!(Tool::DESCRIPTION.contains("do not repeat, copy, or reformat"));
    }

    #[test]
    fn format_subagent_output_appends_note_and_ui_format_strips_it() {
        let res = subagent::SubAgentResult {
            summary: "## Findings\n- Verified behavior".to_string(),
            turns_used: 3,
            prompt_tokens: 1200,
            eval_tokens: 350,
        };
        let raw = format_subagent_output(&res);
        assert!(raw.ends_with(SUBAGENT_NO_REPEAT_NOTE));

        let displayed = Tool::format_result(&json!({"task": "check"}), &raw, false);
        assert_eq!(
            displayed,
            "Subagent finished (3 turns, 1200 input / 350 output tokens).\n\n## Findings\n- Verified behavior"
        );

        let with_feedback = format!("{raw}\n\n[User attached a message]: focus on auth");
        let displayed_with_feedback =
            Tool::format_result(&json!({"task": "check"}), &with_feedback, false);
        assert_eq!(
            displayed_with_feedback,
            "Subagent finished (3 turns, 1200 input / 350 output tokens).\n\n## Findings\n- Verified behavior\n\n[User attached a message]: focus on auth"
        );
    }

    #[test]
    fn subagent_args_accept_manual_csv_tools_and_stringified_max_turns() {
        // Matches PARAM_HINT: `#subagent "check auth" tools=search,read_file max_turns=12`
        let (call, _) = crate::tools::manual::parse_manual_tool_call(
            r#"subagent "check auth" tools=search,read_file,git:status max_turns=12"#,
        )
        .unwrap();
        let parsed: SubAgentArgs = serde_json::from_value(call.function.arguments).unwrap();
        assert_eq!(parsed.task, "check auth");
        assert_eq!(parsed.max_turns, Some(12));
        assert_eq!(
            normalize_requested_tools(parsed.tools.as_deref()),
            Some(vec![
                "search".to_string(),
                "read_file".to_string(),
                "git:status".to_string(),
            ])
        );

        // LLM-tolerant stringified single tool and stringified max_turns.
        let llm_parsed: SubAgentArgs = serde_json::from_value(json!({
            "task": "audit config",
            "tools": "search, repo_map",
            "max_turns": "10"
        }))
        .unwrap();
        assert_eq!(llm_parsed.max_turns, Some(10));
        assert_eq!(
            normalize_requested_tools(llm_parsed.tools.as_deref()),
            Some(vec!["search".to_string(), "repo_map".to_string()])
        );
    }
}
