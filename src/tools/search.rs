use super::{
    BlockingTool, ToolContext, ToolMeta,
    executor::utils::search::{SearchExecutionParams, search_candidate_files},
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
pub struct SearchArgs {
    /// Regular expression (or literal string when `fixed_strings: true`) to search for across files.
    pattern: String,
    /// Optional relative directory or file path within the workspace to restrict the search scope (defaults to workspace root). An absolute path into a directory configured via `app.read_roots` (e.g. `~/.cargo/registry/src`) is also accepted.
    #[serde(default)]
    path: String,
    /// Optional glob patterns to filter which files are searched (e.g. `["*.rs", "src/**/*.toml"]`).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_string_list"
    )]
    include: Vec<String>,
    /// Optional glob patterns to exclude from search.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::deserialize_string_list"
    )]
    exclude: Vec<String>,
    /// If true, treats `pattern` as a literal string instead of a regular expression.
    #[serde(default)]
    fixed_strings: bool,
    /// If true, returns only the list of matching file paths with their match counts (sorted by match count descending) instead of individual lines, avoiding early line-limit truncation on broad queries.
    #[serde(default)]
    files_with_matches: bool,
    /// Optional case sensitivity override. Defaults to smart-case (case-insensitive unless `pattern` contains uppercase characters).
    #[serde(default)]
    case_sensitive: Option<bool>,
    /// Number of surrounding context lines to show before and after each match (0 to 10, default: 0). Pass 2-3 when searching right before `edit_file` to capture unique surrounding context in one step. Ignored when `files_with_matches: true`.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    context_lines: Option<usize>,
    /// Maximum number of matching lines (or matching files when `files_with_matches: true`) to return across the workspace (default: 100, max: 500).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    max_results: Option<usize>,
    /// Maximum matches shown per file during multi-file searches so one noisy file does not starve other files (default: 20 on directory searches, unlimited when `path` is a single file).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    max_matches_per_file: Option<usize>,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "search";
    const DESCRIPTION: &'static str = "Searches file contents in the workspace using regular expressions or literal strings. Use `files_with_matches` to survey all matching files and counts across large codebases. For AST symbol definitions or call sites, prefer `repo_map` (`action: \"definition\"` or `\"references\"`). Respects .gitignore and outputs 1-based line numbers.";
    const PARAM_HINT: &'static str = "<pattern> [path] [include=...] [files_with_matches=true]";
    const SHORT_SUMMARY: &'static str =
        "Search workspace or read_roots file contents with regex or literal strings.";
    type Args = SearchArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["pattern", "path"]
    }

    fn header_label(args: &Value) -> Option<String> {
        args.get("pattern")
            .and_then(Value::as_str)
            .map(|p| p.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if args.pattern.is_empty() {
            bail!("'pattern' cannot be empty");
        }

        let (base_root, scan_root) =
            ctx.resolve_scan_roots(&args.path, "path escapes workspace root")?;

        let candidate_files =
            ctx.walk_workspace_files(&base_root, &scan_root, &args.include, &args.exclude)?;

        search_candidate_files(
            candidate_files,
            &SearchExecutionParams {
                pattern: &args.pattern,
                fixed_strings: args.fixed_strings,
                files_with_matches: args.files_with_matches,
                case_sensitive: args.case_sensitive,
                context_lines: args.context_lines,
                max_results: args.max_results,
                max_matches_per_file: args.max_matches_per_file,
                max_file_size: ctx.config.workspace_snapshot.max_size,
                max_output_size: ctx.max_output_size,
            },
        )
    }
}
