use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::serde_helpers::{deserialize_string_list, opt_u32, opt_usize},
    github_repo::parse_repo_slug,
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write as _;

const API_BASE: &str = "https://api.github.com";
const USER_AGENT: &str = "archon";

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum GithubIssuesAction {
    /// List issues in a repository (`GET /repos/{owner}/{repo}/issues`).
    List,
    /// Get a specific issue with its comments (`GET /repos/{owner}/{repo}/issues/{number}`).
    Get,
    /// Search issues across repositories (`GET /search/issues`).
    Search,
    /// Create a new issue (`POST /repos/{owner}/{repo}/issues`).
    Create,
    /// Add a comment to an issue (`POST /repos/{owner}/{repo}/issues/{number}/comments`).
    Comment,
    /// Close an issue (`PATCH /repos/{owner}/{repo}/issues/{number}`).
    Close,
    /// Reopen a closed issue (`PATCH /repos/{owner}/{repo}/issues/{number}`).
    Reopen,
}

#[derive(Deserialize, JsonSchema)]
pub struct GithubIssuesArgs {
    /// The operation to perform.
    action: GithubIssuesAction,
    /// GitHub repository in `owner/repo` format (required for all actions).
    repo: String,
    /// Issue number (required for `get`, `comment`, `close`, `reopen`).
    #[serde(default, deserialize_with = "opt_u32")]
    number: Option<u32>,
    /// Filter by state: `open`, `closed`, or `all` (for `list`, default: `open`).
    #[serde(default)]
    state: String,
    /// Filter by labels (for `list`) or assign labels to a new issue (for `create`).
    #[serde(default, deserialize_with = "deserialize_string_list")]
    labels: Vec<String>,
    /// Sort field: `created`, `updated`, or `comments` (for `list`, default: `created`).
    #[serde(default)]
    sort: String,
    /// Sort direction: `asc` or `desc` (for `list`, default: `desc`).
    #[serde(default)]
    direction: String,
    /// Results per page (1-100, default: 30).
    #[serde(default, deserialize_with = "opt_usize")]
    per_page: Option<usize>,
    /// Page number for pagination (default: 1).
    #[serde(default, deserialize_with = "opt_usize")]
    page: Option<usize>,
    /// Search query string (required for `search`). Supports GitHub search qualifiers like `is:issue`, `label:bug`, `author:alice`.
    #[serde(default)]
    q: String,
    /// Issue title (required for `create`).
    #[serde(default)]
    title: String,
    /// Issue body / description (for `create`) or comment text (for `comment`).
    #[serde(default)]
    body: String,
    /// Assignees to set on a new issue (for `create`).
    #[serde(default, deserialize_with = "deserialize_string_list")]
    assignees: Vec<String>,
    /// Reason for closing: `completed`, `not_planned`, or `duplicate` (for `close`, default: `completed`).
    #[serde(default)]
    state_reason: String,
}

// ── Auth & HTTP helpers ───────────────────────────────────────────────────────

fn get_token() -> Result<String> {
    let token = std::env::var("GITHUB_TOKEN")
        .or_else(|_| std::env::var("GH_TOKEN"))
        .map_or_default(|t| t.trim().to_string());

    if token.is_empty() {
        bail!(
            "GitHub token not found. Set the GITHUB_TOKEN environment variable to a personal access token with `repo` scope."
        );
    }
    Ok(token)
}

fn build_client(token: &str) -> Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        format!("Bearer {token}")
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid auth header: {e}"))?,
    );
    headers.insert(
        reqwest::header::ACCEPT,
        "application/vnd.github+json"
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid accept header: {e}"))?,
    );
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .default_headers(headers)
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to build HTTP client: {e}"))
}

async fn api_request(
    client: &reqwest::Client,
    method: reqwest::Method,
    url: &str,
    body: Option<&Value>,
) -> Result<Value> {
    let mut req = client.request(method, url);
    if let Some(b) = body {
        req = req.json(b);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("GitHub API request failed: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to read GitHub API response: {e}"))?;

    if !status.is_success() {
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v.get("message").and_then(Value::as_str).map(String::from))
            .unwrap_or_else(|| text.clone());
        bail!("GitHub API error (HTTP {status}): {msg}");
    }

    serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("Invalid JSON from GitHub API: {e}"))
}

// ── Formatting helpers ────────────────────────────────────────────────────────

fn issue_labels(issue: &Value) -> Vec<String> {
    issue
        .get("labels")
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|l| l.get("name").and_then(Value::as_str).map(String::from))
                .collect()
        })
}

fn issue_user(issue: &Value) -> String {
    issue
        .get("user")
        .and_then(|u| u.get("login"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string()
}

fn format_issue_summary(issue: &Value) -> String {
    let number = issue.get("number").and_then(Value::as_u64).unwrap_or(0);
    let title = issue.get("title").and_then(Value::as_str).unwrap_or("");
    let state = issue.get("state").and_then(Value::as_str).unwrap_or("");
    let labels = issue_labels(issue);
    let user = issue_user(issue);
    let created = issue
        .get("created_at")
        .and_then(Value::as_str)
        .unwrap_or("");
    let comments = issue.get("comments").and_then(Value::as_u64).unwrap_or(0);
    let html_url = issue.get("html_url").and_then(Value::as_str).unwrap_or("");

    let mut out =
        format!("## #{number} — {title}\n- State: {state}\n- Author: {user}\n- Created: {created}");
    if !labels.is_empty() {
        let _ = write!(out, "\n- Labels: {}", labels.join(", "));
    }
    let _ = write!(out, "\n- Comments: {comments}\n- URL: {html_url}");
    out
}

fn format_issue_detail(issue: &Value, comments: &[Value]) -> String {
    let number = issue.get("number").and_then(Value::as_u64).unwrap_or(0);
    let title = issue.get("title").and_then(Value::as_str).unwrap_or("");
    let state = issue.get("state").and_then(Value::as_str).unwrap_or("");
    let labels = issue_labels(issue);
    let user = issue_user(issue);
    let created = issue
        .get("created_at")
        .and_then(Value::as_str)
        .unwrap_or("");
    let updated = issue
        .get("updated_at")
        .and_then(Value::as_str)
        .unwrap_or("");
    let html_url = issue.get("html_url").and_then(Value::as_str).unwrap_or("");
    let body = issue.get("body").and_then(Value::as_str).unwrap_or("");

    let mut out = format!(
        "# Issue #{number} — {title}\n\n- State: {state}\n- Author: {user}\n- Created: {created}\n- Updated: {updated}\n- URL: {html_url}"
    );
    if !labels.is_empty() {
        let _ = write!(out, "\n- Labels: {}", labels.join(", "));
    }

    if !body.is_empty() {
        let _ = write!(out, "\n\n## Body\n\n{body}");
    }

    if !comments.is_empty() {
        let _ = write!(out, "\n\n## Comments ({})\n", comments.len());
        for c in comments {
            let cu = issue_user(c);
            let cdate = c.get("created_at").and_then(Value::as_str).unwrap_or("");
            let cbody = c.get("body").and_then(Value::as_str).unwrap_or("");
            let _ = write!(out, "\n### {cu} — {cdate}\n\n{cbody}\n");
        }
    }

    out
}

// ── Action implementations ────────────────────────────────────────────────────

async fn do_list(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let state = if args.state.is_empty() {
        "open"
    } else {
        args.state.as_str()
    };
    let sort = if args.sort.is_empty() {
        "created"
    } else {
        args.sort.as_str()
    };
    let direction = if args.direction.is_empty() {
        "desc"
    } else {
        args.direction.as_str()
    };
    let per_page = args.per_page.unwrap_or(30).clamp(1, 100);
    let page = args.page.unwrap_or(1).max(1);

    let mut url = format!(
        "{API_BASE}/repos/{owner}/{name}/issues?state={state}&sort={sort}&direction={direction}&per_page={per_page}&page={page}"
    );
    if !args.labels.is_empty() {
        let _ = write!(url, "&labels={}", args.labels.join(","));
    }

    let data = api_request(client, reqwest::Method::GET, &url, None).await?;
    let issues = data.as_array().cloned().unwrap_or_default();

    if issues.is_empty() {
        return Ok(format!(
            "No issues found in {owner}/{name} (state: {state})."
        ));
    }

    let mut out = format!(
        "# Issues in {owner}/{name} ({} shown, page {page})\n",
        issues.len()
    );
    for issue in &issues {
        // Skip pull requests (they appear in the issues API)
        if issue.get("pull_request").is_some() {
            continue;
        }
        out.push('\n');
        out.push_str(&format_issue_summary(issue));
        out.push('\n');
    }
    Ok(out)
}

async fn do_get(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let number = args
        .number
        .ok_or_else(|| anyhow::anyhow!("'number' is required for the 'get' action"))?;

    let url = format!("{API_BASE}/repos/{owner}/{name}/issues/{number}");
    let issue = api_request(client, reqwest::Method::GET, &url, None).await?;

    let comments_url =
        format!("{API_BASE}/repos/{owner}/{name}/issues/{number}/comments?per_page=100");
    let comments_data = api_request(client, reqwest::Method::GET, &comments_url, None).await?;
    let comments = comments_data.as_array().cloned().unwrap_or_default();

    Ok(format_issue_detail(&issue, &comments))
}

async fn do_search(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let q = if args.q.is_empty() {
        bail!("'q' is required for the 'search' action")
    } else {
        args.q.trim().to_string()
    };

    // Prepend repo scope if not already present in the query.
    let repo_qualifier = format!("repo:{owner}/{name}");
    let full_q = if q.contains("repo:") {
        q
    } else {
        format!("{repo_qualifier} {q}")
    };

    let per_page = args.per_page.unwrap_or(30).clamp(1, 100);
    let page = args.page.unwrap_or(1).max(1);

    let base_url = format!("{API_BASE}/search/issues");
    let url = reqwest::Url::parse_with_params(
        &base_url,
        &[
            ("q", full_q.as_str()),
            ("per_page", per_page.to_string().as_str()),
            ("page", page.to_string().as_str()),
        ],
    )
    .map_err(|e| anyhow::anyhow!("Invalid URL: {e}"))?;

    let data = api_request(client, reqwest::Method::GET, url.as_ref(), None).await?;
    let total = data.get("total_count").and_then(Value::as_u64).unwrap_or(0);
    let items = data
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if items.is_empty() {
        return Ok(format!("No issues matched the search query: '{full_q}'"));
    }

    let mut out = format!(
        "# Search results ({} total, {} shown)\n",
        total,
        items.len()
    );
    for issue in &items {
        out.push('\n');
        out.push_str(&format_issue_summary(issue));
        out.push('\n');
    }
    Ok(out)
}

async fn do_create(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let title = args.title.trim();
    if title.is_empty() {
        bail!("'title' is required for the 'create' action");
    }

    let mut body = serde_json::json!({ "title": title });
    if !args.body.trim().is_empty() {
        body["body"] = Value::String(args.body.trim().to_string());
    }
    if !args.labels.is_empty() {
        body["labels"] = Value::Array(
            args.labels
                .iter()
                .map(|l| Value::String(l.clone()))
                .collect(),
        );
    }
    if !args.assignees.is_empty() {
        body["assignees"] = Value::Array(
            args.assignees
                .iter()
                .map(|a| Value::String(a.clone()))
                .collect(),
        );
    }

    let url = format!("{API_BASE}/repos/{owner}/{name}/issues");
    let issue = api_request(client, reqwest::Method::POST, &url, Some(&body)).await?;

    let number = issue.get("number").and_then(Value::as_u64).unwrap_or(0);
    let html_url = issue.get("html_url").and_then(Value::as_str).unwrap_or("");
    Ok(format!(
        "Issue #{number} created successfully.\nTitle: {title}\nURL: {html_url}"
    ))
}

async fn do_comment(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let number = args
        .number
        .ok_or_else(|| anyhow::anyhow!("'number' is required for the 'comment' action"))?;
    let body = args.body.trim();
    if body.is_empty() {
        bail!("'body' (comment text) is required for the 'comment' action");
    }

    let url = format!("{API_BASE}/repos/{owner}/{name}/issues/{number}/comments");
    let payload = serde_json::json!({ "body": body });
    let comment = api_request(client, reqwest::Method::POST, &url, Some(&payload)).await?;

    let html_url = comment
        .get("html_url")
        .and_then(Value::as_str)
        .unwrap_or("");
    Ok(format!(
        "Comment added to issue #{number} in {owner}/{name}.\nURL: {html_url}"
    ))
}

async fn do_close(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let number = args
        .number
        .ok_or_else(|| anyhow::anyhow!("'number' is required for the 'close' action"))?;
    let reason = if args.state_reason.is_empty() {
        "completed"
    } else {
        args.state_reason.as_str()
    };

    let url = format!("{API_BASE}/repos/{owner}/{name}/issues/{number}");
    let payload = serde_json::json!({ "state": "closed", "state_reason": reason });
    let issue = api_request(client, reqwest::Method::PATCH, &url, Some(&payload)).await?;

    let html_url = issue.get("html_url").and_then(Value::as_str).unwrap_or("");
    Ok(format!(
        "Issue #{number} closed (reason: {reason}).\nURL: {html_url}"
    ))
}

async fn do_reopen(args: &GithubIssuesArgs, client: &reqwest::Client) -> Result<String> {
    let (owner, name) = parse_repo_slug(&args.repo)?;
    let number = args
        .number
        .ok_or_else(|| anyhow::anyhow!("'number' is required for the 'reopen' action"))?;

    let url = format!("{API_BASE}/repos/{owner}/{name}/issues/{number}");
    let payload = serde_json::json!({ "state": "open" });
    let issue = api_request(client, reqwest::Method::PATCH, &url, Some(&payload)).await?;

    let html_url = issue.get("html_url").and_then(Value::as_str).unwrap_or("");
    Ok(format!("Issue #{number} reopened.\nURL: {html_url}"))
}

// ── Trait implementations ─────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "github_issues";
    const DESCRIPTION: &'static str = "Interact with GitHub Issues via the REST API. Supports `list` (browse issues), `get` (read issue + comments), `search` (full-text search), `create` (file a new issue), `comment` (add a comment), `close` (close an issue), and `reopen` (reopen a closed issue). Requires the `GITHUB_TOKEN` environment variable to be set.";
    const SUBACTIONS: &'static [&'static str] = &[
        "list", "get", "search", "create", "comment", "close", "reopen",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str =
        "<list|get|search|create|comment|close|reopen> <owner/repo> [number|title|q]";
    const SHORT_SUMMARY: &'static str =
        "List, read, search, create, comment on, close, and reopen GitHub Issues via the REST API.";
    type Args = GithubIssuesArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("list") {
            "list" => &["repo", "state"],
            "get" | "close" | "reopen" => &["repo", "number"],
            "comment" => &["repo", "number", "body"],
            "search" => &["repo", "q"],
            "create" => &["repo", "title", "body"],
            _ => &["repo"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let repo = args
            .get("repo")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if repo.is_empty() {
            None
        } else {
            Some(repo.to_string())
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, _ctx: &ToolContext) -> Result<String> {
        let token = get_token()?;
        let client = build_client(&token)?;

        match args.action {
            GithubIssuesAction::List => do_list(&args, &client).await,
            GithubIssuesAction::Get => do_get(&args, &client).await,
            GithubIssuesAction::Search => do_search(&args, &client).await,
            GithubIssuesAction::Create => do_create(&args, &client).await,
            GithubIssuesAction::Comment => do_comment(&args, &client).await,
            GithubIssuesAction::Close => do_close(&args, &client).await,
            GithubIssuesAction::Reopen => do_reopen(&args, &client).await,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn args_deserialize_list_defaults() {
        let args: GithubIssuesArgs =
            serde_json::from_value(serde_json::json!({ "action": "list", "repo": "o/r" })).unwrap();
        assert_eq!(args.state, "");
        assert_eq!(args.sort, "");
        assert_eq!(args.direction, "");
        assert!(args.per_page.is_none());
        assert!(args.page.is_none());
        assert!(args.labels.is_empty());
    }

    #[test]
    fn args_deserialize_get_with_number() {
        let args: GithubIssuesArgs = serde_json::from_value(serde_json::json!({
            "action": "get", "repo": "o/r", "number": 42
        }))
        .unwrap();
        assert_eq!(args.number, Some(42));
    }

    #[test]
    fn args_deserialize_number_as_string() {
        let args: GithubIssuesArgs = serde_json::from_value(serde_json::json!({
            "action": "get", "repo": "o/r", "number": "42"
        }))
        .unwrap();
        assert_eq!(args.number, Some(42));
    }

    #[test]
    fn args_deserialize_create_with_labels() {
        let args: GithubIssuesArgs = serde_json::from_value(serde_json::json!({
            "action": "create", "repo": "o/r", "title": "Bug", "body": "It breaks",
            "labels": ["bug", "critical"], "assignees": ["alice"]
        }))
        .unwrap();
        assert_eq!(args.title, "Bug");
        assert_eq!(args.body, "It breaks");
        assert_eq!(args.labels, vec!["bug", "critical"]);
        assert_eq!(args.assignees, vec!["alice"]);
    }

    #[test]
    fn args_deserialize_labels_as_single_string() {
        let args: GithubIssuesArgs = serde_json::from_value(serde_json::json!({
            "action": "list", "repo": "o/r", "labels": "bug"
        }))
        .unwrap();
        assert_eq!(args.labels, vec!["bug"]);
    }

    #[test]
    fn args_deserialize_close_with_reason() {
        let args: GithubIssuesArgs = serde_json::from_value(serde_json::json!({
            "action": "close", "repo": "o/r", "number": 7, "state_reason": "not_planned"
        }))
        .unwrap();
        assert_eq!(args.number, Some(7));
        assert_eq!(args.state_reason, "not_planned");
    }

    #[test]
    fn format_issue_summary_renders_fields() {
        let issue = serde_json::json!({
            "number": 42,
            "title": "Crash on startup",
            "state": "open",
            "user": { "login": "alice" },
            "created_at": "2024-01-15T10:00:00Z",
            "comments": 3,
            "labels": [{ "name": "bug" }, { "name": "critical" }],
            "html_url": "https://github.com/o/r/issues/42"
        });
        let out = format_issue_summary(&issue);
        assert!(out.contains("#42"));
        assert!(out.contains("Crash on startup"));
        assert!(out.contains("open"));
        assert!(out.contains("alice"));
        assert!(out.contains("bug, critical"));
        assert!(out.contains("3"));
    }

    #[test]
    fn format_issue_detail_includes_body_and_comments() {
        let issue = serde_json::json!({
            "number": 1,
            "title": "Test",
            "state": "open",
            "body": "Something is wrong",
            "user": { "login": "bob" },
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-02T00:00:00Z",
            "html_url": "https://github.com/o/r/issues/1"
        });
        let comments = vec![serde_json::json!({
            "user": { "login": "carol" },
            "created_at": "2024-01-01T01:00:00Z",
            "body": "Can you provide a stack trace?"
        })];
        let out = format_issue_detail(&issue, &comments);
        assert!(out.contains("#1"));
        assert!(out.contains("Something is wrong"));
        assert!(out.contains("## Comments (1)"));
        assert!(out.contains("carol"));
        assert!(out.contains("stack trace"));
    }

    #[test]
    fn positional_keys_map_correctly() {
        let mut map = serde_json::Map::new();
        map.insert("action".into(), Value::String("get".into()));
        assert_eq!(Tool::positional_keys("o/r", &map), &["repo", "number"]);

        let mut map2 = serde_json::Map::new();
        map2.insert("action".into(), Value::String("create".into()));
        assert_eq!(
            Tool::positional_keys("o/r", &map2),
            &["repo", "title", "body"]
        );

        // Action token itself
        let empty_map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("list", &empty_map), &["action"]);
    }
}
