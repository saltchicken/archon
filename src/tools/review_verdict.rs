//! The `review_verdict` tool: records the structured severity counts of a code
//! review so an automated workflow gate can decide whether to loop back for
//! fixes.
//!
//! The reviewer model calls this exactly once at the end of a review with
//! integer counts of findings by severity. The counts are persisted per-session
//! in SQLite (the same shared DB as plans/todos) so the engine — which runs in
//! a separate task from tool execution — can read them back deterministically
//! when evaluating a `verdict` gate.

use super::{BlockingTool, ToolContext, ToolMeta};
use crate::config::Config;
use anyhow::{Context, Result};
use chrono::Local;
use rusqlite::Connection;
use schemars::JsonSchema;
use serde::Deserialize;

pub struct Tool;

/// Structured severity counts from a code review.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReviewVerdict {
    pub critical: i64,
    pub high: i64,
    pub medium: i64,
    pub low: i64,
    pub nit: i64,
}

impl ReviewVerdict {
    /// Findings at "medium" severity or above — the ones that block a clean pass.
    pub fn blocking(&self) -> i64 {
        self.critical
            .max(0)
            .saturating_add(self.high.max(0))
            .saturating_add(self.medium.max(0))
    }

    /// `true` when there are no critical/high/medium findings.
    pub fn is_clean(&self) -> bool {
        self.blocking() == 0
    }

    pub fn summary(&self) -> String {
        format!(
            "{} critical, {} high, {} medium, {} low, {} nit",
            self.critical, self.high, self.medium, self.low, self.nit
        )
    }
}

fn open_verdict_db(config: &Config) -> Result<Connection> {
    let conn = crate::db::open_archon_db(&config.app.history_dir)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS review_verdicts (
             session_id TEXT PRIMARY KEY,
             critical INTEGER NOT NULL DEFAULT 0,
             high INTEGER NOT NULL DEFAULT 0,
             medium INTEGER NOT NULL DEFAULT 0,
             low INTEGER NOT NULL DEFAULT 0,
             nit INTEGER NOT NULL DEFAULT 0,
             updated_at TEXT NOT NULL
         );",
    )
    .context("Failed to initialize review_verdicts table")?;
    Ok(conn)
}

/// Records (upserts) the latest verdict for a session.
pub fn store_verdict(config: &Config, session_id: &str, v: &ReviewVerdict) -> Result<()> {
    let conn = open_verdict_db(config)?;
    let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    conn.execute(
        "INSERT INTO review_verdicts (session_id, critical, high, medium, low, nit, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(session_id) DO UPDATE SET
             critical = excluded.critical,
             high = excluded.high,
             medium = excluded.medium,
             low = excluded.low,
             nit = excluded.nit,
             updated_at = excluded.updated_at",
        rusqlite::params![session_id, v.critical, v.high, v.medium, v.low, v.nit, now],
    )?;
    Ok(())
}

/// Loads the most recent verdict for a session, if any.
pub fn load_verdict(config: &Config, session_id: &str) -> Option<ReviewVerdict> {
    let conn = open_verdict_db(config).ok()?;
    let mut stmt = conn
        .prepare(
            "SELECT critical, high, medium, low, nit FROM review_verdicts WHERE session_id = ?1",
        )
        .ok()?;
    stmt.query_row(rusqlite::params![session_id], |r| {
        Ok(ReviewVerdict {
            critical: r.get(0)?,
            high: r.get(1)?,
            medium: r.get(2)?,
            low: r.get(3)?,
            nit: r.get(4)?,
        })
    })
    .ok()
}

/// Clears the recorded verdict for a session (e.g. when starting a fresh review step).
pub fn clear_verdict(config: &Config, session_id: &str) -> Result<()> {
    let conn = open_verdict_db(config)?;
    conn.execute(
        "DELETE FROM review_verdicts WHERE session_id = ?1",
        rusqlite::params![session_id],
    )?;
    Ok(())
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VerdictArgs {
    /// Number of 🔴 Critical findings (blockers).
    #[serde(default)]
    pub critical: i64,
    /// Number of 🟠 High findings.
    #[serde(default)]
    pub high: i64,
    /// Number of 🟡 Medium findings.
    #[serde(default)]
    pub medium: i64,
    /// Number of 🔵 Low findings.
    #[serde(default)]
    pub low: i64,
    /// Number of ⚪ Nit / Suggestion findings.
    #[serde(default)]
    pub nit: i64,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "review_verdict";
    const DESCRIPTION: &'static str = "Record the structured severity counts of a code review (critical/high/medium/low/nit) so an automated workflow gate can decide whether to loop back for fixes. Call this exactly once at the end of a review with integer counts of your findings by severity.";
    const SHORT_SUMMARY: &'static str =
        "Record structured review severity counts for workflow gating.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;

    type Args = VerdictArgs;
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let session_id = ctx
            .session_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("default");

        let v = ReviewVerdict {
            critical: args.critical.max(0),
            high: args.high.max(0),
            medium: args.medium.max(0),
            low: args.low.max(0),
            nit: args.nit.max(0),
        };
        store_verdict(&ctx.config, session_id, &v)?;

        let status = if v.is_clean() {
            "clean (no blocking findings)"
        } else {
            "has blocking findings"
        };
        Ok(format!(
            "Recorded review verdict: {} — {}. The workflow gate will use this to decide next steps.",
            v.summary(),
            status
        ))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::tools::SessionToolState;

    fn test_ctx(tmp: &tempfile::TempDir, session_id: &str) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.to_string()),
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn store_load_clear_roundtrip_and_session_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx_a = test_ctx(&tmp, "sess-a");
        let ctx_b = test_ctx(&tmp, "sess-b");

        assert!(load_verdict(&ctx_a.config, "sess-a").is_none());

        Tool::execute(
            VerdictArgs {
                critical: 1,
                high: 0,
                medium: 2,
                low: 3,
                nit: 4,
            },
            &ctx_a,
        )
        .unwrap();

        let loaded = load_verdict(&ctx_a.config, "sess-a").expect("verdict stored");
        assert_eq!(loaded.critical, 1);
        assert_eq!(loaded.medium, 2);
        assert!(!loaded.is_clean());
        assert_eq!(loaded.blocking(), 3);

        // Session isolation: sess-b has no verdict.
        assert!(load_verdict(&ctx_b.config, "sess-b").is_none());

        // Upsert overwrites the previous verdict for the same session.
        Tool::execute(
            VerdictArgs {
                critical: 0,
                high: 0,
                medium: 0,
                low: 1,
                nit: 0,
            },
            &ctx_a,
        )
        .unwrap();
        let updated = load_verdict(&ctx_a.config, "sess-a").expect("verdict updated");
        assert!(updated.is_clean());

        clear_verdict(&ctx_a.config, "sess-a").unwrap();
        assert!(load_verdict(&ctx_a.config, "sess-a").is_none());
    }

    #[test]
    fn negative_counts_are_clamped_to_zero() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp, "sess-neg");
        Tool::execute(
            VerdictArgs {
                critical: -5,
                high: -1,
                medium: 0,
                low: 2,
                nit: 0,
            },
            &ctx,
        )
        .unwrap();
        let v = load_verdict(&ctx.config, "sess-neg").expect("stored");
        assert_eq!(v.critical, 0);
        assert_eq!(v.high, 0);
        assert!(v.is_clean());
    }

    #[test]
    fn verdict_args_reject_unknown_fields() {
        let bad = serde_json::from_value::<VerdictArgs>(serde_json::json!({
            "critical": 1,
            "severity": "high"
        }));
        assert!(bad.is_err());
    }
}
