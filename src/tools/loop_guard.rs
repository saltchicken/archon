//! Deterministic loop detection for repeated tool calls and consecutive
//! target-specific edit/write failures.
//!
//! Tracks two complementary signals:
//! 1. A sliding window of recent `(tool_name, canonical_params)` pairs. When
//!    the number of *unique* calls in the window drops to ≤ 2 over a window of
//!    6, the model is stuck in an exact or alternating repetition loop.
//! 2. Per-`(tool_name, target)` consecutive error streaks. Models often tweak
//!    a broken `edit_file` / `create_file` slightly on each retry (evading
//!    exact-param matching). Blocking after repeated failures on the same file
//!    forces the model to re-read or decompose the edit instead of guessing.
//!
//! Notably, mutating tools (`edit_file`, `create_file`, etc.) only reset the
//! guard when they **succeed** (`!is_error`)—a failed edit did not mutate
//! workspace state and must still be subject to loop detection.

use std::collections::{HashMap, VecDeque};

/// Number of recent calls to consider for diversity analysis.
const WINDOW_SIZE: usize = 6;
/// If unique call count in the window drops to or below this, flag a loop.
const MAX_UNIQUE: usize = 2;
/// Consecutive errors on the same `(tool, target)` without an intervening read
/// before nudging the model to stop guessing.
const MAX_BLIND_TARGET_ERRORS: usize = 3;
/// Hard cap on consecutive errors on the same `(tool, target)` even when the
/// model re-reads the file between failed attempts.
const MAX_TOTAL_TARGET_ERRORS: usize = 5;

/// Tools that mutate state and should reset the loop guard *upon success*.
const MUTATING_TOOLS: &[&str] = &["edit_file", "create_file", "fs", "git", "cargo"];
/// Tools that inspect file content and clear the "blind retry" streak for a target.
const READ_TOOLS: &[&str] = &["read_file", "search", "repo_map", "dotfiles", "skill"];

#[derive(Debug, Default, Clone, Copy)]
struct TargetErrorStreak {
    /// Consecutive failures on this `(tool, target)` since the last success.
    total_errors: usize,
    /// Consecutive failures since the last read/inspection of this target.
    blind_errors: usize,
}

#[derive(Debug, Default)]
pub struct LoopGuard {
    recent: VecDeque<(String, String)>,
    target_errors: HashMap<(String, String), TargetErrorStreak>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Check whether the given call would trigger the exact/alternating
    /// sliding-window loop flag *if recorded now*.
    /// Does NOT record the call — call [`record`] separately after deciding to proceed.
    pub fn is_loop(&self, name: &str, params: &str) -> bool {
        let mut window: Vec<(String, String)> = self.recent.iter().cloned().collect();
        window.push((name.to_string(), params.to_string()));
        if window.len() > WINDOW_SIZE {
            window.drain(..window.len() - WINDOW_SIZE);
        }

        if window.len() < WINDOW_SIZE {
            return false;
        }

        let unique: std::collections::HashSet<&(String, String)> = window.iter().collect();
        unique.len() <= MAX_UNIQUE
    }

    /// Check both exact/alternating call loops and consecutive target-error
    /// streaks, returning an actionable nudge message if the call should be
    /// intercepted before execution.
    pub fn check_call(&self, name: &str, args: &serde_json::Value) -> Option<String> {
        if name == "ask_user" {
            return None;
        }

        if let Some(target) = Self::extract_target(name, args)
            && let Some(streak) = self.target_errors.get(&(name.to_string(), target.clone()))
            && (streak.blind_errors >= MAX_BLIND_TARGET_ERRORS
                || streak.total_errors >= MAX_TOTAL_TARGET_ERRORS)
        {
            return Some(format!(
                "⚠️ LoopGuard: `{name}` has failed {} times in a row on `{target}`. \
                 Stop guessing parameters: call `read_file` with a targeted `[start_line, end_line]` \
                 around the exact region first, apply smaller single-hunk edits with exact text, \
                 or use `create_file` with `overwrite: true` if rewriting most of the file.",
                streak.total_errors
            ));
        }

        let key = Self::call_key(name, args);
        if self.is_loop(name, &key) {
            return Some(format!(
                "⚠️ LoopGuard: You've been calling `{name}` (and similar calls) repeatedly with the same parameters. \
                 The result will be identical to what you already have in context. \
                 Stop repeating and change your approach (e.g. inspect the exact lines with `read_file` or proceed to your next step)."
            ));
        }

        None
    }

    /// Clear streak state after nudging so the model gets a clean recovery attempt,
    /// while keeping a reduced memory if needed.
    pub fn clear_after_nudge(&mut self, name: &str, args: &serde_json::Value) {
        self.recent.clear();
        if let Some(target) = Self::extract_target(name, args) {
            self.target_errors.remove(&(name.to_string(), target));
        }
    }

    /// Record a tool call in the sliding window.
    pub fn record(&mut self, name: &str, params: &str) {
        self.recent
            .push_back((name.to_string(), params.to_string()));
        if self.recent.len() > WINDOW_SIZE {
            self.recent.pop_front();
        }
    }

    /// Record the execution outcome of a tool call.
    ///
    /// - Successful mutating calls reset the sliding window and clear error streaks.
    /// - Successful read calls clear the `blind_errors` counter on the inspected file
    ///   so a legitimate `edit_file (err) -> read_file (ok) -> edit_file (fixed)` flow
    ///   is never blocked prematurely.
    /// - Failed calls increment the `(tool, target)` error streak and do NOT reset
    ///   the sliding window (since workspace state was not mutated).
    pub fn record_outcome(&mut self, name: &str, args: &serde_json::Value, is_error: bool) {
        let target = Self::extract_target(name, args);

        if is_error {
            if let Some(t) = target {
                let entry = self.target_errors.entry((name.to_string(), t)).or_default();
                entry.total_errors += 1;
                entry.blind_errors += 1;
            }
            return;
        }

        if Self::is_mutating(name) {
            self.recent.clear();
            if let Some(t) = target {
                self.target_errors
                    .retain(|(_, existing_t), _| existing_t != &t);
            } else {
                self.target_errors.clear();
            }
            return;
        }

        if READ_TOOLS.contains(&name) {
            if let Some(t) = target {
                for ((_, existing_t), streak) in &mut self.target_errors {
                    if existing_t == &t || t.is_empty() {
                        streak.blind_errors = 0;
                    }
                }
            } else {
                for streak in self.target_errors.values_mut() {
                    streak.blind_errors = 0;
                }
            }
        }
    }

    /// Reset the guard completely (e.g. on a new user turn or turn cancellation).
    pub fn reset(&mut self) {
        self.recent.clear();
        self.target_errors.clear();
    }

    /// Returns `true` if the given tool name is considered state-mutating.
    pub fn is_mutating(name: &str) -> bool {
        MUTATING_TOOLS.contains(&name)
    }

    /// Canonical key for a call: tool name + serialized JSON params.
    pub fn call_key(name: &str, args: &serde_json::Value) -> String {
        format!("{name}:{args}")
    }

    fn extract_target(name: &str, args: &serde_json::Value) -> Option<String> {
        let obj = args.as_object()?;
        for key in ["file_path", "path", "target_path", "name"] {
            if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
                let trimmed = val.trim().trim_start_matches("./");
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        if matches!(name, "search" | "repo_map") {
            return Some(String::new());
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn key(name: &str, args: &serde_json::Value) -> String {
        LoopGuard::call_key(name, args)
    }

    #[test]
    fn no_loop_with_fewer_than_window_calls() {
        let mut guard = LoopGuard::new();
        let k = key("search", &json!({"pattern": "foo"}));
        // 5 identical calls — below window threshold, should not flag.
        for _ in 0..5 {
            assert!(!guard.is_loop("search", &k));
            guard.record("search", &k);
        }
    }

    #[test]
    fn flags_three_identical_in_row_at_window() {
        let mut guard = LoopGuard::new();
        let k = key("search", &json!({"pattern": "foo"}));
        // Fill window with 5 identical, 6th should flag.
        for _ in 0..5 {
            guard.record("search", &k);
        }
        assert!(guard.is_loop("search", &k));
    }

    #[test]
    fn flags_alternating_pair_loop() {
        let mut guard = LoopGuard::new();
        let a = key("search", &json!({"pattern": "A"}));
        let b = key("search", &json!({"pattern": "B"}));
        // Alternate: A B A B A B — only 2 unique in window of 6.
        for _ in 0..3 {
            guard.record("search", &a);
            guard.record("search", &b);
        }
        // Next call (either A or B) should flag since window already has ≤2 unique.
        assert!(guard.is_loop("search", &a));
        assert!(guard.is_loop("search", &b));
    }

    #[test]
    fn no_flag_with_diverse_calls() {
        let mut guard = LoopGuard::new();
        let calls: Vec<(&str, serde_json::Value)> = vec![
            ("search", json!({"pattern": "A"})),
            ("read_file", json!({"path": "a.rs"})),
            ("search", json!({"pattern": "B"})),
            ("repo_map", json!({"action": "map"})),
            ("search", json!({"pattern": "C"})),
            ("read_file", json!({"path": "b.rs"})),
        ];
        for (name, args) in &calls {
            let k = key(name, args);
            assert!(!guard.is_loop(name, &k));
            guard.record(name, &k);
        }
    }

    #[test]
    fn reset_on_mutating_tool_breaks_loop() {
        let mut guard = LoopGuard::new();
        let k = key("search", &json!({"pattern": "foo"}));
        // Fill window with identical calls.
        for _ in 0..6 {
            guard.record("search", &k);
        }
        assert!(guard.is_loop("search", &k));

        // Mutating tool resets the guard.
        assert!(LoopGuard::is_mutating("edit_file"));
        guard.reset();
        assert!(!guard.is_loop("search", &k));
    }

    #[test]
    fn window_slides_correctly() {
        let mut guard = LoopGuard::new();
        let a = key("search", &json!({"pattern": "A"}));
        let b = key("search", &json!({"pattern": "B"}));
        let c = key("search", &json!({"pattern": "C"}));

        // Fill with diverse calls.
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &c);
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &c);
        // 3 unique in window — no flag.
        assert!(!guard.is_loop("search", &a));

        // Now slide: add more A's until B and C fall out of window.
        guard.record("search", &a);
        guard.record("search", &a);
        guard.record("search", &a);
        // Window is now [B, C, A, A, A, A] → 3 unique. Still no flag.
        assert!(!guard.is_loop("search", &a));

        guard.record("search", &a);
        guard.record("search", &a);
        // Window is now [C, A, A, A, A, A] → 2 unique. Flag!
        assert!(guard.is_loop("search", &a));
    }

    #[test]
    fn mutating_tools_list() {
        assert!(LoopGuard::is_mutating("edit_file"));
        assert!(LoopGuard::is_mutating("create_file"));
        assert!(LoopGuard::is_mutating("git"));
        assert!(!LoopGuard::is_mutating("search"));
        assert!(!LoopGuard::is_mutating("read_file"));
        assert!(!LoopGuard::is_mutating("repo_map"));
    }

    #[test]
    fn failed_mutating_tool_does_not_reset_window_and_triggers_loop() {
        let mut guard = LoopGuard::new();
        let args = json!({"file_path": "src/foo.rs", "content": "x"});
        let k = key("create_file", &args);
        for _ in 0..5 {
            guard.record("create_file", &k);
            guard.record_outcome("create_file", &args, true);
        }
        // Must trigger both consecutive target error check and sliding window check!
        assert!(guard.is_loop("create_file", &k));
        assert!(guard.check_call("create_file", &args).is_some());
    }

    #[test]
    fn consecutive_tweaked_edit_failures_nudge_unless_read_intervenes() {
        let mut guard = LoopGuard::new();
        for i in 1..=3 {
            let args = json!({
                "file_path": "src/lib.rs",
                "edits": [{"search_string": format!("bad_{i}"), "replace_string": "ok"}]
            });
            assert!(guard.check_call("edit_file", &args).is_none());
            let k = key("edit_file", &args);
            guard.record("edit_file", &k);
            guard.record_outcome("edit_file", &args, true);
        }

        // 4th blind attempt with brand-new tweaked args is blocked!
        let attempt4 = json!({
            "file_path": "src/lib.rs",
            "edits": [{"search_string": "bad_4", "replace_string": "ok"}]
        });
        let nudge = guard.check_call("edit_file", &attempt4).unwrap();
        assert!(nudge.contains("failed 3 times in a row on `src/lib.rs`"));

        // Reading the file clears `blind_errors`, allowing a genuine fix attempt!
        let mut guard2 = LoopGuard::new();
        for i in 1..=3 {
            let args = json!({
                "file_path": "src/lib.rs",
                "edits": [{"search_string": format!("bad_{i}"), "replace_string": "ok"}]
            });
            guard2.record("edit_file", &key("edit_file", &args));
            guard2.record_outcome("edit_file", &args, true);
        }
        let read_args = json!({"file_path": "src/lib.rs", "start_line": 1, "end_line": 50});
        guard2.record("read_file", &key("read_file", &read_args));
        guard2.record_outcome("read_file", &read_args, false);

        assert!(guard2.check_call("edit_file", &attempt4).is_none());
        // Once the edit succeeds, streaks and window reset cleanly.
        guard2.record_outcome("edit_file", &attempt4, false);
        assert!(guard2.check_call("edit_file", &attempt4).is_none());
    }
}
