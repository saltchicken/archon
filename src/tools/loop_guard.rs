//! Deterministic loop detection for repeated tool calls and consecutive
//! target-specific edit/write failures.
//!
//! Tracks three complementary signals:
//! 1. Exact consecutive identical calls: repeating the exact same
//!    `(tool_name, canonical_params)` 3 times in a row without an intervening
//!    mutating success is flagged immediately.
//! 2. A sliding window of recent `(tool_name, canonical_params)` pairs. When
//!    the number of *unique* calls in the window drops to ≤ 2 over a window of
//!    6, the model is stuck in an alternating repetition loop (e.g. `A/B/A/B/A/B`).
//! 3. Per-`(tool_name, target)` consecutive error streaks. Models often tweak
//!    a broken `edit_file` / `create_file` slightly on each retry (evading
//!    exact-param matching). Blocking after repeated failures on the same file
//!    forces the model to re-read or decompose the edit instead of guessing.
//!
//! Escalation:
//! - On a first intervention, LoopGuard returns [`LoopGuardAction::Nudge`] and
//!   clears the sliding window so a genuine recovery call to a *different* tool
//!   is never false-positive blocked, while remembering the blocked loop key(s)
//!   and incrementing `nudges_since_progress`.
//! - If the model immediately repeats a blocked key on the next call, it gets
//!   zero free retries: LoopGuard escalates straight to a final warning, and
//!   after `MAX_NUDGES_BEFORE_ABORT` nudges without mutating progress it
//!   returns [`LoopGuardAction::Abort`] so the engine hard-stops the turn (and
//!   aborts any active workflow) instead of spinning forever.
//!
//! Notably, mutating tools (`edit_file`, `create_file`, etc.) only reset the
//! guard when they **succeed** (`!is_error`)—a failed edit did not mutate
//! workspace state and must still be subject to loop detection.

use std::collections::{HashMap, HashSet, VecDeque};

/// Number of recent calls to consider for alternating-loop diversity analysis.
const WINDOW_SIZE: usize = 6;
/// If unique call count in the window drops to or below this, flag a loop.
const MAX_UNIQUE: usize = 2;
/// Repeating the exact same `(tool, params)` this many times in a row triggers
/// LoopGuard (i.e. 2 identical consecutive calls are allowed; the 3rd is blocked).
const MAX_CONSECUTIVE_IDENTICAL: usize = 3;
/// Consecutive errors on the same `(tool, target)` without an intervening read
/// before nudging the model to stop guessing.
const MAX_BLIND_TARGET_ERRORS: usize = 3;
/// Hard cap on consecutive errors on the same `(tool, target)` even when the
/// model re-reads the file between failed attempts.
const MAX_TOTAL_TARGET_ERRORS: usize = 5;
/// Maximum soft nudges before LoopGuard escalates to a hard turn abort.
/// Level 1 = gentle nudge, Level 2 = final warning, Level 3+ = hard abort.
const MAX_NUDGES_BEFORE_ABORT: usize = 2;

/// Tools that mutate state and should reset the loop guard *upon success*.
const MUTATING_TOOLS: &[&str] = &["edit_file", "create_file", "fs", "git", "cargo", "lua"];
/// Tools that inspect file content and clear the "blind retry" streak for a target.
const READ_TOOLS: &[&str] = &["read_file", "search", "repo_map", "dotfiles", "skill"];

/// Decision returned by [`LoopGuard::check_call`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopGuardAction {
    /// Proceed normally with the tool call.
    Allow,
    /// Block this call, return the corrective nudge as the tool result, and
    /// let the model try a different approach on the next turn.
    Nudge(String),
    /// Hard-stop the turn (and abort any active workflow) because the model
    /// kept looping after repeated warnings.
    Abort(String),
}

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
    /// Canonical call keys involved in the most recently nudged loop. Cleared
    /// once the model succeeds on a *different* call (or on `reset()`).
    last_nudged_keys: HashSet<String>,
    /// Number of nudges issued in this turn since the last successful mutating
    /// tool call. Used to escalate from nudge → final warning → hard abort.
    nudges_since_progress: usize,
}

impl LoopGuard {
    /// Returns `true` if the incoming `(name, params)` would be the
    /// [`MAX_CONSECUTIVE_IDENTICAL`]-th identical call in a row.
    fn is_consecutive_identical(&self, name: &str, params: &str) -> bool {
        let needed = MAX_CONSECUTIVE_IDENTICAL.saturating_sub(1);
        if needed == 0 || self.recent.len() < needed {
            return false;
        }
        self.recent
            .iter()
            .rev()
            .take(needed)
            .all(|(n, p)| n == name && p == params)
    }

    /// Returns `true` if appending `(name, params)` produces a [`WINDOW_SIZE`]
    /// sliding window with `<= MAX_UNIQUE` unique calls (catches alternating
    /// `A/B/A/B/A/B` loops).
    fn is_window_loop(&self, name: &str, params: &str) -> bool {
        let mut window: Vec<(String, String)> = self.recent.iter().cloned().collect();
        window.push((name.to_string(), params.to_string()));
        if window.len() > WINDOW_SIZE {
            window.drain(..window.len() - WINDOW_SIZE);
        }

        if window.len() < WINDOW_SIZE {
            return false;
        }

        let unique: HashSet<&(String, String)> = window.iter().collect();
        unique.len() <= MAX_UNIQUE
    }

    /// Check whether the given call would trigger either consecutive-identical
    /// or alternating sliding-window loop detection *if recorded now*.
    /// Does NOT record the call — call [`record`] separately after deciding to proceed.
    pub fn is_loop(&self, name: &str, params: &str) -> bool {
        self.is_consecutive_identical(name, params) || self.is_window_loop(name, params)
    }

    /// Check target-error streaks, immediate post-nudge repeats, and exact or
    /// alternating call loops, returning whether to allow, nudge, or hard-abort.
    pub fn check_call(&self, name: &str, args: &serde_json::Value) -> LoopGuardAction {
        if name == "ask_user" {
            return LoopGuardAction::Allow;
        }

        if let Some(target) = Self::extract_target(name, args)
            && let Some(streak) = self.target_errors.get(&(name.to_string(), target.clone()))
            && (streak.blind_errors >= MAX_BLIND_TARGET_ERRORS
                || streak.total_errors >= MAX_TOTAL_TARGET_ERRORS)
        {
            return self.escalate_target_error(name, &target, streak.total_errors);
        }

        let key = Self::call_key(name, args);
        if self.last_nudged_keys.contains(&key) {
            return self.escalate_repetition(name, true);
        }

        if self.is_loop(name, &key) {
            return self.escalate_repetition(name, false);
        }

        LoopGuardAction::Allow
    }

    fn escalate_target_error(
        &self,
        name: &str,
        target: &str,
        total_errors: usize,
    ) -> LoopGuardAction {
        if self.nudges_since_progress >= MAX_NUDGES_BEFORE_ABORT {
            return LoopGuardAction::Abort(format!(
                "LoopGuard aborted turn: `{name}` kept failing on `{target}` after {} warnings.",
                self.nudges_since_progress
            ));
        }

        let guidance = if name == "read_file" {
            "Stop repeating the same failing `read_file` call: verify the path with `search` or `repo_map` (`action: \"tree\"`), or proceed to a different step."
        } else {
            "Stop guessing parameters: call `read_file` with a targeted `[start_line, end_line]` \
             around the exact region first, apply smaller single-hunk edits with exact text, \
             or use `create_file` with `overwrite: true` if rewriting most of the file."
        };

        if self.nudges_since_progress > 0 {
            LoopGuardAction::Nudge(format!(
                "⚠️ LoopGuard (FINAL WARNING): `{name}` has failed {total_errors} times in a row on `{target}`. \
                 {guidance} Do NOT keep retrying this or the turn will be aborted."
            ))
        } else {
            LoopGuardAction::Nudge(format!(
                "⚠️ LoopGuard: `{name}` has failed {total_errors} times in a row on `{target}`. {guidance}"
            ))
        }
    }

    fn escalate_repetition(&self, name: &str, immediate_repeat: bool) -> LoopGuardAction {
        if self.nudges_since_progress >= MAX_NUDGES_BEFORE_ABORT {
            return LoopGuardAction::Abort(format!(
                "LoopGuard aborted turn: repeated `{name}` loop persisted after {} warnings.",
                self.nudges_since_progress
            ));
        }

        if self.nudges_since_progress > 0 {
            let detail = if immediate_repeat {
                format!("You repeated `{name}` with the same parameters right after being warned.")
            } else {
                format!(
                    "You've entered another repetition loop calling `{name}` with the same parameters."
                )
            };
            return LoopGuardAction::Nudge(format!(
                "⚠️ LoopGuard (FINAL WARNING): {detail} \
                 Do NOT call `{name}` with these arguments again — take a different action or write your final response now, \
                 or this turn will be aborted."
            ));
        }

        let advice = if name == "read_file" {
            "That file content is already in context. Read a different file/line range, take your next required action, or finish your response."
        } else {
            "The result will be identical to what you already have in context. Stop repeating and take a different action or proceed to your next step."
        };
        LoopGuardAction::Nudge(format!(
            "⚠️ LoopGuard: You've been calling `{name}` repeatedly with the same parameters. {advice}"
        ))
    }

    /// Update guard state after emitting a [`LoopGuardAction::Nudge`]:
    /// - Records the offending loop key(s) in `last_nudged_keys` so repeating
    ///   them immediately gets zero free retries.
    /// - Increments `nudges_since_progress` so persistent loops escalate to
    ///   [`LoopGuardAction::Abort`].
    /// - Clears `recent` so a genuine recovery call to a *different* tool is
    ///   never false-positive blocked by stale window history.
    pub fn clear_after_nudge(&mut self, name: &str, args: &serde_json::Value) {
        let key = Self::call_key(name, args);
        let is_window =
            !self.is_consecutive_identical(name, &key) && self.is_window_loop(name, &key);

        if is_window {
            // Capture only the <= MAX_UNIQUE keys in the alternating window.
            let skip = self.recent.len().saturating_sub(WINDOW_SIZE - 1);
            for (_, recent_key) in self.recent.iter().skip(skip) {
                self.last_nudged_keys.insert(recent_key.clone());
            }
        }
        self.last_nudged_keys.insert(key);
        self.nudges_since_progress += 1;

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
    /// - Successful mutating calls reset the sliding window, clear error streaks,
    ///   and reset nudge escalation state (real progress was made).
    /// - Successful non-mutating calls to a key outside `last_nudged_keys` clear
    ///   `last_nudged_keys` (the model broke out of the immediate loop).
    /// - Successful read calls clear the `blind_errors` counter on the inspected file
    ///   so a legitimate `edit_file (err) -> read_file (ok) -> edit_file (fixed)` flow
    ///   is never blocked prematurely.
    /// - Failed calls increment the `(tool, target)` error streak and do NOT reset
    ///   the sliding window or escalation state (workspace state was not mutated).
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
            self.last_nudged_keys.clear();
            self.nudges_since_progress = 0;
            if let Some(t) = target {
                self.target_errors
                    .retain(|(_, existing_t), _| existing_t != &t);
            } else {
                self.target_errors.clear();
            }
            return;
        }

        let key = Self::call_key(name, args);
        if !self.last_nudged_keys.is_empty() && !self.last_nudged_keys.contains(&key) {
            self.last_nudged_keys.clear();
        }

        if READ_TOOLS.contains(&name) {
            let targets = Self::extract_targets(name, args);
            if targets.is_empty() || targets.iter().any(String::is_empty) {
                for streak in self.target_errors.values_mut() {
                    streak.blind_errors = 0;
                }
            } else {
                for ((_, existing_t), streak) in &mut self.target_errors {
                    if targets.iter().any(|t| t == existing_t) {
                        streak.blind_errors = 0;
                    }
                }
            }
        }
    }

    /// Reset the guard completely (e.g. on a new user turn or turn cancellation).
    pub fn reset(&mut self) {
        self.recent.clear();
        self.target_errors.clear();
        self.last_nudged_keys.clear();
        self.nudges_since_progress = 0;
    }

    /// Returns `true` if the given tool name is considered state-mutating.
    pub fn is_mutating(name: &str) -> bool {
        MUTATING_TOOLS.contains(&name)
    }

    /// Canonical key for a call: tool name + serialized JSON params.
    pub fn call_key(name: &str, args: &serde_json::Value) -> String {
        format!("{name}:{args}")
    }

    fn normalize_target_str(raw: &str) -> Option<String> {
        let trimmed = raw.trim().trim_start_matches("./");
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }

    fn collect_files_targets(val: &serde_json::Value, out: &mut Vec<String>) {
        match val {
            serde_json::Value::Array(items) => {
                for item in items {
                    Self::collect_files_targets(item, out);
                }
            }
            serde_json::Value::Object(map) => {
                for key in ["file_path", "path"] {
                    if let Some(s) = map.get(key).and_then(serde_json::Value::as_str)
                        && let Some(t) = Self::normalize_target_str(s)
                    {
                        if !out.contains(&t) {
                            out.push(t);
                        }
                        break;
                    }
                }
            }
            serde_json::Value::String(s) => {
                let trimmed = s.trim();
                if ((trimmed.starts_with('[') && trimmed.ends_with(']'))
                    || (trimmed.starts_with('{') && trimmed.ends_with('}')))
                    && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed)
                    && matches!(
                        parsed,
                        serde_json::Value::Array(_) | serde_json::Value::Object(_)
                    )
                {
                    Self::collect_files_targets(&parsed, out);
                } else if let Some(t) = Self::normalize_target_str(s)
                    && !out.contains(&t)
                {
                    out.push(t);
                }
            }
            _ => {}
        }
    }

    fn extract_targets(name: &str, args: &serde_json::Value) -> Vec<String> {
        let Some(obj) = args.as_object() else {
            return Vec::new();
        };
        if name == "read_file" {
            let mut targets = Vec::new();
            if let Some(files_val) = obj.get("files") {
                Self::collect_files_targets(files_val, &mut targets);
            } else {
                for key in ["file_path", "path"] {
                    if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str)
                        && let Some(t) = Self::normalize_target_str(val)
                    {
                        targets.push(t);
                        break;
                    }
                }
            }
            return targets;
        }
        let mut targets = Vec::new();
        for key in ["file_path", "path", "target_path", "name"] {
            if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str)
                && let Some(t) = Self::normalize_target_str(val)
            {
                targets.push(t);
                break;
            }
        }
        if targets.is_empty() && matches!(name, "search" | "repo_map") {
            targets.push(String::new());
        }
        targets
    }

    fn extract_target(name: &str, args: &serde_json::Value) -> Option<String> {
        let targets = Self::extract_targets(name, args);
        match targets.as_slice() {
            [] => None,
            [single] => Some(single.clone()),
            many => Some(many.join(", ")),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    fn key(name: &str, args: &serde_json::Value) -> String {
        LoopGuard::call_key(name, args)
    }

    #[test]
    fn allows_two_identical_calls_flags_third_consecutive() {
        let mut guard = LoopGuard::default();
        let k = key("search", &json!({"pattern": "foo"}));
        // First 2 identical calls are allowed.
        for _ in 0..2 {
            assert!(!guard.is_loop("search", &k));
            guard.record("search", &k);
        }
        // 3rd identical call in a row triggers loop detection immediately.
        assert!(guard.is_loop("search", &k));
    }

    #[test]
    fn flags_alternating_pair_loop() {
        let mut guard = LoopGuard::default();
        let a = key("search", &json!({"pattern": "A"}));
        let b = key("search", &json!({"pattern": "B"}));
        // Alternate: A B A B A — 5 calls, below window threshold, not consecutive.
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &a);
        guard.record("search", &b);
        assert!(!guard.is_loop("search", &a));
        guard.record("search", &a);
        // 6th call (B) completes window [A, B, A, B, A, B] -> ≤2 unique -> flag!
        assert!(guard.is_loop("search", &b));
    }

    #[test]
    fn no_flag_with_diverse_calls() {
        let mut guard = LoopGuard::default();
        let calls: Vec<(&str, serde_json::Value)> = vec![
            ("search", json!({"pattern": "A"})),
            ("read_file", json!({"files": [{"file_path": "a.rs"}]})),
            ("search", json!({"pattern": "B"})),
            ("repo_map", json!({"action": "map"})),
            ("search", json!({"pattern": "C"})),
            ("read_file", json!({"files": [{"file_path": "b.rs"}]})),
        ];
        for (name, args) in &calls {
            let k = key(name, args);
            assert!(!guard.is_loop(name, &k));
            guard.record(name, &k);
        }
    }

    #[test]
    fn reset_on_mutating_tool_breaks_loop() {
        let mut guard = LoopGuard::default();
        let k = key("search", &json!({"pattern": "foo"}));
        for _ in 0..2 {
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
        let mut guard = LoopGuard::default();
        let a = key("search", &json!({"pattern": "A"}));
        let b = key("search", &json!({"pattern": "B"}));
        let c = key("search", &json!({"pattern": "C"}));

        // Fill with diverse calls: [A, B, C, A, B, C].
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &c);
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &c);
        // 3 unique in window — no flag.
        assert!(!guard.is_loop("search", &a));

        // Alternate A/B until C falls out of the 6-call window.
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &a);
        guard.record("search", &b);
        // Window with candidate A is [C, A, B, A, B, A] → 3 unique. Still no flag.
        assert!(!guard.is_loop("search", &a));

        guard.record("search", &a);
        // Window with candidate B is [A, B, A, B, A, B] → 2 unique. Flag!
        assert!(guard.is_loop("search", &b));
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
        let mut guard = LoopGuard::default();
        let args = json!({"file_path": "src/foo.rs", "content": "x"});
        let k = key("create_file", &args);
        for _ in 0..5 {
            guard.record("create_file", &k);
            guard.record_outcome("create_file", &args, true);
        }
        // Must trigger both consecutive target error check and loop check!
        assert!(guard.is_loop("create_file", &k));
        assert!(matches!(
            guard.check_call("create_file", &args),
            LoopGuardAction::Nudge(_)
        ));
    }

    #[test]
    fn consecutive_tweaked_edit_failures_nudge_unless_read_intervenes() {
        let mut guard = LoopGuard::default();
        for i in 1..=3 {
            let args = json!({
                "file_path": "src/lib.rs",
                "edits": [{"search_string": format!("bad_{i}"), "replace_string": "ok"}]
            });
            assert_eq!(guard.check_call("edit_file", &args), LoopGuardAction::Allow);
            let k = key("edit_file", &args);
            guard.record("edit_file", &k);
            guard.record_outcome("edit_file", &args, true);
        }

        // 4th blind attempt with brand-new tweaked args is blocked!
        let attempt4 = json!({
            "file_path": "src/lib.rs",
            "edits": [{"search_string": "bad_4", "replace_string": "ok"}]
        });
        match guard.check_call("edit_file", &attempt4) {
            LoopGuardAction::Nudge(nudge) => {
                assert!(nudge.contains("failed 3 times in a row on `src/lib.rs`"));
            }
            other => panic!("expected Nudge, got {other:?}"),
        }

        // Reading the file clears `blind_errors`, allowing a genuine fix attempt!
        let mut guard2 = LoopGuard::default();
        for i in 1..=3 {
            let args = json!({
                "file_path": "src/lib.rs",
                "edits": [{"search_string": format!("bad_{i}"), "replace_string": "ok"}]
            });
            guard2.record("edit_file", &key("edit_file", &args));
            guard2.record_outcome("edit_file", &args, true);
        }
        let read_args =
            json!({"files": [{"file_path": "src/lib.rs", "start_line": 1, "end_line": 50}]});
        guard2.record("read_file", &key("read_file", &read_args));
        guard2.record_outcome("read_file", &read_args, false);

        assert_eq!(
            guard2.check_call("edit_file", &attempt4),
            LoopGuardAction::Allow
        );
        // Once the edit succeeds, streaks and window reset cleanly.
        guard2.record_outcome("edit_file", &attempt4, false);
        assert_eq!(
            guard2.check_call("edit_file", &attempt4),
            LoopGuardAction::Allow
        );
    }

    #[test]
    fn read_file_loop_escalates_immediately_to_final_warning_then_abort() {
        let mut guard = LoopGuard::default();
        let args =
            json!({"files": [{"file_path": "src/shape.rs", "start_line": 1, "end_line": 8}]});
        let k = key("read_file", &args);

        // Calls 1 & 2 succeed normally.
        for _ in 0..2 {
            assert_eq!(guard.check_call("read_file", &args), LoopGuardAction::Allow);
            guard.record("read_file", &k);
            guard.record_outcome("read_file", &args, false);
        }

        // Call 3: first nudge — must NOT suggest calling `read_file` again.
        match guard.check_call("read_file", &args) {
            LoopGuardAction::Nudge(msg) => {
                assert!(!msg.contains("inspect the exact lines with `read_file`"));
                assert!(!msg.contains("FINAL WARNING"));
            }
            other => panic!("expected first Nudge, got {other:?}"),
        }
        guard.clear_after_nudge("read_file", &args);

        // Call 4 (immediate repeat): zero free retries — escalates straight to FINAL WARNING.
        match guard.check_call("read_file", &args) {
            LoopGuardAction::Nudge(msg) => {
                assert!(msg.contains("FINAL WARNING"), "got: {msg}");
            }
            other => panic!("expected FINAL WARNING Nudge, got {other:?}"),
        }
        guard.clear_after_nudge("read_file", &args);

        // Call 5 (still repeating after final warning): hard Abort.
        match guard.check_call("read_file", &args) {
            LoopGuardAction::Abort(msg) => {
                assert!(msg.contains("aborted"), "got: {msg}");
                assert!(msg.contains("read_file"), "got: {msg}");
            }
            other => panic!("expected Abort, got {other:?}"),
        }
    }

    #[test]
    fn recovery_call_after_nudge_is_allowed_and_clears_blocked_keys() {
        let mut guard = LoopGuard::default();
        let read_args =
            json!({"files": [{"file_path": "src/shape.rs", "start_line": 1, "end_line": 8}]});
        let read_key = key("read_file", &read_args);
        let other_args =
            json!({"files": [{"file_path": "src/config.rs", "start_line": 1, "end_line": 20}]});
        let other_key = key("read_file", &other_args);

        // Unrelated earlier call before the loop starts.
        guard.record("read_file", &other_key);
        guard.record_outcome("read_file", &other_args, false);

        // Trigger consecutive loop on `shape.rs`.
        for _ in 0..2 {
            guard.record("read_file", &read_key);
            guard.record_outcome("read_file", &read_args, false);
        }
        assert!(matches!(
            guard.check_call("read_file", &read_args),
            LoopGuardAction::Nudge(_)
        ));
        guard.clear_after_nudge("read_file", &read_args);

        // Unrelated earlier call `config.rs` must NOT have been tainted as a blocked key.
        assert_eq!(
            guard.check_call("read_file", &other_args),
            LoopGuardAction::Allow
        );

        // A genuinely different recovery call (e.g. `review_verdict`) is allowed and clears `last_nudged_keys`.
        let verdict_args = json!({"critical": 0, "high": 0, "medium": 0, "low": 0, "nit": 0});
        let verdict_key = key("review_verdict", &verdict_args);
        assert_eq!(
            guard.check_call("review_verdict", &verdict_args),
            LoopGuardAction::Allow
        );
        guard.record("review_verdict", &verdict_key);
        guard.record_outcome("review_verdict", &verdict_args, false);

        // After a successful different call, a single read of `shape.rs` is allowed again.
        assert_eq!(
            guard.check_call("read_file", &read_args),
            LoopGuardAction::Allow
        );
    }

    #[test]
    fn alternating_loop_blocks_both_keys_immediately_after_nudge() {
        let mut guard = LoopGuard::default();
        let a_args = json!({"pattern": "A"});
        let b_args = json!({"pattern": "B"});
        let c_args = json!({"pattern": "C"});
        let a = key("search", &a_args);
        let b = key("search", &b_args);

        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &a);
        guard.record("search", &b);
        guard.record("search", &a);

        // 6th call (B) triggers Nudge #1.
        assert!(matches!(
            guard.check_call("search", &b_args),
            LoopGuardAction::Nudge(_)
        ));
        guard.clear_after_nudge("search", &b_args);

        // Immediately retrying EITHER A or B is caught with zero free retries!
        assert!(matches!(
            guard.check_call("search", &a_args),
            LoopGuardAction::Nudge(msg) if msg.contains("FINAL WARNING")
        ));
        assert!(matches!(
            guard.check_call("search", &b_args),
            LoopGuardAction::Nudge(msg) if msg.contains("FINAL WARNING")
        ));

        // Calling a genuinely different C is allowed.
        assert_eq!(guard.check_call("search", &c_args), LoopGuardAction::Allow);
    }

    #[test]
    fn successful_mutating_tool_resets_nudge_budget() {
        let mut guard = LoopGuard::default();
        let read_args =
            json!({"files": [{"file_path": "src/shape.rs", "start_line": 1, "end_line": 8}]});
        let read_key = key("read_file", &read_args);
        let edit_args = json!({"file_path": "src/shape.rs", "edits": []});
        let edit_key = key("edit_file", &edit_args);

        // Burn both nudges (1 gentle + 1 final warning).
        for _ in 0..2 {
            guard.record("read_file", &read_key);
        }
        assert!(matches!(
            guard.check_call("read_file", &read_args),
            LoopGuardAction::Nudge(_)
        ));
        guard.clear_after_nudge("read_file", &read_args);
        assert!(matches!(
            guard.check_call("read_file", &read_args),
            LoopGuardAction::Nudge(_)
        ));
        guard.clear_after_nudge("read_file", &read_args);

        // Model recovers by making a successful edit -> resets budget back to 0.
        assert_eq!(
            guard.check_call("edit_file", &edit_args),
            LoopGuardAction::Allow
        );
        guard.record("edit_file", &edit_key);
        guard.record_outcome("edit_file", &edit_args, false);

        // Now a fresh loop later starts back at level-1 Nudge (not Abort).
        for _ in 0..2 {
            guard.record("read_file", &read_key);
        }
        match guard.check_call("read_file", &read_args) {
            LoopGuardAction::Nudge(msg) => assert!(!msg.contains("FINAL WARNING")),
            other => panic!("expected fresh level-1 Nudge after mutating progress, got {other:?}"),
        }
    }

    #[test]
    fn multi_file_read_clears_blind_errors_only_for_read_targets() {
        let mut guard = LoopGuard::default();
        // Accumulate 3 blind edit failures on both `src/a.rs` and `src/c.rs`.
        for file in ["src/a.rs", "src/c.rs"] {
            for i in 1..=3 {
                let args = json!({
                    "file_path": file,
                    "edits": [{"search_string": format!("bad_{i}"), "replace_string": "ok"}]
                });
                guard.record("edit_file", &key("edit_file", &args));
                guard.record_outcome("edit_file", &args, true);
            }
        }

        // Batch-read `src/a.rs` and `src/b.rs` (NOT `src/c.rs`).
        let batch_read = json!({
            "files": [
                { "file_path": "./src/a.rs", "start_line": 1, "end_line": 20 },
                "src/b.rs"
            ]
        });
        guard.record("read_file", &key("read_file", &batch_read));
        guard.record_outcome("read_file", &batch_read, false);

        // `src/a.rs` blind errors cleared -> edit allowed.
        let retry_a = json!({
            "file_path": "src/a.rs",
            "edits": [{"search_string": "fixed", "replace_string": "ok"}]
        });
        assert_eq!(
            guard.check_call("edit_file", &retry_a),
            LoopGuardAction::Allow
        );

        // `src/c.rs` was NOT in the batch -> still nudged!
        let retry_c = json!({
            "file_path": "src/c.rs",
            "edits": [{"search_string": "still_blind", "replace_string": "ok"}]
        });
        assert!(matches!(
            guard.check_call("edit_file", &retry_c),
            LoopGuardAction::Nudge(msg) if msg.contains("src/c.rs")
        ));
    }

    #[test]
    fn multi_file_read_failure_tracks_target_error_streak() {
        let mut guard = LoopGuard::default();
        for i in 1..=3 {
            let args = json!({
                "files": [
                    { "file_path": "missing_a.rs", "start_line": i },
                    { "file_path": "missing_b.rs" }
                ]
            });
            assert_eq!(guard.check_call("read_file", &args), LoopGuardAction::Allow);
            guard.record("read_file", &key("read_file", &args));
            guard.record_outcome("read_file", &args, true);
        }

        let attempt4 = json!({
            "files": [
                { "file_path": "missing_a.rs", "start_line": 4 },
                { "file_path": "missing_b.rs" }
            ]
        });
        assert!(matches!(
            guard.check_call("read_file", &attempt4),
            LoopGuardAction::Nudge(msg) if msg.contains("missing_a.rs, missing_b.rs")
        ));
    }

    #[test]
    fn legacy_single_file_read_file_preserves_target_tracking() {
        let mut guard = LoopGuard::default();
        let edit_other = json!({"file_path": "src/other.rs", "edits": []});
        let legacy_read = json!({"file_path": "src/a.rs"});
        let legacy_alias = json!({"path": "src/a.rs"});

        assert_eq!(
            LoopGuard::extract_target("read_file", &legacy_read),
            Some("src/a.rs".into())
        );
        assert_eq!(
            LoopGuard::extract_target("read_file", &legacy_alias),
            Some("src/a.rs".into())
        );

        // Failing edits on `src/other.rs` must keep their `blind_errors` when
        // reading a different file via the legacy shape.
        guard.record_outcome("edit_file", &edit_other, true);
        guard.record_outcome("read_file", &legacy_read, false);
        assert_eq!(
            guard
                .target_errors
                .get(&("edit_file".to_string(), "src/other.rs".to_string()))
                .map(|s| s.blind_errors),
            Some(1)
        );

        // Failing legacy `read_file` must increment error tracking for that file.
        guard.record_outcome("read_file", &legacy_alias, true);
        assert_eq!(
            guard
                .target_errors
                .get(&("read_file".to_string(), "src/a.rs".to_string()))
                .map(|s| s.total_errors),
            Some(1)
        );
    }
}
