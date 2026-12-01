//! Deterministic loop detection for repeated tool calls.
//!
//! Tracks a sliding window of recent `(tool_name, canonical_params)` pairs.
//! When the number of *unique* calls in the window drops to ≤ 2 over a window
//! of 6, the model is likely stuck in a repetition loop (either calling the
//! same tool identically, or alternating between two calls).
//!
//! The guard is reset when a state-mutating tool (e.g. `edit_file`,
//! `create_file`) executes, since repeating reads after a mutation is
//! legitimate.

use std::collections::VecDeque;

/// Number of recent calls to consider for diversity analysis.
const WINDOW_SIZE: usize = 6;
/// If unique call count in the window drops to or below this, flag a loop.
const MAX_UNIQUE: usize = 2;

/// Tools that mutate state and should reset the loop guard.
const MUTATING_TOOLS: &[&str] = &[
    "edit_file",
    "create_file",
    "fs",
    "git",
    "cargo",
];

#[derive(Debug, Default)]
pub struct LoopGuard {
    recent: VecDeque<(String, String)>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Check whether the given call would trigger a loop flag *if recorded now*.
    /// Does NOT record the call — call [`record`] separately after deciding to proceed.
    pub fn is_loop(&self, name: &str, params: &str) -> bool {
        // Simulate adding this call to the window.
        let mut window: Vec<(String, String)> = self.recent.iter().cloned().collect();
        window.push((name.to_string(), params.to_string()));
        if window.len() > WINDOW_SIZE {
            window.drain(..window.len() - WINDOW_SIZE);
        }

        // Need at least WINDOW_SIZE calls to make a meaningful diversity check.
        if window.len() < WINDOW_SIZE {
            return false;
        }

        let unique: std::collections::HashSet<&(String, String)> =
            window.iter().collect();
        unique.len() <= MAX_UNIQUE
    }

    /// Record a tool call in the sliding window.
    pub fn record(&mut self, name: &str, params: &str) {
        self.recent.push_back((name.to_string(), params.to_string()));
        if self.recent.len() > WINDOW_SIZE {
            self.recent.pop_front();
        }
    }

    /// Reset the guard (called when a mutating tool executes).
    pub fn reset(&mut self) {
        self.recent.clear();
    }

    /// Returns `true` if the given tool name is considered state-mutating.
    pub fn is_mutating(name: &str) -> bool {
        MUTATING_TOOLS.contains(&name)
    }

    /// Canonical key for a call: tool name + sorted JSON params.
    pub fn call_key(name: &str, args: &serde_json::Value) -> String {
        // Use the already-serialized form; serde_json::Value preserves insertion
        // order from deserialization which is deterministic for the same input.
        format!("{name}:{args}")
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
}
