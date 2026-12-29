//! Built-in voice-to-text pipeline backed by local Earshot VAD, `cpal`
//! microphone capture, and a `speaches` (OpenAI-compatible Whisper) STT server.

pub mod cli;
pub mod controller;
pub mod mic;
pub mod resample;
pub mod stt;
pub mod vad;
pub mod wav;

pub use controller::{VoiceEvent, VoiceHandle, VoiceSessionOptions, VoiceState};
pub use mic::MicCapture;
pub use stt::SpeachesClient;
pub use vad::{VadAction, VadConfig, VadSegmenter};

/// Applies an optional `@<skill>` prefix to `text` (trimming surrounding whitespace).
pub fn format_with_skill(text: &str, skill: Option<&str>) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    match skill.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => {
            let clean = name.strip_prefix('@').unwrap_or(name);
            format!("@{clean} {trimmed}")
        }
        None => trimmed.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_with_skill_prepends_at_prefix() {
        assert_eq!(
            format_with_skill("  fix the tests  ", Some("feature")),
            "@feature fix the tests"
        );
        assert_eq!(
            format_with_skill("refactor parser", Some("@refactor")),
            "@refactor refactor parser"
        );
        assert_eq!(format_with_skill("hello", None), "hello");
        assert_eq!(format_with_skill("hello", Some("   ")), "hello");
        assert_eq!(format_with_skill("   ", Some("feature")), "");
    }
}
