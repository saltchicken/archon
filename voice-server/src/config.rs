use std::path::{Path, PathBuf};

/// Default Whisper GGML model filename (matches Archon's existing model layout).
pub const DEFAULT_WHISPER_MODEL_FILE: &str = "ggml-large-v3-turbo.bin";

/// Server & CLI configuration assembled from command-line arguments and environment variables.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: Option<PathBuf>,
    pub language: String,
    pub gpu: bool,
    pub archon_host: String,
    pub archon_port: u16,
    pub inject: bool,
    pub submit: bool,
    pub skill: Option<String>,
    pub one_shot: bool,
}

impl ServerConfig {
    /// Resolves the Whisper GGML model path.
    ///
    /// Order:
    /// 1. Explicit `--model` path (with `~/` expansion).
    /// 2. `$XDG_DATA_HOME/archon/models/whisper/ggml-large-v3-turbo.bin`
    ///    (or `~/.local/share/archon/models/whisper/ggml-large-v3-turbo.bin`).
    pub fn resolved_model_path(&self) -> PathBuf {
        if let Some(ref p) = self.model_path {
            return expand_tilde(p);
        }
        default_whisper_model_path()
    }

    /// Formats a transcribed utterance for Archon injection, applying the
    /// optional `@<skill>` prefix when configured.
    pub fn format_for_archon(&self, text: &str) -> String {
        format_with_skill(text, self.skill.as_deref())
    }
}

/// Applies an optional `@<skill>` prefix to `text` (trimming surrounding whitespace).
pub fn format_with_skill(text: &str, skill: Option<&str>) -> String {
    let trimmed = text.trim();
    match skill.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => {
            let clean = name.strip_prefix('@').unwrap_or(name);
            format!("@{clean} {trimmed}")
        }
        None => trimmed.to_string(),
    }
}

/// Default XDG data path for the Whisper GGML model file:
/// `$XDG_DATA_HOME/archon/models/whisper/ggml-large-v3-turbo.bin`.
pub fn default_whisper_model_path() -> PathBuf {
    dirs::data_dir()
        .map(|d| {
            d.join("archon")
                .join("models")
                .join("whisper")
                .join(DEFAULT_WHISPER_MODEL_FILE)
        })
        .unwrap_or_else(|| PathBuf::from("models/whisper").join(DEFAULT_WHISPER_MODEL_FILE))
}

/// Expands a leading `~` or `~/` using the user's home directory.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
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
    }

    #[test]
    fn default_model_path_points_to_archon_whisper_dir() {
        let p = default_whisper_model_path();
        assert!(
            p.ends_with("archon/models/whisper/ggml-large-v3-turbo.bin")
                || p.ends_with("models/whisper/ggml-large-v3-turbo.bin"),
            "unexpected path: {}",
            p.display()
        );
    }
}
