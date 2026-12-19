use std::path::PathBuf;

/// Server configuration assembled from CLI args + optional config file.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: Option<PathBuf>,
    pub language: String,
    pub gpu: bool,
    pub archon_host: String,
    pub archon_port: u16,
    pub submit: bool,
}

impl ServerConfig {
    /// Resolve the Whisper model path, falling back to a default location.
    pub fn resolved_model_path(&self) -> PathBuf {
        if let Some(ref p) = self.model_path {
            return p.clone();
        }
        // Default: ~/.cache/voice-server/ggml-base.bin
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
        PathBuf::from(home).join(".cache/voice-server/ggml-base.bin")
    }
}
