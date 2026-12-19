/// Whisper STT engine wrapper using `whisper-rs`.

use crate::config::ServerConfig;
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;

/// Wraps the Whisper engine for transcription.
pub struct WhisperStt {
    engine: Arc<whisper_rs::WhisperEngine>,
}

impl WhisperStt {
    /// Load the Whisper model and prepare the engine.
    pub async fn load(cfg: &ServerConfig) -> Result<Self> {
        // Silence GGML/whisper.cpp stderr noise
        whisper_rs::install_logging_hooks();

        let model_path = cfg.resolved_model_path();
        tracing::info!("Loading Whisper model from {}", model_path.display());

        let engine = tokio::task::spawn_blocking(move || {
            let params = whisper_rs::WhisperContextParameters {
                language: Some(cfg.language.as_str()),
                use_gpu: cfg.gpu,
                ..Default::default()
            };
            whisper_rs::WhisperEngine::load_with_params(&model_path, &params)
        })
        .await
        .context("Model loading task panicked")?
        .with_context(|| format!("Failed to load Whisper model at {}", model_path.display()))?;

        Ok(Self {
            engine: Arc::new(engine),
        })
    }

    /// Transcribe a 16 kHz mono f32 sample buffer (blocking — call from spawn_blocking).
    pub fn transcribe_sync(&mut self, samples: &[f32]) -> Result<String> {
        let mut state = self.engine.create_state()?;
        state.process(samples)?;
        Ok(state.get_text())
    }

    /// Transcribe a 16 kHz mono f32 sample buffer (async wrapper).
    pub async fn transcribe(&self, samples: &[f32]) -> Result<String> {
        let engine = self.engine.clone();
        let data = samples.to_vec();

        let text = tokio::task::spawn_blocking(move || {
            let mut state = engine.create_state()?;
            state.process(&data)?;
            state.get_text()
        })
        .await
        .context("Transcription task panicked")?
        .context("Whisper transcription failed")?;

        Ok(text)
    }

    /// Transcribe an audio file (WAV, FLAC, etc. — whisper.cpp has built-in decoders).
    pub async fn transcribe_file(&self, path: &Path) -> Result<String> {
        let engine = self.engine.clone();
        let path_buf = path.to_path_buf();

        let text = tokio::task::spawn_blocking(move || {
            let mut state = engine.create_state()?;
            state.process_file(&path_buf)?;
            state.get_text()
        })
        .await
        .context("File transcription task panicked")?
        .with_context(|| format!("Failed to transcribe file: {}", path.display()))?;

        Ok(text)
    }
}
