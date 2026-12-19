//! Whisper STT engine wrapper backed by `whisper-rs` (0.16).

use crate::config::ServerConfig;
use crate::pipeline::resample::to_16k_mono;
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Semaphore;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Thread-safe Whisper STT engine with async serialized inference.
///
/// `WhisperContext` is `Send + Sync`, and each transcription allocates a cheap
/// per-call `WhisperState`. A single-permit [`Semaphore`] serializes concurrent
/// inference calls asynchronously so we never exhaust GPU VRAM or starve Tokio's
/// async runtime with `blocking_lock()`.
#[derive(Clone)]
pub struct WhisperStt {
    ctx: Arc<WhisperContext>,
    language: String,
    infer_gate: Arc<Semaphore>,
}

impl WhisperStt {
    /// Validates the model file, silences whisper.cpp/GGML stderr logs, and loads the model.
    pub async fn load(cfg: &ServerConfig) -> Result<Self> {
        // GPU is mandatory: fail fast if this binary has no GPU backend compiled in.
        // Without this, whisper-rs silently falls back to CPU and the misconfiguration
        // is invisible (high CPU, no GPU utilization) — exactly what we must avoid.
        ensure_gpu_backend_available(cfg)?;
        tracing::info!("GPU backend(s) compiled in: {}", gpu_backend_features());

        let model_path = cfg.resolved_model_path();
        validate_whisper_model(&model_path)?;

        // Silence whisper.cpp / GGML default stderr dumps (model load, KV sizes, etc.).
        whisper_rs::install_logging_hooks();

        tracing::info!(
            "Loading Whisper model from {} (gpu={}, lang={})",
            model_path.display(),
            cfg.gpu,
            cfg.language
        );

        let use_gpu = cfg.gpu;
        let load_path = model_path.clone();
        let ctx = tokio::task::spawn_blocking(move || {
            let mut params = WhisperContextParameters::default();
            params.use_gpu(use_gpu);
            WhisperContext::new_with_params(&load_path, params)
        })
        .await
        .context("Model loading task panicked")?
        .with_context(|| format!("Failed to load Whisper model at '{}'", model_path.display()))?;

        Ok(Self {
            ctx: Arc::new(ctx),
            language: cfg.language.clone(),
            infer_gate: Arc::new(Semaphore::new(1)),
        })
    }

    /// Transcribes a 16 kHz mono `f32` audio buffer asynchronously.
    ///
    /// If `language_override` is `None`, uses the server's configured language.
    /// Pass `"auto"` to let Whisper auto-detect the language.
    pub async fn transcribe(
        &self,
        samples: Vec<f32>,
        language_override: Option<String>,
    ) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let _permit = self
            .infer_gate
            .acquire()
            .await
            .context("Inference semaphore closed")?;

        let ctx = Arc::clone(&self.ctx);
        let lang = language_override.unwrap_or_else(|| self.language.clone());

        tokio::task::spawn_blocking(move || run_whisper_inference(&ctx, &samples, &lang))
            .await
            .context("Whisper transcription task panicked")?
    }

    /// Decodes a WAV file to 16 kHz mono `f32` and transcribes it.
    pub async fn transcribe_file(
        &self,
        path: &Path,
        language_override: Option<String>,
    ) -> Result<String> {
        let path_buf = path.to_path_buf();
        let samples = tokio::task::spawn_blocking(move || decode_wav_to_16k_mono(&path_buf))
            .await
            .context("WAV decode task panicked")??;

        self.transcribe(samples, language_override).await
    }
}

/// The GPU backend features this binary was compiled with (e.g. `["cuda"]`).
fn enabled_gpu_backends() -> Vec<&'static str> {
    let mut v = Vec::new();
    if cfg!(feature = "cuda") {
        v.push("cuda");
    }
    if cfg!(feature = "vulkan") {
        v.push("vulkan");
    }
    if cfg!(feature = "metal") {
        v.push("metal");
    }
    v
}

/// Returns `true` if this binary was built with at least one GPU backend
/// (CUDA, Vulkan, or Metal).
///
/// These archon-voice features are what enable the corresponding backend inside
/// `whisper-rs`. When none is enabled, `use_gpu(true)` is a no-op and inference
/// runs on the CPU — so we surface that as a hard error instead of a silent
/// fallback.
pub fn gpu_backend_compiled_in() -> bool {
    !enabled_gpu_backends().is_empty()
}

/// Human-readable list of the GPU backend features compiled into this binary
/// (e.g. `"cuda"`, `"vulkan,metal"`, or `"none (CPU-only)"`).
pub fn gpu_backend_features() -> String {
    let v = enabled_gpu_backends();
    if v.is_empty() {
        "none (CPU-only)".to_string()
    } else {
        v.join(",")
    }
}

/// Bails with an actionable error when the binary was built without any GPU
/// backend feature. GPU is mandatory for archon-voice: a CPU-only build is not
/// supported because inference would be prohibitively slow.
pub fn ensure_gpu_backend_available(cfg: &ServerConfig) -> Result<()> {
    if cfg.gpu && !gpu_backend_compiled_in() {
        bail!(
            "archon-voice requires a GPU backend, but this binary was built WITHOUT one\n\
             (no CUDA/Vulkan/Metal feature enabled). A CPU-only build is not supported —\n\
             inference would be prohibitively slow. Rebuild with the CUDA feature and run\n\
             that binary, e.g.:\n\
               cargo build --release -p archon-voice --features cuda\n\
               ./target/release/archon-voice server\n\
             (or: cargo install --path archon-voice --features cuda)\n\
             Note: `cargo run` must also pass `--release --features cuda`, otherwise it\n\
             rebuilds a CPU-only debug binary."
        );
    }
    Ok(())
}

/// Validates that the Whisper GGML model file exists and is non-empty.
pub fn validate_whisper_model(model_path: &Path) -> Result<()> {
    if !model_path.is_file() {
        bail!(
            "Whisper model file not found at '{}'.\n\
             Pass `--model <PATH>` or place a GGML model there (e.g. ggml-large-v3-turbo.bin).",
            model_path.display()
        );
    }
    let size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        bail!("Whisper model file '{}' is empty.", model_path.display());
    }
    Ok(())
}

fn run_whisper_inference(ctx: &WhisperContext, samples: &[f32], language: &str) -> Result<String> {
    let mut state = ctx
        .create_state()
        .context("Failed to create Whisper state")?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    let lang = language.trim();
    if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
        params.set_language(None);
    } else {
        params.set_language(Some(lang));
    }
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    state
        .full(params, samples)
        .context("Whisper inference failed")?;

    let mut parts = Vec::new();
    for segment in state.as_iter() {
        if let Ok(text) = segment.to_str_lossy() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed.to_string());
            }
        }
    }

    Ok(parts.join(" "))
}

/// Decodes a WAV file (integer or IEEE float PCM, any sample rate / channel count)
/// into 16 kHz mono `f32` samples suitable for Whisper.
pub fn decode_wav_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed to open WAV file '{}'", path.display()))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    let sample_rate = spec.sample_rate;

    if channels == 0 || sample_rate == 0 {
        bail!(
            "Invalid WAV header in '{}': channels={channels}, sample_rate={sample_rate}",
            path.display()
        );
    }

    let float_samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("Failed reading float samples from '{}'", path.display()))?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                bail!("Unsupported WAV bit depth: {bits}");
            }
            let max_val = (1u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("Failed reading int samples from '{}'", path.display()))?
        }
    };

    Ok(to_16k_mono(&float_samples, channels, sample_rate))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn gpu_backend_flag_matches_build_features() {
        // Documents that the guard is wired to exactly the GPU backend features.
        let expected =
            cfg!(feature = "cuda") || cfg!(feature = "vulkan") || cfg!(feature = "metal");
        assert_eq!(gpu_backend_compiled_in(), expected);
    }

    #[test]
    fn gpu_backend_features_reports_enabled_backends() {
        let s = gpu_backend_features();
        if cfg!(feature = "cuda") {
            assert!(s.contains("cuda"), "expected cuda in '{s}'");
        }
        if cfg!(feature = "vulkan") {
            assert!(s.contains("vulkan"), "expected vulkan in '{s}'");
        }
        if cfg!(feature = "metal") {
            assert!(s.contains("metal"), "expected metal in '{s}'");
        }
        // A CPU-only build must be explicit about it.
        if !gpu_backend_compiled_in() {
            assert!(s.contains("CPU-only"), "expected 'CPU-only' in '{s}'");
        }
    }

    #[tokio::test]
    async fn load_fails_fast_when_gpu_requested_without_backend() {
        // Only meaningful in a CPU-only build (the default test build). When a GPU
        // backend IS compiled in, the guard legitimately does not fire.
        if gpu_backend_compiled_in() {
            return;
        }
        let cfg = ServerConfig {
            host: "127.0.0.1".into(),
            port: 8765,
            // Intentionally bogus: the GPU guard must fire *before* model validation.
            model_path: Some(std::path::PathBuf::from("/nonexistent/model.bin")),
            language: "en".into(),
            gpu: true,
            archon_host: "127.0.0.1".into(),
            archon_port: 47810,
            inject: false,
            submit: false,
            skill: None,
            one_shot: true,
        };
        let err = WhisperStt::load(&cfg).await.err().unwrap();
        assert!(
            err.to_string().contains("GPU backend"),
            "expected GPU-backend error, got: {err}"
        );
    }

    #[test]
    fn validate_whisper_model_rejects_missing_and_empty() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.bin");
        assert!(validate_whisper_model(&missing).is_err());

        let empty = dir.path().join("empty.bin");
        std::fs::write(&empty, b"").unwrap();
        assert!(validate_whisper_model(&empty).is_err());

        let ok = dir.path().join("model.bin");
        std::fs::write(&ok, b"ggml").unwrap();
        assert!(validate_whisper_model(&ok).is_ok());
    }

    #[test]
    fn decode_wav_resamples_48k_stereo_i16_to_16k_mono() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("sample.wav");

        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        // 480 frames @ 48 kHz = 10 ms -> 160 samples @ 16 kHz.
        // L = +0.5, R = +0.5 -> mono ~ +0.5.
        let half = i16::MAX / 2;
        for _ in 0..480 {
            writer.write_sample(half).unwrap();
            writer.write_sample(half).unwrap();
        }
        writer.finalize().unwrap();

        let mono = decode_wav_to_16k_mono(&wav_path).unwrap();
        assert_eq!(mono.len(), 160);
        for s in mono {
            assert!((s - 0.5).abs() < 1e-3, "got {s}");
        }
    }
}
