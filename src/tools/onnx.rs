//! Shared ONNX Runtime (`ort`) environment, CPU session builder, and verified
//! model download helpers used by local inference tools (`face`, `birefnet`,
//! and `segment`).

use crate::tools::knowledge::sha256_hex;
use anyhow::{Context, Result, anyhow, bail};
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
};
use std::{
    fs,
    path::Path,
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MODEL_DOWNLOAD_TIMEOUT_SECS: u64 = 300;

/// Metadata for a single downloadable, SHA-256-verified ONNX model asset
/// (`.onnx` graph or companion `.onnx_data` external weights).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelFileSpec {
    pub filename: &'static str,
    pub urls: &'static [&'static str],
    pub sha256: &'static str,
}

static SHARED_ORT_ENV: OnceLock<Mutex<Option<Environment>>> = OnceLock::new();

/// Initialize (once) and borrow the process-wide ONNX Runtime [`Environment`]
/// shared across all local ONNX sessions (`face`, `birefnet`, `segment`).
pub(crate) fn with_shared_ort_env<T>(f: impl FnOnce(&Environment) -> Result<T>) -> Result<T> {
    let lock = SHARED_ORT_ENV.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| anyhow!("ONNX Runtime environment lock poisoned"))?;
    if guard.is_none() {
        let env = ort::init()
            .with_name("archon-onnx")
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
        *guard = Some(env);
    }
    let env = guard
        .as_ref()
        .ok_or_else(|| anyhow!("ONNX Runtime environment not initialized"))?;
    f(env)
}

/// Build an optimized CPU ONNX Runtime [`Session`] from `model_path` using the
/// process-wide shared environment.
pub(crate) fn load_cpu_session(model_path: &Path, threads: usize, label: &str) -> Result<Session> {
    with_shared_ort_env(|env| {
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set ONNX optimization level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("Failed to set ONNX intra-op threads ({threads}): {e}"))?;

        builder.commit_from_file(model_path).map_err(|e| {
            anyhow!(
                "Failed to load {label} ONNX model '{}': {e}",
                model_path.display()
            )
        })
    })
}

/// Download an ONNX asset from the first succeeding URL in `urls`, verify its
/// SHA-256 digest, and atomically move it into `dest`. `max_bytes` bounds the
/// accepted remote/downloaded size.
pub(crate) async fn download_and_verify_model(
    urls: &[&str],
    expected_sha256: &str,
    dest: &Path,
    max_bytes: usize,
) -> Result<()> {
    if urls.is_empty() {
        bail!("No download URLs configured for '{}'.", dest.display());
    }
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("Cannot create model directory '{}'", parent.display()))?;
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(MODEL_DOWNLOAD_TIMEOUT_SECS))
        .user_agent("archon-onnx/1.0")
        .build()
        .context("Failed to build HTTP client for ONNX model download")?;

    let mut errors: Vec<String> = Vec::new();
    for &url in urls {
        match fetch_and_verify_single(&client, url, expected_sha256, dest, max_bytes).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                tracing::warn!(url, error = %e, "ONNX model download attempt failed");
                errors.push(format!("{url}: {e}"));
            }
        }
    }

    bail!(
        "All download sources failed:\n  - {}",
        errors.join("\n  - ")
    )
}

/// Ensure every asset in `files` exists inside `dir`, downloading and
/// SHA-256-verifying any missing files (used for multi-file ONNX bundles such
/// as models with companion `.onnx_data` external weights).
pub(crate) async fn ensure_model_files(
    dir: &Path,
    files: &[ModelFileSpec],
    max_bytes: usize,
) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("Cannot create model directory '{}'", dir.display()))?;
    for spec in files {
        let dest = dir.join(spec.filename);
        if dest.is_file() {
            continue;
        }
        tracing::info!(
            file = spec.filename,
            dest = %dest.display(),
            "Auto-downloading ONNX model asset"
        );
        download_and_verify_model(spec.urls, spec.sha256, &dest, max_bytes)
            .await
            .with_context(|| format!("Failed to download '{}'", spec.filename))?;
    }
    Ok(())
}

async fn fetch_and_verify_single(
    client: &reqwest::Client,
    url: &str,
    expected_sha256: &str,
    dest: &Path,
    max_bytes: usize,
) -> Result<()> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("HTTP request failed for {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("HTTP {status}");
    }
    if let Some(len) = resp.content_length()
        && len as usize > max_bytes
    {
        bail!("Remote file size ({len} bytes) exceeds maximum allowed ({max_bytes} bytes)");
    }

    let bytes = resp
        .bytes()
        .await
        .with_context(|| format!("Failed reading response body from {url}"))?;
    if bytes.is_empty() {
        bail!("Downloaded file was empty");
    }
    if bytes.len() > max_bytes {
        bail!(
            "Downloaded size ({} bytes) exceeds maximum allowed ({max_bytes} bytes)",
            bytes.len()
        );
    }

    let actual_sha = sha256_hex(&bytes);
    if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        bail!("SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})");
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_name = format!(
        ".{}.{}.{ts}.part",
        dest.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.onnx"),
        std::process::id()
    );
    let tmp_path = dest.with_file_name(tmp_name);

    if let Err(e) = fs::write(&tmp_path, &bytes) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "Failed writing temporary model file '{}'",
                tmp_path.display()
            )
        });
    }
    if let Err(e) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "Failed moving downloaded model into place at '{}'",
                dest.display()
            )
        });
    }
    Ok(())
}
