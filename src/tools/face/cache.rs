//! SQLite embedding cache for fast repeat `compare`, `rank`, and `cluster` scans.
//!
//! Keyed by `(file_sha256, detector_key, recognizer_key, input_size, min_conf_bps, nms_iou_bps)`
//! so edits to an image, model swaps, or threshold changes automatically
//! invalidate stale entries, while unchanged images (including 0-face images)
//! return in sub-millisecond time without re-running ONNX inference.

use super::{
    detector::{DetectOptions, FaceDetection, detect_faces},
    embedder::{EmbeddedFace, embed_detected_faces},
};
use crate::config::FaceSettings;
use crate::db::open_sqlite_db;
use crate::tools::knowledge::sha256_hex;
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

const CREATE_SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS face_scan_cache (
    file_sha256 TEXT NOT NULL,
    detector_key TEXT NOT NULL,
    recognizer_key TEXT NOT NULL,
    input_size INTEGER NOT NULL,
    min_conf_bps INTEGER NOT NULL,
    nms_iou_bps INTEGER NOT NULL,
    faces_meta TEXT NOT NULL,
    embeddings_blob BLOB NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (
        file_sha256,
        detector_key,
        recognizer_key,
        input_size,
        min_conf_bps,
        nms_iou_bps
    )
);
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CacheKey {
    pub file_sha256: String,
    pub detector_key: String,
    pub recognizer_key: String,
    pub input_size: i64,
    pub min_conf_bps: i64,
    pub nms_iou_bps: i64,
}

#[derive(Debug, Serialize, Deserialize)]
struct FaceMetaEntry {
    bbox: [f32; 4],
    score: f32,
    landmarks: Option<[[f32; 2]; 5]>,
    embed_dim: usize,
}

/// Stable fingerprint for an ONNX model file (`<filename>:<byte_len>`) so
/// swapping a model file in place invalidates cached embeddings.
pub(crate) fn model_cache_key(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.onnx");
    let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    format!("{name}:{len}")
}

impl CacheKey {
    pub(crate) fn from_file_hash(
        file_sha256: String,
        settings: &FaceSettings,
        opts: DetectOptions,
    ) -> Self {
        Self {
            file_sha256,
            detector_key: model_cache_key(&settings.resolved_detector_path()),
            recognizer_key: model_cache_key(&settings.resolved_recognizer_path()),
            input_size: i64::from(opts.input_size),
            min_conf_bps: (f64::from(opts.min_confidence) * 10_000.0).round() as i64,
            nms_iou_bps: (f64::from(opts.nms_iou) * 10_000.0).round() as i64,
        }
    }
}

pub(crate) struct EmbeddingCache {
    conn: Connection,
}

impl EmbeddingCache {
    pub(crate) fn open(db_path: &Path) -> Result<Self> {
        let conn = open_sqlite_db(db_path)?;
        conn.execute_batch(CREATE_SCHEMA_SQL)
            .context("Failed to initialize face embedding cache schema")?;
        Ok(Self { conn })
    }

    pub(crate) fn lookup(&self, key: &CacheKey) -> Result<Option<Vec<EmbeddedFace>>> {
        let row: Option<(String, Vec<u8>)> = self
            .conn
            .query_row(
                "SELECT faces_meta, embeddings_blob
                 FROM face_scan_cache
                 WHERE file_sha256 = ?1
                   AND detector_key = ?2
                   AND recognizer_key = ?3
                   AND input_size = ?4
                   AND min_conf_bps = ?5
                   AND nms_iou_bps = ?6",
                params![
                    &key.file_sha256,
                    &key.detector_key,
                    &key.recognizer_key,
                    key.input_size,
                    key.min_conf_bps,
                    key.nms_iou_bps,
                ],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .context("Failed querying face embedding cache")?;

        let Some((meta_json, blob)) = row else {
            return Ok(None);
        };
        let metas: Vec<FaceMetaEntry> = match serde_json::from_str(&meta_json) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        let Some(faces) = unpack_faces(&metas, &blob) else {
            return Ok(None);
        };
        Ok(Some(faces))
    }

    pub(crate) fn store(&self, key: &CacheKey, faces: &[EmbeddedFace]) -> Result<()> {
        let (metas, blob) = pack_faces(faces);
        let meta_json =
            serde_json::to_string(&metas).context("Failed serializing face cache metadata")?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        self.conn
            .execute(
                "INSERT INTO face_scan_cache (
                    file_sha256, detector_key, recognizer_key,
                    input_size, min_conf_bps, nms_iou_bps,
                    faces_meta, embeddings_blob, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(
                    file_sha256, detector_key, recognizer_key,
                    input_size, min_conf_bps, nms_iou_bps
                 ) DO UPDATE SET
                    faces_meta = excluded.faces_meta,
                    embeddings_blob = excluded.embeddings_blob,
                    updated_at = excluded.updated_at",
                params![
                    &key.file_sha256,
                    &key.detector_key,
                    &key.recognizer_key,
                    key.input_size,
                    key.min_conf_bps,
                    key.nms_iou_bps,
                    &meta_json,
                    &blob,
                    now,
                ],
            )
            .context("Failed writing face embedding cache entry")?;
        Ok(())
    }
}

fn pack_faces(faces: &[EmbeddedFace]) -> (Vec<FaceMetaEntry>, Vec<u8>) {
    let total_floats: usize = faces.iter().map(|f| f.embedding.len()).sum();
    let mut blob = Vec::with_capacity(total_floats * 4);
    let mut metas = Vec::with_capacity(faces.len());
    for f in faces {
        metas.push(FaceMetaEntry {
            bbox: f.detection.bbox,
            score: f.detection.score,
            landmarks: f.detection.landmarks,
            embed_dim: f.embedding.len(),
        });
        for &v in &f.embedding {
            blob.extend_from_slice(&v.to_le_bytes());
        }
    }
    (metas, blob)
}

fn unpack_faces(metas: &[FaceMetaEntry], blob: &[u8]) -> Option<Vec<EmbeddedFace>> {
    let expected_bytes: usize = metas
        .iter()
        .map(|m| m.embed_dim)
        .sum::<usize>()
        .checked_mul(4)?;
    if blob.len() != expected_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(metas.len());
    let mut cursor = 0usize;
    for m in metas {
        let mut embedding = Vec::with_capacity(m.embed_dim);
        for _ in 0..m.embed_dim {
            let chunk: [u8; 4] = blob[cursor..cursor + 4].try_into().ok()?;
            embedding.push(f32::from_le_bytes(chunk));
            cursor += 4;
        }
        out.push(EmbeddedFace {
            detection: FaceDetection {
                bbox: m.bbox,
                score: m.score,
                landmarks: m.landmarks,
            },
            embedding,
        });
    }
    Some(out)
}

/// Open the configured SQLite embedding cache when `settings.cache_enabled` is
/// `true`. On I/O failure, logs a warning and returns `None` so inference falls
/// back gracefully without blocking the user.
pub(crate) fn open_optional_cache(settings: &FaceSettings) -> Option<EmbeddingCache> {
    if !settings.cache_enabled {
        return None;
    }
    let db_path = settings.resolved_cache_db_path();
    match EmbeddingCache::open(&db_path) {
        Ok(cache) => Some(cache),
        Err(e) => {
            tracing::warn!(
                path = %db_path.display(),
                error = %e,
                "Failed to open face embedding cache; continuing uncached"
            );
            None
        }
    }
}

/// Detect and embed all faces in `path`, serving from SQLite cache when available.
/// Returns `(embedded_faces, was_cache_hit)`.
pub(crate) fn detect_and_embed_file(
    path: &Path,
    settings: &FaceSettings,
    detect_opts: DetectOptions,
    cache: Option<&EmbeddingCache>,
) -> Result<(Vec<EmbeddedFace>, bool)> {
    let bytes =
        fs::read(path).with_context(|| format!("Cannot read image file '{}'", path.display()))?;
    let file_hash = sha256_hex(&bytes);
    let key = CacheKey::from_file_hash(file_hash, settings, detect_opts);

    if let Some(c) = cache
        && let Ok(Some(hit)) = c.lookup(&key)
    {
        return Ok((hit, true));
    }

    let img = image::load_from_memory(&bytes).with_context(|| {
        format!(
            "Cannot decode image '{}' — is it a valid raster image (png/jpg/webp/bmp/tiff/gif)?",
            path.display()
        )
    })?;
    let detections = detect_faces(&img, settings, detect_opts)?;
    let embedded = embed_detected_faces(&img, &detections, settings)?;

    if let Some(c) = cache
        && let Err(e) = c.store(&key, &embedded)
    {
        tracing::warn!(error = %e, "Failed to persist face embedding cache entry");
    }

    Ok((embedded, false))
}
