//! Unified session image & local-path resolver shared by `image_gen`,
//! `image_ops`, `face`, `image_analyze`, `video_gen`, and `clipboard`.
//!
//! Supported session selectors (case-insensitive, optional leading `@`):
//! - `i#N` / `img#N` / `image#N` / `img:N` / `image:N` — 1-based monotonic handle in
//!   [`SessionImageRegistry`](crate::attachments::SessionImageRegistry) across
//!   all kinds (pastes, imports, screenshots, generated, edited, video frames).
//! - `img:last` / `image:last` — most recently registered image of any kind.
//! - `attachment` / `attachment:last` — most recent user attachment
//!   (`Paste`, `Import`, `Screenshot`).
//! - `attachment:N` — 1-based oldest-first user attachment.
//! - `last_generated` — most recent `Generated` image in the session.
//! - `last_edited` — most recent `Edited` image in the session.
//! - `last_screenshot` — most recent `Screenshot` in the session.
//! - `last_video` / `last_video:last_frame` — most recent captured/extracted
//!   `VideoFrame` in the session.

use super::{
    ToolContext,
    comfyui::{
        canonical_if_under_root, has_image_extension, last_generated_image, last_generated_video,
        resolve_image_output_dir, resolve_video_output_dir,
    },
};
use crate::attachments::{ImageAttachment, ImageKind};
use anyhow::{Result, bail};
use std::path::{Component, Path, PathBuf};

/// A resolved local image path along with its optional handle in the active
/// session's [`SessionImageRegistry`](crate::attachments::SessionImageRegistry)
/// (used to propagate `parent_id` lineage on edits/transforms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::tools) struct ResolvedImage {
    pub path: PathBuf,
    pub registry_id: Option<u64>,
}

/// Fallback behavior when a tool's image argument is omitted/empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::tools) enum EmptyFallback {
    /// Resolve to the latest user attachment (`Paste` / `Import` / `Screenshot`).
    LatestAttachment,
    /// Resolve to the latest user attachment, falling back to the latest
    /// `Generated` image in the session (ComfyUI `edit` / `img2img` / `img2vid`).
    LatestAttachmentOrGenerated,
}

fn from_entry(entry: ImageAttachment) -> ResolvedImage {
    ResolvedImage {
        path: entry.path,
        registry_id: Some(entry.id),
    }
}

fn latest_generated_in_session(ctx: &ToolContext) -> Option<ResolvedImage> {
    if let Some(entry) = ctx
        .attachments
        .as_ref()
        .and_then(|r| r.latest_by_kind(ImageKind::Generated))
    {
        return Some(from_entry(entry));
    }
    ctx.session_id
        .as_deref()
        .and_then(last_generated_image)
        .map(|path| ResolvedImage {
            registry_id: ctx.attachments.as_ref().and_then(|r| r.id_for_path(&path)),
            path,
        })
}

fn latest_video_frame_in_session(ctx: &ToolContext) -> Option<ResolvedImage> {
    if let Some(entry) = ctx
        .attachments
        .as_ref()
        .and_then(|r| r.latest_by_kind(ImageKind::VideoFrame))
    {
        return Some(from_entry(entry));
    }
    ctx.session_id
        .as_deref()
        .and_then(last_generated_video)
        .and_then(|entry| entry.last_frame_path)
        .map(|path| ResolvedImage {
            registry_id: ctx.attachments.as_ref().and_then(|r| r.id_for_path(&path)),
            path,
        })
}

/// Resolve an empty image argument according to `fallback`.
pub(in crate::tools) fn resolve_empty_selector(
    fallback: EmptyFallback,
    ctx: &ToolContext,
) -> Result<ResolvedImage> {
    if let Some(entry) = ctx.attachments.as_ref().and_then(|r| r.latest_attachment()) {
        return Ok(from_entry(entry));
    }

    if fallback == EmptyFallback::LatestAttachmentOrGenerated
        && let Some(resolved) = latest_generated_in_session(ctx)
    {
        return Ok(resolved);
    }

    match fallback {
        EmptyFallback::LatestAttachment => bail!(
            "No input image. Pass `image=<path>` (or a selector like `i#1`, `attachment`, `last_generated`) or attach an image in the TUI first."
        ),
        EmptyFallback::LatestAttachmentOrGenerated => bail!(
            "No attached image found. Attach an image in the TUI first, pass `i#N` / `last_generated` / `last_video`, or pass a local image path or a file already on the ComfyUI server."
        ),
    }
}

/// Resolve a session image selector token (`i#N`, `img:N`, `image:N`, `img:last`,
/// `attachment`, `attachment:last`, `attachment:N`, `last_generated`,
/// `last_edited`, `last_screenshot`, `last_video`, `last_video:last_frame`,
/// with optional leading `@`).
///
/// Returns `None` if `trimmed` is not a recognized selector so callers can fall
/// through to local-path or ComfyUI server-filename resolution.
pub(in crate::tools) fn resolve_session_selector(
    trimmed: &str,
    ctx: &ToolContext,
) -> Option<Result<ResolvedImage>> {
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    // `i#N` / `img#N` / `image#N` handle (symmetric with `v#N` / `video#N`).
    if let Some(rest) = lower
        .strip_prefix("i#")
        .or_else(|| lower.strip_prefix("img#"))
        .or_else(|| lower.strip_prefix("image#"))
    {
        return Some(resolve_handle_id(trimmed, rest.trim(), ctx));
    }

    // `img:last` / `image:last`
    if lower == "img:last" || lower == "image:last" {
        return Some(
            ctx.attachments
                .as_ref()
                .and_then(|r| r.latest_any())
                .map(from_entry)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No images tracked in this session for `{trimmed}`. Attach or generate an image first."
                    )
                }),
        );
    }

    // `img:N` / `image:N`
    if let Some(id_str) = lower
        .strip_prefix("img:")
        .or_else(|| lower.strip_prefix("image:"))
    {
        return Some(resolve_handle_id(trimmed, id_str.trim(), ctx));
    }

    // `attachment` / `attachment:last`
    if lower == "attachment" || lower == "attachment:last" {
        return Some(
            ctx.attachments
                .as_ref()
                .and_then(|r| r.latest_attachment())
                .map(from_entry)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No attached image found for `{trimmed}`. Attach an image in the TUI first, or pass a local path or `i#N` / `last_generated`."
                    )
                }),
        );
    }

    // `attachment:N` (1-based oldest-first among user attachments)
    if let Some(idx_str) = lower.strip_prefix("attachment:") {
        let parsed = idx_str.trim().parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => ctx
                .attachments
                .as_ref()
                .and_then(|r| r.attachment_by_index(n))
                .map(from_entry)
                .ok_or_else(|| format_attachment_out_of_range(trimmed, ctx)),
            None => Err(anyhow::anyhow!(
                "Invalid attachment selector `{trimmed}`. Use `attachment` (latest) or a 1-based index like `attachment:1`, `attachment:2` (oldest-first)."
            )),
        });
    }

    if lower == "last_generated" {
        return Some(latest_generated_in_session(ctx).ok_or_else(|| {
            anyhow::anyhow!("No previously generated image found in this session for `{trimmed}`.")
        }));
    }

    if lower == "last_edited" {
        return Some(
            ctx.attachments
                .as_ref()
                .and_then(|r| r.latest_by_kind(ImageKind::Edited))
                .map(from_entry)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No previously edited image found in this session for `{trimmed}`."
                    )
                }),
        );
    }

    if lower == "last_screenshot" {
        return Some(
            ctx.attachments
                .as_ref()
                .and_then(|r| r.latest_by_kind(ImageKind::Screenshot))
                .map(from_entry)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No staged browser screenshot found in this session for `{trimmed}`."
                    )
                }),
        );
    }

    if lower == "last_video" || lower == "last_video:last_frame" {
        return Some(latest_video_frame_in_session(ctx).ok_or_else(|| {
            anyhow::anyhow!(
                "No previously generated video with a captured final frame found in this session for `{trimmed}`. Generate a video with `video_gen` first, or pass a local image path."
            )
        }));
    }

    None
}

/// Build a clear out-of-range error message for `attachment:N` from a single
/// snapshot of staged user attachments.
fn format_attachment_out_of_range(trimmed: &str, ctx: &ToolContext) -> anyhow::Error {
    let attachments: Vec<ImageAttachment> = ctx
        .attachments
        .as_ref()
        .map(|r| {
            r.list_attachments()
                .into_iter()
                .filter(|e| e.kind.is_attachment())
                .collect()
        })
        .unwrap_or_default();

    if attachments.is_empty() {
        return anyhow::anyhow!(
            "Attachment `{trimmed}` not found (no user attachments staged). Attach an image in the TUI first, or pass `i#N` / `last_generated` / a local path."
        );
    }

    let list = attachments
        .iter()
        .enumerate()
        .map(|(i, e)| format!("attachment:{} = {}", i + 1, e.name))
        .collect::<Vec<_>>()
        .join(", ");
    anyhow::anyhow!(
        "Attachment `{trimmed}` not found (1-based index out of range; only {} attachment(s) staged). Staged user attachments (oldest-first): {list}. Use `attachment` for the latest.",
        attachments.len()
    )
}

fn resolve_handle_id(raw: &str, id_str: &str, ctx: &ToolContext) -> Result<ResolvedImage> {
    let id = id_str.parse::<u64>().ok().filter(|&n| n >= 1).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid image selector `{raw}`. Use a 1-based handle like `i#1` or `img:1` (or `img:last`)."
        )
    })?;
    let entry = ctx
        .attachments
        .as_ref()
        .and_then(|r| r.get_by_id(id))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Image `{raw}` not found in this session's image registry. Inspect available images in `/state media`."
            )
        })?;
    if entry.is_external && !entry.path.is_file() {
        bail!(
            "Image `{raw}` points to a file that no longer exists on disk: {}",
            entry.path.display()
        );
    }
    Ok(from_entry(entry))
}

fn is_single_normal_filename(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('/') || raw.contains('\\') || raw.starts_with('~') {
        return false;
    }
    let mut comps = Path::new(raw).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// Validates a file matched inside a media directory (`image_output_dir`,
/// `video_output_dir`, or system temp dir) against Archon's read-root exclusion
/// rules so sensitive files (e.g. `.env`, keys) placed in those directories are
/// always rejected.
fn validate_media_dir_match(canon: PathBuf, base_dir: &Path, ctx: &ToolContext) -> Result<PathBuf> {
    if !canon.is_file() {
        bail!("Image is not a file: {}", canon.display());
    }
    let canon_base = dunce::canonicalize(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
    let rel = canon.strip_prefix(&canon_base).unwrap_or(&canon);
    let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(&[], true)?;
    ctx.check_rel_path_allowed_read_root(rel, &exclude_set, &neg_exclude_set)?;
    Ok(canon)
}

/// Resolve an image reference (session selector or local path) to a readable
/// local file on disk, returning both its path and its optional session
/// registry handle (`registry_id`).
///
/// Accepts:
/// - Empty string -> resolved per `empty_fallback`
/// - Any session selector (`i#N`, `img:N`, `img:last`, `attachment`,
///   `attachment:N`, `last_generated`, `last_edited`, `last_screenshot`,
///   `last_video`)
/// - Bare image filename present in `image_output_dir`, `video_output_dir`,
///   system temp dir, or workspace
/// - Local path under `image_output_dir`, `video_output_dir`, system temp dir
///   (absolute paths only), workspace, or configured `read_roots`
pub(in crate::tools) fn resolve_local_image(
    raw: &str,
    ctx: &ToolContext,
    empty_fallback: EmptyFallback,
) -> Result<ResolvedImage> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return resolve_empty_selector(empty_fallback, ctx);
    }

    if let Some(resolved) = resolve_session_selector(trimmed, ctx) {
        return resolved;
    }

    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    let video_output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let temp_dir = std::env::temp_dir();

    // Bare image filenames (e.g. `Krea2_00001_.png` or `MiniMax_H3_lastframe_00001_.png`)
    // resolve seamlessly against configured media dirs before falling through to workspace.
    if is_single_normal_filename(trimmed) {
        for base_dir in [&output_dir, &video_output_dir, &temp_dir] {
            let candidate = base_dir.join(trimmed);
            if let Some(canon) = canonical_if_under_root(&candidate, base_dir)
                && has_image_extension(&canon)
            {
                let validated = validate_media_dir_match(canon, base_dir, ctx)?;
                let registry_id = ctx
                    .attachments
                    .as_ref()
                    .and_then(|r| r.id_for_path(&validated));
                return Ok(ResolvedImage {
                    path: validated,
                    registry_id,
                });
            }
        }
    }

    let expanded = shellexpand::tilde(trimmed);
    let candidate = Path::new(expanded.as_ref());

    // Accept files inside the configured image or video output directories
    // (absolute or workspace-relative), plus absolute paths inside the system
    // temp dir for backward compatibility. Relative paths never match the
    // temp-dir fallback so workspace exclusion rules still apply when `ctx.root`
    // itself lives under `/tmp`.
    let allowed = if candidate.is_absolute() {
        canonical_if_under_root(candidate, &output_dir)
            .map(|c| (c, output_dir.as_path()))
            .or_else(|| {
                canonical_if_under_root(candidate, &video_output_dir)
                    .map(|c| (c, video_output_dir.as_path()))
            })
            .or_else(|| {
                canonical_if_under_root(candidate, &temp_dir).map(|c| (c, temp_dir.as_path()))
            })
    } else {
        let joined = ctx.root.join(candidate);
        canonical_if_under_root(&joined, &output_dir)
            .map(|c| (c, output_dir.as_path()))
            .or_else(|| {
                canonical_if_under_root(&joined, &video_output_dir)
                    .map(|c| (c, video_output_dir.as_path()))
            })
    };

    if let Some((canon, base_dir)) = allowed {
        let validated = validate_media_dir_match(canon, base_dir, ctx)?;
        let registry_id = ctx
            .attachments
            .as_ref()
            .and_then(|r| r.id_for_path(&validated));
        return Ok(ResolvedImage {
            path: validated,
            registry_id,
        });
    }

    let p = ctx.resolve_readable_path(expanded.as_ref())?;
    if !p.is_file() {
        bail!("Input is not a file: {}", p.display());
    }
    let registry_id = ctx.attachments.as_ref().and_then(|r| r.id_for_path(&p));
    Ok(ResolvedImage {
        path: p,
        registry_id,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::attachments::SessionImageRegistry;
    use crate::config::Config;
    use crate::tools::SessionToolState;
    use image::{ImageBuffer, Rgba};
    use std::sync::Arc;

    fn make_png(dir: &Path, name: &str) -> PathBuf {
        let p = dir.join(name);
        ImageBuffer::from_fn(2, 2, |_, _| Rgba([10u8, 20, 30, 255]))
            .save(&p)
            .unwrap();
        p
    }

    fn make_ctx(root: &Path, registry: Arc<SessionImageRegistry>) -> ToolContext {
        ToolContext {
            root: dunce::canonicalize(root).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some("sess-img-ref".into()),
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: Some(registry),
            bg_tasks: None,
        }
    }

    #[test]
    fn resolves_unified_handles_and_kind_selectors() {
        let tmp = tempfile::tempdir().unwrap();
        let reg = Arc::new(SessionImageRegistry::new().unwrap());
        let src_att = make_png(tmp.path(), "att.png");
        let src_gen = make_png(tmp.path(), "gen.png");
        let src_edit = make_png(tmp.path(), "edit.png");
        let src_vid = make_png(tmp.path(), "frame.png");
        let src_shot = make_png(tmp.path(), "shot.png");

        let p_att = reg.import_file(&src_att).unwrap(); // #1
        let e_gen = reg
            .register_external(&src_gen, ImageKind::Generated, None)
            .unwrap(); // #2
        let e_edit = reg
            .register_external(&src_edit, ImageKind::Edited, Some(e_gen.id))
            .unwrap(); // #3
        let e_vid = reg
            .register_external(&src_vid, ImageKind::VideoFrame, None)
            .unwrap(); // #4
        let p_shot = reg.stage_screenshot(&src_shot).unwrap(); // #5

        let ctx = make_ctx(tmp.path(), Arc::clone(&reg));

        assert_eq!(
            resolve_local_image("i#1", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: p_att.clone(),
                registry_id: Some(1)
            }
        );
        assert_eq!(
            resolve_local_image("I#1", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: p_att.clone(),
                registry_id: Some(1)
            }
        );
        assert_eq!(
            resolve_local_image("@i#2", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: e_gen.path.clone(),
                registry_id: Some(2)
            }
        );
        // Hard cutover: bare `#1` is no longer a session image handle.
        assert!(resolve_session_selector("#1", &ctx).is_none());
        assert_eq!(
            resolve_local_image("img:3", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: e_edit.path.clone(),
                registry_id: Some(3)
            }
        );
        assert_eq!(
            resolve_local_image("image:4", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: e_vid.path.clone(),
                registry_id: Some(4)
            }
        );
        assert_eq!(
            resolve_local_image("img:last", &ctx, EmptyFallback::LatestAttachment).unwrap(),
            ResolvedImage {
                path: p_shot.clone(),
                registry_id: Some(5)
            }
        );

        // Kind-scoped selectors
        assert_eq!(
            resolve_local_image("last_generated", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .registry_id,
            Some(2)
        );
        assert_eq!(
            resolve_local_image("last_edited", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .registry_id,
            Some(3)
        );
        assert_eq!(
            resolve_local_image("last_video", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .registry_id,
            Some(4)
        );
        assert_eq!(
            resolve_local_image("last_screenshot", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .registry_id,
            Some(5)
        );

        // Attachment selectors only count Paste/Import/Screenshot (#1 and #5)
        assert_eq!(
            resolve_local_image("attachment:1", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .path,
            p_att
        );
        assert_eq!(
            resolve_local_image("attachment:2", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .path,
            p_shot
        );
        assert_eq!(
            resolve_local_image("attachment", &ctx, EmptyFallback::LatestAttachment)
                .unwrap()
                .path,
            p_shot
        );
        let err = resolve_local_image("attachment:3", &ctx, EmptyFallback::LatestAttachment)
            .unwrap_err()
            .to_string();
        assert!(err.contains("only 2 attachment(s) staged"), "{err}");
        assert!(err.contains("attachment:1 = "), "{err}");
        assert!(err.contains("attachment:2 = "), "{err}");
        assert!(err.contains("Use `attachment` for the latest."), "{err}");

        // Invalid / missing handles fail fast.
        assert!(resolve_local_image("i#0", &ctx, EmptyFallback::LatestAttachment).is_err());
        assert!(resolve_local_image("i#99", &ctx, EmptyFallback::LatestAttachment).is_err());
        assert!(resolve_local_image("#1", &ctx, EmptyFallback::LatestAttachment).is_err());
        assert!(resolve_local_image("img:abc", &ctx, EmptyFallback::LatestAttachment).is_err());
    }

    #[test]
    fn empty_fallback_respects_mode() {
        let tmp = tempfile::tempdir().unwrap();
        let reg = Arc::new(SessionImageRegistry::new().unwrap());
        let src_gen = make_png(tmp.path(), "gen.png");
        let e_gen = reg
            .register_external(&src_gen, ImageKind::Generated, None)
            .unwrap();
        let ctx = make_ctx(tmp.path(), reg);

        let err = resolve_local_image("attachment:1", &ctx, EmptyFallback::LatestAttachment)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no user attachments staged"), "{err}");
        assert!(err.contains("`last_generated`"), "{err}");
        assert!(!err.contains("Use `attachment` for the latest."), "{err}");
        assert!(!err.contains("No images are staged"), "{err}");

        assert!(resolve_local_image("", &ctx, EmptyFallback::LatestAttachment).is_err());
        assert_eq!(
            resolve_local_image("", &ctx, EmptyFallback::LatestAttachmentOrGenerated).unwrap(),
            ResolvedImage {
                path: e_gen.path,
                registry_id: Some(1)
            }
        );
    }
}
