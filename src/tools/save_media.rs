//! `save_media` — promote a produced or attached image, video, or audio file
//! into the persistent media output directory (`app.media_save_dir`, defaulting
//! to `~/.local/share/archon/output/{images,videos,audio}`).

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        resolve_input_audio_local, resolve_input_video, resolve_session_audio_token,
        resolve_session_video_token,
    },
    image_ref::{EmptyFallback, resolve_local_image, resolve_session_selector},
};
use crate::{
    config::Config,
    external_files::{MediaFileKind, classify_media_path},
    media_save::{format_save_summary, resolve_media_save_dir, save_media_file},
};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveMediaArgs {
    /// Media target to save: a session handle (`i#N`, `v#N`, `a#N`), selector
    /// (`last_generated`, `last_edited`, `img:last`, `last_video`,
    /// `last_edited_video`, `last_audio`, `last_edited_audio`), or local media
    /// file path (image, video, or audio).
    pub target: String,
    /// Optional custom filename (without directory separators). When omitted,
    /// preserves the source filename. The source extension is preserved
    /// automatically if omitted from `name`.
    #[serde(default)]
    pub name: Option<String>,
}

fn resolve_target(raw: &str, ctx: &ToolContext) -> Result<(PathBuf, MediaFileKind)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!(
            "`target` is required. Pass a session handle (`i#N`, `v#N`, `a#N`), selector (`last_generated`, `last_video`, `last_audio`), or local media file path."
        );
    }

    if let Some(res) = resolve_session_selector(trimmed, ctx) {
        let resolved = res?;
        return Ok((resolved.path, MediaFileKind::Image));
    }
    if let Some(res) = resolve_session_video_token(trimmed, ctx) {
        return Ok((res?, MediaFileKind::Video));
    }
    if let Some(res) = resolve_session_audio_token(trimmed, ctx) {
        return Ok((res?, MediaFileKind::Audio));
    }

    let kind = classify_media_path(Path::new(trimmed)).ok_or_else(|| {
        anyhow::anyhow!(
            "Unrecognized media target '{trimmed}'. Pass a session handle (`i#N`, `v#N`, `a#N`), selector (`last_generated`, `last_video`, `last_audio`), or a local image/video/audio path."
        )
    })?;

    let path = match kind {
        MediaFileKind::Image => {
            resolve_local_image(trimmed, ctx, EmptyFallback::LatestAttachment)?.path
        }
        MediaFileKind::Video => resolve_input_video(trimmed, ctx)?,
        MediaFileKind::Audio => resolve_input_audio_local(trimmed, ctx)?,
    };

    Ok((path, kind))
}

impl ToolMeta for Tool {
    const NAME: &'static str = "save_media";
    const DESCRIPTION: &'static str = "Copy a produced or attached image, video, or audio file into the persistent media output directory (default: `~/.local/share/archon/output/{images,videos,audio}`) so it is kept beyond the ephemeral cache. Accepts session handles (`i#N`, `v#N`, `a#N`), selectors (`last_generated`, `last_edited`, `last_video`, `last_audio`, etc.), or local media paths, with an optional custom filename.";
    const PARAM_HINT: &'static str = "<i#N|v#N|a#N|path> [name=<filename>]";
    const SHORT_SUMMARY: &'static str =
        "Save an image, video, or audio file to the persistent media output folder.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = SaveMediaArgs;

    fn positional_keys(_token: &str, _map: &Map<String, Value>) -> &'static [&'static str] {
        &["target", "name"]
    }

    fn header_label(args: &Value) -> Option<String> {
        let target = args
            .get("target")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        Some(match name {
            Some(n) => format!("{target} -> {n}"),
            None => target.to_string(),
        })
    }

    fn format_approval(
        out: &mut String,
        _args: &Value,
        obj: &Map<String, Value>,
        config: &Config,
        _active_skill: Option<&str>,
    ) {
        if let Some(target) = obj.get("target").and_then(Value::as_str) {
            let _ = writeln!(out, "  target: {target}");
        }
        if let Some(name) = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let _ = writeln!(out, "  name: {name}");
        }
        let ws = super::workspace_root_from_config(config)
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let save_dir = resolve_media_save_dir(&config.app.media_save_dir, &ws);
        let _ = writeln!(out, "  output_dir: {}", save_dir.display());
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let (src_path, kind) = resolve_target(&args.target, ctx)?;
        let save_root = resolve_media_save_dir(&ctx.config.app.media_save_dir, &ctx.root);
        let custom_name = args.name.clone();
        let target_label = args.target.trim().to_string();

        let res = tokio::task::spawn_blocking(move || {
            save_media_file(&src_path, Some(kind), custom_name.as_deref(), &save_root)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Media save task failed: {e}"))??;

        Ok(format_save_summary(&target_label, &res))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::attachments::{ImageKind, SessionImageRegistry};
    use crate::tools::SessionToolState;
    use serde_json::json;
    use std::fs;
    use std::sync::Arc;

    fn make_ctx(
        root: &Path,
        save_dir: &Path,
        session_id: &str,
        attachments: Option<Arc<SessionImageRegistry>>,
    ) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.media_save_dir = save_dir.to_string_lossy().into_owned();
        ToolContext {
            root: root.to_path_buf(),
            active_skill: None,
            session_id: Some(session_id.to_string()),
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments,
            bg_tasks: None,
            max_output_size: 16_384,
        }
    }

    #[tokio::test]
    async fn save_media_tool_resolves_image_video_audio_handles_and_custom_name() {
        let ws = tempfile::tempdir().unwrap();
        let save_dir = tempfile::tempdir().unwrap();
        let sid = format!("save-media-tool-{}", std::process::id());

        let img_path = ws.path().join("gen_001.png");
        let vid_path = ws.path().join("clip_001.mp4");
        let aud_path = ws.path().join("track_001.flac");
        fs::write(&img_path, b"img-bytes").unwrap();
        fs::write(&vid_path, b"vid-bytes").unwrap();
        fs::write(&aud_path, b"aud-bytes").unwrap();

        let reg = Arc::new(SessionImageRegistry::new().unwrap());
        let img = reg
            .register_external(&img_path, ImageKind::Generated, None)
            .unwrap();
        let vid = crate::video_registry::register_generated_video(
            Some(&sid),
            vid_path.clone(),
            None,
            Default::default(),
        )
        .unwrap();
        let aud = crate::audio_registry::register_generated_audio(
            Some(&sid),
            aud_path.clone(),
            None,
            Default::default(),
        )
        .unwrap();

        let ctx = make_ctx(ws.path(), save_dir.path(), &sid, Some(reg));

        // Save image by handle with custom name
        let out = Tool::execute(
            SaveMediaArgs {
                target: format!("i#{}", img.id),
                name: Some("portrait_final".into()),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(out.contains("Saved i#"), "got: {out}");
        assert!(save_dir.path().join("images/portrait_final.png").is_file());

        // Save video by handle
        let out = Tool::execute(
            SaveMediaArgs {
                target: format!("v#{}", vid.id),
                name: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(out.contains("Saved v#"), "got: {out}");
        assert!(save_dir.path().join("videos/clip_001.mp4").is_file());

        // Save audio by selector (`last_audio`)
        let out = Tool::execute(
            SaveMediaArgs {
                target: "last_audio".into(),
                name: Some("theme_song".into()),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(out.contains("Saved last_audio"), "got: {out}");
        assert!(save_dir.path().join("audio/theme_song.flac").is_file());

        // Re-saving same audio handle with same name is idempotent
        let out = Tool::execute(
            SaveMediaArgs {
                target: format!("a#{}", aud.id),
                name: Some("theme_song".into()),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(out.contains("already saved"), "got: {out}");
    }

    #[tokio::test]
    async fn save_media_tool_rejects_non_media_files() {
        let ws = tempfile::tempdir().unwrap();
        let save_dir = tempfile::tempdir().unwrap();
        let secret = ws.path().join(".env");
        fs::write(&secret, b"SECRET=1").unwrap();

        let ctx = make_ctx(ws.path(), save_dir.path(), "save-media-reject", None);
        let err = Tool::execute(
            SaveMediaArgs {
                target: ".env".into(),
                name: None,
            },
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Unrecognized media target"));
    }

    #[test]
    fn save_media_tool_meta_and_header() {
        assert_eq!(
            Tool::header_label(&json!({ "target": "i#3" })).as_deref(),
            Some("i#3")
        );
        assert_eq!(
            Tool::header_label(&json!({ "target": "v#2", "name": "intro" })).as_deref(),
            Some("v#2 -> intro")
        );
        let cfg = Config::default();
        assert!(cfg.app.enabled_tools.iter().any(|t| t == "save_media"));
    }
}
