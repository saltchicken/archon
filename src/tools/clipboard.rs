//! `clipboard` — read from and write to the system clipboard.
//!
//! A thin, purpose-built wrapper over the existing Wayland/X11 clipboard layer
//! in [`crate::attachments`] (which prefers the Wayland data-control protocol
//! for Hyprland/Wayland and falls back to `arboard` on X11). It exposes four
//! subactions:
//!
//! - `read_text`  — pull the current clipboard text into the conversation.
//! - `read_image` — pull a clipboard image and attach it so the vision model
//!   can analyze it (falls back to a saved temp file when there is no active
//!   session attachment area, e.g. headless/subagent).
//! - `copy_text`  — place text onto the clipboard for one-click paste elsewhere.
//! - `copy_image` — place a local image (or a staged attachment) onto the
//!   clipboard.
//!
//! The clipboard is the universal handoff channel to the rest of the desktop
//! (IDE, browser, terminal, chat), so this tool bridges the agent's output and
//! the user's other tools. Because the clipboard may hold sensitive data
//! (passwords, API keys, private screenshots) and writes clobber whatever the
//! user had copied, all actions prompt for approval by default (users can opt
//! in via `app.auto_approve` in [`crate::config`]).

use super::{BlockingTool, ToolContext, ToolMeta, image_gen};
use crate::attachments::{
    copy_image_to_clipboard, copy_text_to_clipboard, read_image_from_clipboard,
    read_text_from_clipboard,
};
use crate::config::Config;
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub struct Tool;

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ClipboardAction {
    /// Read text from the system clipboard.
    ReadText,
    /// Read an image from the system clipboard and attach it for analysis.
    ReadImage,
    /// Copy text to the system clipboard.
    CopyText,
    /// Copy a local image (or a staged attachment) to the system clipboard.
    CopyImage,
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClipboardArgs {
    /// The clipboard operation to perform.
    action: ClipboardAction,
    /// Text to copy to the clipboard (action=`copy_text`). Required and non-empty for `copy_text`.
    #[serde(default)]
    text: String,
    /// Image source for `copy_image`: a local path (workspace or configured
    /// `read_roots`), or an attachment selector (`"attachment"` for the latest,
    /// `"attachment:N"` 1-based oldest-first). Defaults to the most recent
    /// staged attachment when omitted.
    #[serde(default)]
    image: String,
    /// Maximum characters to return for `read_text` (default 8000). Larger
    /// clipboard contents are truncated with a marker; raise this to see more.
    #[serde(default)]
    max_chars: Option<usize>,
}

/// Default character cap for `read_text` when `max_chars` is not supplied.
const DEFAULT_READ_CHARS: usize = 8000;

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Staged attachment paths for the active session (empty when none are staged).
fn attachments(ctx: &ToolContext) -> Vec<PathBuf> {
    ctx.attachments
        .as_ref()
        .map(|s| s.attachment_paths())
        .unwrap_or_default()
}

/// Truncate clipboard text to `cap` characters, appending a marker when the
/// source is longer. Pure so it can be unit-tested without a live clipboard.
fn truncate_clipboard_text(text: &str, cap: usize) -> String {
    let total = text.chars().count();
    if total <= cap {
        return text.to_string();
    }
    let head: String = text.chars().take(cap).collect();
    let mut out = String::with_capacity(head.len() + 96);
    out.push_str(&head);
    let _ = write!(
        out,
        "\n\n[TRUNCATED: clipboard text was {total} chars; showing the first {cap}. Re-run with a larger `max_chars` to see more.]"
    );
    out
}

/// Coerce a positional token to its natural JSON type (number/boolean) so that
/// `/clipboard read_text 500` yields `max_chars: 500`, matching the named-arg path
/// (`parse_manual_arg_value`) instead of the trait default's string coercion.
fn coerce_positional_value(raw: &str) -> Value {
    match raw {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ => {
            if let Ok(n) = raw.parse::<i64>() {
                return Value::Number(n.into());
            }
            if let Ok(n) = raw.parse::<u64>() {
                return Value::Number(n.into());
            }
            Value::String(raw.to_string())
        }
    }
}

/// Resolve the image source for `copy_image`: an attachment selector
/// (`"attachment"`, `"attachment:N"`) or a local path under the workspace /
/// configured `read_roots`. Mirrors [`super::image_ops`] input resolution.
fn resolve_copy_source(raw: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return attachments(ctx).into_iter().last().ok_or_else(|| {
            anyhow::anyhow!(
                "No image to copy. Pass `image=<path>` or attach an image in the TUI first."
            )
        });
    }

    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    if lower == "attachment" || lower == "attachment:last" {
        return attachments(ctx).into_iter().last().ok_or_else(|| {
            anyhow::anyhow!(
                "No attached image found for `{trimmed}`. Attach an image in the TUI first."
            )
        });
    }

    if let Some(idx) = lower.strip_prefix("attachment:") {
        let n: usize = idx.trim().parse().map_err(|_| {
            anyhow::anyhow!(
                "Invalid attachment selector `{trimmed}`. Use `attachment` (latest) or a 1-based index like `attachment:1`."
            )
        })?;
        if n < 1 {
            bail!("Attachment index must be >= 1, got {n}.");
        }
        return attachments(ctx).into_iter().nth(n - 1).ok_or_else(|| {
            anyhow::anyhow!("Attachment `{trimmed}` not found (attach at least {n} image(s)).")
        });
    }

    // Allow the configured image output directory (shared with `image_gen`) and
    // the system temp dir, mirroring `image_ops::resolve_local_image`, so a
    // freshly generated image can be copied without adding it to `read_roots`.
    let output_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    let expanded = shellexpand::tilde(trimmed);
    let candidate = Path::new(expanded.as_ref());
    let temp_dir = std::env::temp_dir();
    let allowed = if candidate.is_absolute() {
        image_gen::canonical_if_under_root(candidate, &output_dir)
            .map(|c| (c, output_dir.as_path()))
            .or_else(|| {
                image_gen::canonical_if_under_root(candidate, &temp_dir)
                    .map(|c| (c, temp_dir.as_path()))
            })
    } else {
        image_gen::canonical_if_under_root(&ctx.root.join(candidate), &output_dir)
            .map(|c| (c, output_dir.as_path()))
    };
    if let Some((canon, base_dir)) = allowed {
        if !canon.is_file() {
            bail!("Image is not a file: {}", canon.display());
        }
        let canon_base = dunce::canonicalize(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
        let rel = canon.strip_prefix(&canon_base).unwrap_or(&canon);
        let (exclude_set, neg_exclude_set) = ctx.build_exclude_globsets(&[], true)?;
        ctx.check_rel_path_allowed_read_root(rel, &exclude_set, &neg_exclude_set)?;
        return Ok(canon);
    }

    let p = ctx.resolve_readable_path(expanded.as_ref())?;
    if !p.is_file() {
        bail!("Image is not a file: {}", p.display());
    }
    Ok(p)
}

// ── Action implementations ───────────────────────────────────────────────────

fn do_read_text(max_chars: Option<usize>) -> Result<String> {
    let text = read_text_from_clipboard()?;
    Ok(truncate_clipboard_text(
        &text,
        max_chars.unwrap_or(DEFAULT_READ_CHARS),
    ))
}

fn do_read_image(ctx: &ToolContext) -> Result<String> {
    // Preferred path: stage into the active session so the vision model can see
    // it on the next turn (and the TUI renders it inline via the `image:` token).
    if let Some(staging) = ctx.attachments.as_ref() {
        let path = staging.paste_clipboard()?;
        let mut out = String::new();
        let _ = write!(out, "image: {}", path.display());
        let _ = writeln!(
            out,
            "\nClipboard image attached to the conversation — you can now analyze it."
        );
        return Ok(out);
    }

    // No active session attachment area (headless / subagent / test): persist to
    // a temp file so the result is still usable, and say so.
    let img = read_image_from_clipboard()?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros();
    let path = std::env::temp_dir().join(format!("archon_clipboard_{ts}.png"));
    img.save_with_format(&path, image::ImageFormat::Png)?;
    let mut out = String::new();
    let _ = write!(out, "image: {}", path.display());
    let _ = writeln!(
        out,
        "\nNo active session to attach to (headless/subagent), so the clipboard image was saved to a temp file instead."
    );
    Ok(out)
}

fn do_copy_text(text: &str) -> Result<String> {
    if text.trim().is_empty() {
        bail!("`text` is required and cannot be empty for `copy_text`.");
    }
    copy_text_to_clipboard(text)?;
    Ok(format!(
        "Copied {} character(s) to the system clipboard.",
        text.chars().count()
    ))
}

fn do_copy_image(ctx: &ToolContext, image: &str) -> Result<String> {
    let path = resolve_copy_source(image, ctx)?;
    copy_image_to_clipboard(&path)?;
    Ok(format!(
        "Copied image to the system clipboard: {}",
        path.display()
    ))
}

// ── Tool impls ───────────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "clipboard";
    const DESCRIPTION: &'static str = "Read from or write to the system clipboard. `read_text`/`read_image` pull the current clipboard contents (an image is attached for vision analysis); `copy_text`/`copy_image` place text or an image onto the clipboard so you can paste it into other apps.";
    const SUBACTIONS: &'static [&'static str] =
        &["read_text", "read_image", "copy_text", "copy_image"];
    const DEFAULT_ACTION: Option<&'static str> = Some("read_text");
    const PARAM_HINT: &'static str =
        "<read_text|read_image|copy_text|copy_image> [text=... | image=... | max_chars=N]";
    const SHORT_SUMMARY: &'static str =
        "Read text/image from, or copy text/image to, the system clipboard.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = ClipboardArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str) {
            Some("copy_image") => &["image"],
            Some("read_text") => &["max_chars"],
            Some("read_image") => &[],
            _ => &["text"],
        }
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, Value>) {
        if let Some(&k) = Self::positional_keys(token, map)
            .iter()
            .find(|&&k| !map.contains_key(k))
        {
            map.insert(k.into(), coerce_positional_value(token));
        }
    }

    fn format_approval(
        out: &mut String,
        _args: &Value,
        obj: &serde_json::Map<String, Value>,
        _config: &Config,
        _active_skill: Option<&str>,
    ) {
        match obj.get("action").and_then(Value::as_str).unwrap_or("") {
            "copy_text" => {
                if let Some(text) = obj.get("text").and_then(Value::as_str) {
                    out.push_str("\n--- TEXT (to clipboard) ---\n");
                    out.push_str(text);
                    out.push('\n');
                } else {
                    super::executor::approval::format_generic_approval(out, obj);
                }
            }
            "copy_image" => {
                if let Some(img) = obj.get("image").and_then(Value::as_str) {
                    let _ = writeln!(out, "  image: {img}");
                } else {
                    out.push_str("  (most recent staged attachment)\n");
                }
            }
            "read_text" | "read_image" => {
                out.push_str("  (reads the current system clipboard contents)\n");
            }
            _ => super::executor::approval::format_generic_approval(out, obj),
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            ClipboardAction::ReadText => do_read_text(args.max_chars),
            ClipboardAction::ReadImage => do_read_image(ctx),
            ClipboardAction::CopyText => do_copy_text(&args.text),
            ClipboardAction::CopyImage => do_copy_image(ctx, &args.image),
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────
//
// Live clipboard read/write requires a display (Wayland/X11) and is therefore
// not exercised here. These tests cover the pure logic: argument parsing,
// text truncation, and attachment/path resolution for `copy_image`.

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::attachments::ImageStaging;
    use crate::config::Config;
    use crate::tools::{SessionToolState, parse_args};
    use image::{ImageBuffer, Rgba};
    use std::{path::Path, sync::Arc};

    fn make_png(dir: &Path) -> PathBuf {
        let p = dir.join("shot.png");
        ImageBuffer::from_fn(2, 2, |x, y| Rgba([x as u8, y as u8, 128, 255]))
            .save(&p)
            .unwrap();
        p
    }

    fn ctx_with_attachments(dir: &Path, staging: Arc<ImageStaging>) -> ToolContext {
        ToolContext {
            root: dunce::canonicalize(dir).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: Some(staging),
            bg_tasks: None,
        }
    }

    #[test]
    fn parse_args_defaults_and_coerces() {
        // Bare action with no other fields.
        let a: ClipboardArgs =
            parse_args(&serde_json::json!({ "action": "read_text" }), "clipboard").unwrap();
        assert_eq!(a.action, ClipboardAction::ReadText);
        assert!(a.text.is_empty());
        assert!(a.image.is_empty());
        assert!(a.max_chars.is_none());

        // `max_chars` as a string is coerced to an integer.
        let b: ClipboardArgs = parse_args(
            &serde_json::json!({ "action": "read_text", "max_chars": "1234" }),
            "clipboard",
        )
        .unwrap();
        assert_eq!(b.max_chars, Some(1234));

        // copy_text carries its text.
        let c: ClipboardArgs = parse_args(
            &serde_json::json!({ "action": "copy_text", "text": "hello" }),
            "clipboard",
        )
        .unwrap();
        assert_eq!(c.action, ClipboardAction::CopyText);
        assert_eq!(c.text, "hello");

        // Unknown fields are rejected.
        assert!(
            parse_args::<ClipboardArgs>(
                &serde_json::json!({ "action": "read_text", "bogus": 1 }),
                "clipboard"
            )
            .is_err()
        );
    }

    #[test]
    fn truncate_keeps_short_text_intact() {
        assert_eq!(truncate_clipboard_text("hello", 8000), "hello");
        // Exactly at the cap is not truncated.
        let s = "abcdef";
        assert_eq!(truncate_clipboard_text(s, 6), s);
    }

    #[test]
    fn truncate_caps_long_text_and_marks_it() {
        let long = "x".repeat(10_000);
        let out = truncate_clipboard_text(&long, 8000);
        assert!(out.starts_with(&"x".repeat(8000)));
        assert!(out.contains("[TRUNCATED:"));
        assert!(out.contains("10000 chars"));
        assert!(out.contains("first 8000"));
    }

    #[test]
    fn truncate_respects_char_boundaries_for_multibyte() {
        // 5 emoji (each multi-byte) with a cap of 3 must cut on a char boundary.
        let text = "😀😀😀😀😀";
        let out = truncate_clipboard_text(text, 3);
        assert_eq!(out.chars().take(3).collect::<String>(), "😀😀😀");
        assert!(out.contains("[TRUNCATED:"));
    }

    #[test]
    fn resolve_copy_source_handles_attachment_selectors() {
        let dir = tempfile::tempdir().unwrap();
        let staging = Arc::new(ImageStaging::new().unwrap());
        let src = make_png(dir.path());
        let first = staging.import_file(&src).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        let second = staging.import_file(&src).unwrap();
        let ctx = ctx_with_attachments(dir.path(), staging);

        // `attachment` -> latest (second).
        assert_eq!(resolve_copy_source("attachment", &ctx).unwrap(), second);
        // `@attachment` prefix is tolerated.
        assert_eq!(resolve_copy_source("@attachment", &ctx).unwrap(), second);
        // 1-based index, oldest-first.
        assert_eq!(resolve_copy_source("attachment:1", &ctx).unwrap(), first);
        assert_eq!(resolve_copy_source("attachment:2", &ctx).unwrap(), second);

        // Out-of-range and invalid selectors error cleanly.
        assert!(resolve_copy_source("attachment:3", &ctx).is_err());
        assert!(resolve_copy_source("attachment:0", &ctx).is_err());
        assert!(resolve_copy_source("attachment:abc", &ctx).is_err());
    }

    #[test]
    fn resolve_copy_source_empty_defaults_to_latest_attachment() {
        let dir = tempfile::tempdir().unwrap();
        let staging = Arc::new(ImageStaging::new().unwrap());
        let src = make_png(dir.path());
        let staged = staging.import_file(&src).unwrap();
        let ctx = ctx_with_attachments(dir.path(), staging);
        assert_eq!(resolve_copy_source("", &ctx).unwrap(), staged);
    }

    #[test]
    fn resolve_copy_source_rejects_when_no_attachments() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ctx_with_attachments(dir.path(), Arc::new(ImageStaging::new().unwrap()));
        assert!(resolve_copy_source("attachment", &ctx).is_err());
        assert!(resolve_copy_source("", &ctx).is_err());
    }

    #[test]
    fn resolve_copy_source_accepts_workspace_relative_path() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path());
        let staging = Arc::new(ImageStaging::new().unwrap());
        let ctx = ctx_with_attachments(dir.path(), staging);
        // `shot.png` is at the workspace root.
        assert_eq!(resolve_copy_source("shot.png", &ctx).unwrap(), src);
    }

    #[test]
    fn resolve_copy_source_reaches_configured_image_output_dir() {
        let ws = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let staging = Arc::new(ImageStaging::new().unwrap());
        let mut config = Config::default();
        config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();

        // A PNG in the configured output dir (outside the workspace) must resolve,
        // mirroring `image_ops` — this is the "generate -> copy" workflow.
        let img = make_png(out_dir.path());

        let ctx = ToolContext {
            root: dunce::canonicalize(ws.path()).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config,
            attachments: Some(staging),
            bg_tasks: None,
        };

        let resolved = resolve_copy_source(img.to_str().unwrap(), &ctx).unwrap();
        assert!(resolved.is_file());
        assert!(resolved.starts_with(dunce::canonicalize(out_dir.path()).unwrap()));
    }

    #[test]
    fn resolve_copy_source_blocks_secret_files_in_image_output_dir() {
        let ws = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let staging = Arc::new(ImageStaging::new().unwrap());
        let mut config = Config::default();
        config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();

        let secret = out_dir.path().join(".env");
        std::fs::write(&secret, "SECRET=1\n").unwrap();

        let ctx = ToolContext {
            root: dunce::canonicalize(ws.path()).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config,
            attachments: Some(staging),
            bg_tasks: None,
        };

        assert!(resolve_copy_source(secret.to_str().unwrap(), &ctx).is_err());
    }

    #[test]
    fn positional_keys_route_per_action() {
        use crate::tools::manual::parse_manual_tool_call;

        let (copy_img, _) = parse_manual_tool_call("clipboard copy_image shot.png").unwrap();
        assert_eq!(copy_img.function.arguments["action"], "copy_image");
        assert_eq!(copy_img.function.arguments["image"], "shot.png");
        assert!(copy_img.function.arguments.get("text").is_none());

        let (read_txt, _) = parse_manual_tool_call("clipboard read_text 500").unwrap();
        assert_eq!(read_txt.function.arguments["action"], "read_text");
        assert_eq!(read_txt.function.arguments["max_chars"], 500);
        assert!(read_txt.function.arguments.get("text").is_none());

        let (copy_txt, _) = parse_manual_tool_call("clipboard copy_text hello").unwrap();
        assert_eq!(copy_txt.function.arguments["action"], "copy_text");
        assert_eq!(copy_txt.function.arguments["text"], "hello");
    }

    #[test]
    fn copy_text_rejects_empty() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ctx_with_attachments(dir.path(), Arc::new(ImageStaging::new().unwrap()));
        assert!(do_copy_text("").is_err());
        assert!(do_copy_text("   ").is_err());
        let _ = ctx;
    }

    #[test]
    fn format_approval_renders_each_action() {
        let config = Config::default();
        let null_args = Value::Null;
        let obj = |v: serde_json::Value| v.as_object().unwrap().clone();

        // copy_text shows the text block.
        let mut out = String::new();
        Tool::format_approval(
            &mut out,
            &null_args,
            &obj(serde_json::json!({ "action": "copy_text", "text": "hello world" })),
            &config,
            None,
        );
        assert!(out.contains("--- TEXT (to clipboard) ---"), "{out}");
        assert!(out.contains("hello world"), "{out}");

        // copy_image shows the image path.
        let mut out = String::new();
        Tool::format_approval(
            &mut out,
            &null_args,
            &obj(serde_json::json!({ "action": "copy_image", "image": "out.png" })),
            &config,
            None,
        );
        assert!(out.contains("image: out.png"), "{out}");

        // copy_image without an image notes the default attachment.
        let mut out = String::new();
        Tool::format_approval(
            &mut out,
            &null_args,
            &obj(serde_json::json!({ "action": "copy_image" })),
            &config,
            None,
        );
        assert!(out.contains("most recent staged attachment"), "{out}");

        // read actions note the clipboard read.
        for action in ["read_text", "read_image"] {
            let mut out = String::new();
            Tool::format_approval(
                &mut out,
                &null_args,
                &obj(serde_json::json!({ "action": action })),
                &config,
                None,
            );
            assert!(
                out.contains("reads the current system clipboard contents"),
                "{out}"
            );
        }

        // Unknown action falls back to the generic formatter (surfaces the key).
        let mut out = String::new();
        Tool::format_approval(
            &mut out,
            &null_args,
            &obj(serde_json::json!({ "action": "bogus" })),
            &config,
            None,
        );
        assert!(out.contains("bogus"), "{out}");
    }
}
