//! `image_analyze` — inspect local images (or staged attachments) using a
//! vision-capable model and return its text analysis.
//!
//! Unlike attaching images directly to the main conversation, this delegates
//! visual inspection to a one-shot call against the configured
//! `app.vision_model` (or an explicit per-call `model` override, falling back
//! to the active session model and then `default_model`). That keeps the main
//! context window clean when scanning many images (e.g. captioning a LoRA
//! dataset) and works even when the active session model is text-only.

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::progress::TOOL_ACTIVE_MODEL,
    image_ref::{EmptyFallback, resolve_local_image},
};
use crate::attachments::ImageStaging;
use crate::config::Config;
use crate::provider::Provider;
use anyhow::{Context, Result, bail};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

const DEFAULT_PROMPT: &str = "Describe this image in clear, objective detail.";
const DEFAULT_MAX_DIM: u32 = 1280;
const MIN_MAX_DIM: u32 = 64;
const JPEG_QUALITY: u8 = 85;
const MAX_IMAGES_PER_CALL: usize = 8;
const MAX_IMAGE_FILE_BYTES: u64 = 25 * 1024 * 1024;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageAnalyzeArgs {
    /// Local image path (workspace, `read_roots`, ComfyUI output dir, or temp
    /// dir) or attachment selector (`"attachment"`, `"attachment:1"`).
    /// Defaults to the latest staged attachment when both `image` and `images`
    /// are omitted.
    #[serde(default)]
    image: Option<String>,
    /// Optional list of image paths or attachment selectors (up to 8) to send
    /// together in a single vision request (e.g. for comparing images). Cannot
    /// be combined with `image`.
    #[serde(default)]
    images: Vec<String>,
    /// Question or instruction for the vision model (defaults to an objective
    /// detailed description).
    #[serde(default)]
    prompt: Option<String>,
    /// Optional system prompt to steer formatting or rules (e.g. LoRA
    /// captioning guidelines).
    #[serde(default)]
    system_prompt: Option<String>,
    /// Optional model override (overrides `app.vision_model`, active session
    /// model, and `default_model`).
    #[serde(default)]
    model: Option<String>,
    /// Maximum edge length in pixels when downscaling large images before
    /// encoding (default: 1280; set to 0 to send original dimensions).
    #[serde(default)]
    max_dim: Option<u32>,
}

/// Resolves the vision model with precedence:
/// 1. Explicit per-call `requested` override
/// 2. Configured `app.vision_model`
/// 3. Active session model (when running inside a `CoreEngine` turn)
/// 4. Configured `config.startup_model()`
pub(super) fn resolve_vision_model(
    config: &Config,
    active_model: Option<&str>,
    requested: Option<&str>,
) -> String {
    for candidate in [requested, config.app.vision_model.as_deref(), active_model] {
        if let Some(model) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            return model.to_string();
        }
    }
    config.startup_model()
}

fn provider_label(provider: Provider) -> &'static str {
    match provider {
        Provider::Gemini => "gemini (remote API)",
        Provider::Ollama => "ollama (local)",
    }
}

fn normalize_max_dim(raw: Option<u32>) -> u32 {
    match raw {
        None => DEFAULT_MAX_DIM,
        Some(0) => 0,
        Some(n) => n.max(MIN_MAX_DIM),
    }
}

fn collect_selectors(args: &ImageAnalyzeArgs) -> Result<Vec<String>> {
    let single = args
        .image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let list: Vec<String> = args
        .images
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    if single.is_some() && !list.is_empty() {
        bail!("Pass either `image` or `images`, not both.");
    }

    let selectors = if let Some(s) = single {
        vec![s.to_string()]
    } else if !list.is_empty() {
        list
    } else {
        // Empty selector asks `resolve_input_image` for the latest attachment.
        vec![String::new()]
    };

    if selectors.len() > MAX_IMAGES_PER_CALL {
        bail!(
            "Too many images ({}); at most {MAX_IMAGES_PER_CALL} can be analyzed in a single call.",
            selectors.len()
        );
    }

    Ok(selectors)
}

fn is_web_image_format(fmt: ImageFormat) -> bool {
    matches!(
        fmt,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
    )
}

fn encode_image_bytes(img: &DynamicImage, has_alpha: bool) -> Result<(Vec<u8>, &'static str)> {
    let mut out = Vec::new();
    if has_alpha {
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .context("Failed to encode image as PNG")?;
        Ok((out, "png"))
    } else {
        let rgb = img.to_rgb8();
        let mut enc = JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
        enc.encode_image(&rgb)
            .context("Failed to encode image as JPEG")?;
        Ok((out, "jpeg"))
    }
}

struct EncodedImage {
    path: PathBuf,
    b64: String,
    orig_dims: (u32, u32),
    sent_dims: (u32, u32),
    format_label: &'static str,
    bytes_sent: usize,
}

/// Reads an image file, optionally downscales it so its longest edge is at most
/// `max_dim`, preserves original bytes when no resize is needed and the format
/// is already supported by Gemini/Ollama, and returns the base64 payload.
fn encode_image_for_vision(path: &Path, max_dim: u32) -> Result<EncodedImage> {
    let meta = fs::metadata(path)
        .with_context(|| format!("Cannot inspect image file: {}", path.display()))?;
    if meta.len() > MAX_IMAGE_FILE_BYTES {
        bail!(
            "Image '{}' is too large ({} bytes; limit is {} bytes).",
            path.display(),
            meta.len(),
            MAX_IMAGE_FILE_BYTES
        );
    }

    let raw_bytes =
        fs::read(path).with_context(|| format!("Cannot read image file: {}", path.display()))?;
    let detected_fmt = image::guess_format(&raw_bytes).ok();
    let img = image::load_from_memory(&raw_bytes)
        .with_context(|| format!("Cannot decode image file: {}", path.display()))?;
    let orig_dims = (img.width(), img.height());

    let needs_resize = max_dim > 0 && (orig_dims.0 > max_dim || orig_dims.1 > max_dim);
    let (bytes, sent_dims, format_label) = if needs_resize {
        let resized = img.resize(max_dim, max_dim, FilterType::Triangle);
        let dims = (resized.width(), resized.height());
        let (encoded, label) = encode_image_bytes(&resized, resized.color().has_alpha())?;
        (encoded, dims, label)
    } else if let Some(fmt) = detected_fmt.filter(|&f| is_web_image_format(f)) {
        let label = match fmt {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::WebP => "webp",
            _ => "image",
        };
        (raw_bytes, orig_dims, label)
    } else {
        let (encoded, label) = encode_image_bytes(&img, img.color().has_alpha())?;
        (encoded, orig_dims, label)
    };

    let bytes_sent = bytes.len();
    let b64 = ImageStaging::encode_bytes(&bytes);
    Ok(EncodedImage {
        path: path.to_path_buf(),
        b64,
        orig_dims,
        sent_dims,
        format_label,
        bytes_sent,
    })
}

fn format_response(
    encoded: &[EncodedImage],
    model: &str,
    provider: Provider,
    text: &str,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Model: {model} ({})", provider_label(provider));
    for item in encoded {
        let name = item
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .map_or_else(|| item.path.display().to_string(), String::from);
        let kb = (item.bytes_sent / 1024).max(1);
        if item.orig_dims == item.sent_dims {
            let _ = writeln!(
                out,
                "Image: {name} ({}x{}, {}, ~{kb} KB)",
                item.orig_dims.0, item.orig_dims.1, item.format_label
            );
        } else {
            let _ = writeln!(
                out,
                "Image: {name} ({}x{} -> {}x{}, {}, ~{kb} KB)",
                item.orig_dims.0,
                item.orig_dims.1,
                item.sent_dims.0,
                item.sent_dims.1,
                item.format_label
            );
        }
    }
    out.push('\n');
    out.push_str(text.trim());
    out
}

impl ToolMeta for Tool {
    const NAME: &'static str = "image_analyze";
    const DESCRIPTION: &'static str = "Inspect local images (workspace, read_roots, ComfyUI output dir, or staged attachments) using a vision-capable model and return its text description or answer. Keeps raw image bytes out of the main conversation context.";
    const PARAM_HINT: &'static str = "[image] [prompt=...] [model=...]";
    const SHORT_SUMMARY: &'static str =
        "Analyze or describe local images (or attachments) using a vision-capable model.";
    type Args = ImageAnalyzeArgs;

    fn positional_keys(token: &str, map: &Map<String, Value>) -> &'static [&'static str] {
        let _ = token;
        if !map.contains_key("image") && !map.contains_key("images") {
            &["image"]
        } else {
            &["prompt"]
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        if let Some(arr) = args.get("images").and_then(Value::as_array) {
            let items: Vec<&str> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !items.is_empty() {
                return Some(if items.len() == 1 {
                    let s = items[0];
                    Path::new(s)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(s)
                        .to_string()
                } else {
                    format!("{} images", items.len())
                });
            }
        }
        let img = args
            .get("image")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if img.is_empty() {
            return Some("attachment".to_string());
        }
        let label = Path::new(img)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(img);
        Some(label.to_string())
    }

    fn format_approval(
        out: &mut String,
        args: &Value,
        _obj: &Map<String, Value>,
        config: &Config,
        _active_skill: Option<&str>,
    ) {
        let active_model = TOOL_ACTIVE_MODEL.try_with(Clone::clone).ok();
        let req_model = args.get("model").and_then(Value::as_str);
        let model = resolve_vision_model(config, active_model.as_deref(), req_model);
        let provider = config.provider_for(&model);

        let single = args
            .get("image")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let list: Vec<&str> = args
            .get("images")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        if let Some(s) = single {
            let _ = writeln!(out, "  image: {s}");
        }
        if !list.is_empty() {
            let _ = writeln!(out, "  images ({}): {}", list.len(), list.join(", "));
        } else if single.is_none() {
            let _ = writeln!(out, "  image: latest attachment");
        }

        let _ = writeln!(
            out,
            "  target model: {model} ({})",
            provider_label(provider)
        );
        if matches!(provider, Provider::Gemini) {
            out.push_str("  note: sends encoded image bytes to the remote Gemini API\n");
        }
        let max_dim = normalize_max_dim(
            args.get("max_dim")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
        );
        if max_dim == 0 {
            out.push_str("  max_dim: original\n");
        } else {
            let _ = writeln!(out, "  max_dim: {max_dim}px");
        }
        if let Some(sys) = args
            .get("system_prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let _ = write!(out, "\n--- SYSTEM PROMPT ---\n{sys}\n");
        }
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_PROMPT);
        let _ = write!(out, "\n--- PROMPT ---\n{prompt}\n");

        if single.is_some() && !list.is_empty() {
            super::executor::approval::append_warning(
                out,
                &anyhow::anyhow!("Pass either `image` or `images`, not both"),
            );
        } else if list.len() > MAX_IMAGES_PER_CALL {
            super::executor::approval::append_warning(
                out,
                &anyhow::anyhow!(
                    "Too many images ({}); at most {MAX_IMAGES_PER_CALL} can be analyzed in a single call",
                    list.len()
                ),
            );
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let selectors = collect_selectors(&args)?;
        let max_dim = normalize_max_dim(args.max_dim);
        let prompt = args
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_PROMPT)
            .to_string();
        let system_prompt = args
            .system_prompt
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .to_string();

        let active_model = TOOL_ACTIVE_MODEL.try_with(Clone::clone).ok();
        let model =
            resolve_vision_model(&ctx.config, active_model.as_deref(), args.model.as_deref());
        let provider = ctx.config.provider_for(&model);
        let client = provider.build_client(&ctx.config)?;
        let num_ctx = ctx.config.context_for_model(&model);

        let ctx_clone = ctx.clone();
        let mut encoded = tokio::task::spawn_blocking(move || -> Result<Vec<EncodedImage>> {
            let mut items = Vec::with_capacity(selectors.len());
            for sel in &selectors {
                let resolved = resolve_local_image(sel, &ctx_clone, EmptyFallback::LatestAttachment)?;
                items.push(encode_image_for_vision(&resolved.path, max_dim)?);
            }
            Ok(items)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Image encoding task panicked: {e}"))??;

        let images_b64: Vec<String> = encoded
            .iter_mut()
            .map(|i| std::mem::take(&mut i.b64))
            .collect();
        let (text, _pt, _et) = provider
            .complete_oneshot_with_image(
                client,
                model.clone(),
                ctx.config.clone(),
                num_ctx,
                &system_prompt,
                prompt,
                images_b64,
            )
            .await
            .map_err(|err| {
                let hint = if ctx
                    .config
                    .app
                    .vision_model
                    .as_deref()
                    .is_none_or(|s| s.trim().is_empty())
                {
                    " Hint: set `app.vision_model` in config.toml to a vision-capable model."
                } else {
                    ""
                };
                anyhow::anyhow!(
                    "Vision model '{model}' ({}) failed: {err}.{hint}",
                    provider_label(provider)
                )
            })?;

        if text.trim().is_empty() {
            bail!(
                "Vision model '{model}' ({}) returned an empty response. \
                 Verify that this model supports vision inputs (or set `app.vision_model`).",
                provider_label(provider)
            );
        }

        Ok(format_response(&encoded, &model, provider, &text))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::tools::SessionToolState;
    use image::{ImageBuffer, Rgb, Rgba};
    use serde_json::json;

    fn test_ctx(dir: &Path) -> ToolContext {
        let cfg = Config {
            workspace: Some(dir.to_string_lossy().into_owned()),
            ..Config::default()
        };
        ToolContext {
            root: dunce::canonicalize(dir).unwrap(),
            max_output_size: 8192,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    fn write_rgb_jpeg(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let path = dir.join(name);
        let img = ImageBuffer::from_fn(w, h, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        });
        img.save_with_format(&path, ImageFormat::Jpeg).unwrap();
        path
    }

    fn write_rgba_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let path = dir.join(name);
        let img = ImageBuffer::from_fn(w, h, |x, y| {
            Rgba([(x % 256) as u8, (y % 256) as u8, 128, 180])
        });
        img.save_with_format(&path, ImageFormat::Png).unwrap();
        path
    }

    #[test]
    fn resolve_vision_model_follows_precedence() {
        let mut cfg = Config::default();
        cfg.app.default_model = "startup-model".into();

        assert_eq!(resolve_vision_model(&cfg, None, None), "startup-model");
        assert_eq!(
            resolve_vision_model(&cfg, Some("session-model"), None),
            "session-model"
        );

        cfg.app.vision_model = Some("gemini-2.0-flash".into());
        assert_eq!(
            resolve_vision_model(&cfg, Some("session-model"), None),
            "gemini-2.0-flash"
        );
        assert_eq!(
            resolve_vision_model(&cfg, Some("session-model"), Some("llava:7b")),
            "llava:7b"
        );
        // Blank overrides are ignored.
        assert_eq!(
            resolve_vision_model(&cfg, Some("session-model"), Some("   ")),
            "gemini-2.0-flash"
        );
    }

    #[test]
    fn collect_selectors_validates_inputs_and_caps() {
        let default_args = ImageAnalyzeArgs {
            image: None,
            images: vec![],
            prompt: None,
            system_prompt: None,
            model: None,
            max_dim: None,
        };
        assert_eq!(collect_selectors(&default_args).unwrap(), vec![""]);

        let single_args = ImageAnalyzeArgs {
            image: Some("photo.jpg".into()),
            images: vec![],
            prompt: None,
            system_prompt: None,
            model: None,
            max_dim: None,
        };
        assert_eq!(collect_selectors(&single_args).unwrap(), vec!["photo.jpg"]);

        let both_args = ImageAnalyzeArgs {
            image: Some("a.jpg".into()),
            images: vec!["b.jpg".into()],
            prompt: None,
            system_prompt: None,
            model: None,
            max_dim: None,
        };
        assert!(collect_selectors(&both_args).is_err());

        let too_many = ImageAnalyzeArgs {
            image: None,
            images: (0..=MAX_IMAGES_PER_CALL)
                .map(|i| format!("{i}.jpg"))
                .collect(),
            prompt: None,
            system_prompt: None,
            model: None,
            max_dim: None,
        };
        assert!(collect_selectors(&too_many).is_err());
    }

    #[test]
    fn encode_image_for_vision_preserves_small_jpeg_bytes_verbatim() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_rgb_jpeg(tmp.path(), "small.jpg", 320, 240);
        let orig_bytes = fs::read(&path).unwrap();

        let encoded = encode_image_for_vision(&path, 1280).unwrap();
        assert_eq!(encoded.orig_dims, (320, 240));
        assert_eq!(encoded.sent_dims, (320, 240));
        assert_eq!(encoded.format_label, "jpeg");
        assert_eq!(encoded.bytes_sent, orig_bytes.len());
        assert_eq!(encoded.b64, ImageStaging::encode_bytes(&orig_bytes));
    }

    #[test]
    fn encode_image_for_vision_downscales_large_jpeg_as_jpeg() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_rgb_jpeg(tmp.path(), "large.jpg", 1600, 800);

        let encoded = encode_image_for_vision(&path, 800).unwrap();
        assert_eq!(encoded.orig_dims, (1600, 800));
        assert_eq!(encoded.sent_dims, (800, 400));
        assert_eq!(encoded.format_label, "jpeg");
        assert!(encoded.b64.starts_with("/9j/"));
    }

    #[test]
    fn encode_image_for_vision_downscales_alpha_png_as_png() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_rgba_png(tmp.path(), "alpha.png", 1000, 500);

        let encoded = encode_image_for_vision(&path, 500).unwrap();
        assert_eq!(encoded.orig_dims, (1000, 500));
        assert_eq!(encoded.sent_dims, (500, 250));
        assert_eq!(encoded.format_label, "png");
        assert!(encoded.b64.starts_with("iVBORw0KGgo"));
    }

    #[test]
    fn encode_image_for_vision_skips_resize_when_max_dim_zero() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_rgb_jpeg(tmp.path(), "orig.jpg", 1000, 500);

        let encoded = encode_image_for_vision(&path, normalize_max_dim(Some(0))).unwrap();
        assert_eq!(encoded.orig_dims, (1000, 500));
        assert_eq!(encoded.sent_dims, (1000, 500));
        assert_eq!(encoded.format_label, "jpeg");
    }

    #[test]
    fn resolve_input_image_accepts_workspace_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_rgb_jpeg(tmp.path(), "face.jpg", 64, 64);
        let ctx = test_ctx(tmp.path());

        let resolved =
            resolve_local_image("face.jpg", &ctx, EmptyFallback::LatestAttachment).unwrap();
        assert_eq!(resolved.path, dunce::canonicalize(path).unwrap());
    }

    #[test]
    fn format_approval_surfaces_target_model_and_remote_note() {
        let mut cfg = Config::default();
        cfg.app.vision_model = Some("gemini-2.0-flash".into());
        let args = json!({
            "image": "photos/5.jpg",
            "prompt": "Describe clothing and pose."
        });
        let obj = args.as_object().unwrap();
        let mut out = String::new();
        Tool::format_approval(&mut out, &args, obj, &cfg, None);

        assert!(out.contains("image: photos/5.jpg"));
        assert!(out.contains("target model: gemini-2.0-flash (gemini (remote API))"));
        assert!(out.contains("remote Gemini API"));
        assert!(out.contains("Describe clothing and pose."));
    }

    #[test]
    fn format_approval_omits_remote_note_for_ollama_model() {
        let mut cfg = Config::default();
        cfg.app.vision_model = Some("qwen2.5vl:7b".into());
        let args = json!({
            "images": ["1.jpg", "2.jpg"]
        });
        let obj = args.as_object().unwrap();
        let mut out = String::new();
        Tool::format_approval(&mut out, &args, obj, &cfg, None);

        assert!(out.contains("images (2): 1.jpg, 2.jpg"));
        assert!(out.contains("target model: qwen2.5vl:7b (ollama (local))"));
        assert!(!out.contains("remote Gemini API"));
    }

    #[test]
    fn format_approval_uses_active_session_model_when_vision_model_unset() {
        let mut cfg = Config::default();
        cfg.app.default_model = "qwen3.8:27b".into();
        cfg.app.vision_model = None;

        let call = crate::tools::ToolCall {
            function: crate::tools::ToolFunction {
                name: Tool::NAME.into(),
                arguments: json!({ "image": "photos/5.jpg" }),
            },
            thought_signature: None,
        };

        // Switched session model is Gemini: approval must warn about remote API.
        let gemini_preview =
            crate::tools::format_approval(&call, &cfg, None, Some("gemini-2.0-flash"));
        assert!(
            gemini_preview.contains("target model: gemini-2.0-flash (gemini (remote API))"),
            "{gemini_preview}"
        );
        assert!(
            gemini_preview.contains("remote Gemini API"),
            "{gemini_preview}"
        );

        // Vice versa: Gemini startup default, switched to local Ollama session model.
        cfg.app.default_model = "gemini-2.0-flash".into();
        let ollama_preview = crate::tools::format_approval(&call, &cfg, None, Some("qwen2.5vl:7b"));
        assert!(
            ollama_preview.contains("target model: qwen2.5vl:7b (ollama (local))"),
            "{ollama_preview}"
        );
        assert!(
            !ollama_preview.contains("remote Gemini API"),
            "{ollama_preview}"
        );
    }

    #[test]
    fn header_label_and_format_approval_handle_edge_cases() {
        assert_eq!(Tool::header_label(&json!({})), Some("attachment".into()));
        assert_eq!(
            Tool::header_label(&json!({ "images": ["  ", ""] })),
            Some("attachment".into())
        );
        assert_eq!(
            Tool::header_label(&json!({ "images": ["dir/sample.png"] })),
            Some("sample.png".into())
        );

        let cfg = Config::default();
        let conflict_call = crate::tools::ToolCall {
            function: crate::tools::ToolFunction {
                name: Tool::NAME.into(),
                arguments: json!({ "image": "a.jpg", "images": ["b.jpg"] }),
            },
            thought_signature: None,
        };
        let conflict_preview = crate::tools::format_approval(&conflict_call, &cfg, None, None);
        assert!(
            conflict_preview.contains("WARNING") && conflict_preview.contains("not both"),
            "{conflict_preview}"
        );

        let too_many_call = crate::tools::ToolCall {
            function: crate::tools::ToolFunction {
                name: Tool::NAME.into(),
                arguments: json!({
                    "images": (0..=MAX_IMAGES_PER_CALL).map(|i| format!("{i}.jpg")).collect::<Vec<_>>()
                }),
            },
            thought_signature: None,
        };
        let too_many_preview = crate::tools::format_approval(&too_many_call, &cfg, None, None);
        assert!(
            too_many_preview.contains("WARNING") && too_many_preview.contains("Too many images"),
            "{too_many_preview}"
        );
    }

    #[test]
    fn encode_image_for_vision_transcodes_gif_and_bmp_and_rejects_invalid() {
        let tmp = tempfile::tempdir().unwrap();

        // GIF must be transcoded rather than passed verbatim as `image/gif`.
        let gif_path = tmp.path().join("anim.gif");
        let rgba = ImageBuffer::from_fn(32, 32, |x, y| Rgba([x as u8, y as u8, 200, 255]));
        rgba.save_with_format(&gif_path, ImageFormat::Gif).unwrap();
        let gif_encoded = encode_image_for_vision(&gif_path, 1280).unwrap();
        assert_ne!(gif_encoded.format_label, "gif");
        assert!(matches!(gif_encoded.format_label, "png" | "jpeg"));

        // Non-web BMP is transcoded to JPEG (no alpha).
        let bmp_path = tmp.path().join("raw.bmp");
        let rgb = ImageBuffer::from_fn(32, 32, |x, y| Rgb([x as u8, y as u8, 128]));
        rgb.save_with_format(&bmp_path, ImageFormat::Bmp).unwrap();
        let bmp_encoded = encode_image_for_vision(&bmp_path, 1280).unwrap();
        assert_eq!(bmp_encoded.format_label, "jpeg");
        assert!(bmp_encoded.b64.starts_with("/9j/"));

        // Corrupt bytes fail cleanly.
        let corrupt_path = tmp.path().join("corrupt.png");
        fs::write(&corrupt_path, b"not actually a png").unwrap();
        let corrupt_err = encode_image_for_vision(&corrupt_path, 1280)
            .err()
            .unwrap()
            .to_string();
        assert!(corrupt_err.contains("Cannot decode image"), "{corrupt_err}");

        // Oversized file is rejected before reading into memory.
        let huge_path = tmp.path().join("huge.jpg");
        let file = fs::File::create(&huge_path).unwrap();
        file.set_len(MAX_IMAGE_FILE_BYTES + 1).unwrap();
        let huge_err = encode_image_for_vision(&huge_path, 1280)
            .err()
            .unwrap()
            .to_string();
        assert!(huge_err.contains("too large"), "{huge_err}");
    }

    #[tokio::test]
    async fn execute_runs_end_to_end_against_mock_ollama_and_rejects_empty() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn spawn_mock_ollama(ndjson_body: &'static str) -> String {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end;
                loop {
                    let n = sock.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = pos + 4;
                        break;
                    }
                }
                let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let content_len: usize = headers
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() - header_end < content_len {
                    let n = sock.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    ndjson_body.len(),
                    ndjson_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
            format!("http://{addr}")
        }

        let tmp = tempfile::tempdir().unwrap();
        write_rgb_jpeg(tmp.path(), "sample.jpg", 64, 48);

        // 1. Successful end-to-end vision call.
        let ok_url = spawn_mock_ollama(concat!(
            r#"{"message":{"role":"assistant","content":"A gradient square."},"done":true,"prompt_eval_count":10,"eval_count":4}"#,
            "\n"
        ))
        .await;
        let mut ctx = test_ctx(tmp.path());
        ctx.config.ollama.base_url = ok_url;
        ctx.config.app.vision_model = Some("qwen2.5vl:7b".into());

        let result = Tool::execute(
            ImageAnalyzeArgs {
                image: Some("sample.jpg".into()),
                images: vec![],
                prompt: Some("What is shown?".into()),
                system_prompt: None,
                model: None,
                max_dim: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(result.contains("Model: qwen2.5vl:7b (ollama (local))"));
        assert!(result.contains("Image: sample.jpg (64x48, jpeg,"));
        assert!(result.contains("A gradient square."));

        // 2. Empty model response fails with helpful hint.
        let empty_url = spawn_mock_ollama(concat!(
            r#"{"message":{"role":"assistant","content":"   "},"done":true,"prompt_eval_count":10,"eval_count":0}"#,
            "\n"
        ))
        .await;
        ctx.config.ollama.base_url = empty_url;
        let err = Tool::execute(
            ImageAnalyzeArgs {
                image: Some("sample.jpg".into()),
                images: vec![],
                prompt: None,
                system_prompt: None,
                model: None,
                max_dim: None,
            },
            &ctx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("empty response"), "{err}");
        assert!(err.contains("app.vision_model"), "{err}");
    }
}
