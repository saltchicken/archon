//! `image_gen` — generate images via a local ComfyUI server.
//!
//! This tool encapsulates the whole ComfyUI text-to-image flow (submit a node
//! graph to `/prompt`, poll `/history/{id}` until it finishes, and report the
//! saved image + its `/view` URL) so callers no longer need the manual
//! `curl`-based ComfyUI skill. It supports selecting among multiple models
//! (checkpoints) and a set of built-in style presets, each of which supplies
//! prompt modifiers plus sampling defaults that explicit args can override.

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::http::{SsrfPolicy, build_pinned_client, validate_public_url},
};
use anyhow::{Context, Result, bail};
use reqwest::{Client, Url};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_SERVER_URL: &str = "http://localhost:8188";
const CLIENT_ID: &str = "archon";
/// Per-request timeout for the ComfyUI HTTP calls (submit + each poll). The
/// actual generation runs server-side; we only submit and poll, so this stays short.
const REQUEST_TIMEOUT_SECS: u64 = 30;
/// How long to keep polling `/history/{id}` before giving up on a generation.
const GENERATE_POLL_TIMEOUT_SECS: u64 = 180;
const GENERATE_POLL_INTERVAL_MS: u64 = 1000;
const DEFAULT_WIDTH: u32 = 1024;
const DEFAULT_HEIGHT: u32 = 1024;
const DEFAULT_FILENAME_PREFIX: &str = "image_gen";

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ImageGenAction {
    /// Generate an image from a prompt using the selected model and style.
    Generate,
    /// List the models (checkpoints) available on the ComfyUI server.
    Models,
    /// List the built-in style presets and their sampling defaults.
    Styles,
}

fn default_action() -> ImageGenAction {
    ImageGenAction::Generate
}

fn default_style() -> String {
    "standard".to_string()
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenArgs {
    /// The image_gen action to run. Defaults to `generate`.
    #[serde(default = "default_action")]
    action: ImageGenAction,
    /// Text prompt describing the image to generate (required for `generate`).
    #[serde(default)]
    prompt: String,
    /// Negative prompt — things to avoid. Combined with the style's negative terms.
    #[serde(default)]
    negative_prompt: String,
    /// Checkpoint/model filename to load (e.g. `sd_xl_base_1.0.safetensors`).
    /// Required for `generate`; run `action=models` to list available ones.
    #[serde(default)]
    model: String,
    /// Style preset name (e.g. `standard`, `anime`, `photo`, `illustration`, `oil_painting`).
    /// Defaults to `standard`. Run `action=styles` to list them.
    #[serde(default = "default_style")]
    style: String,
    /// Output image width in pixels (default 1024).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    width: Option<u32>,
    /// Output image height in pixels (default 1024).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    height: Option<u32>,
    /// Random seed. Omit to use a fresh random seed on every run.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    seed: Option<u64>,
    /// Sampling steps (default from the style preset, else 20).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    steps: Option<u32>,
    /// CFG guidance scale (default from the style preset, else 7.0).
    #[serde(default)]
    cfg: Option<f64>,
    /// Sampler name (default from the style preset, else `euler`).
    #[serde(default)]
    sampler_name: String,
    /// Scheduler (default from the style preset, else `normal`).
    #[serde(default)]
    scheduler: String,
    /// Denoise strength in [0, 1] (default 1.0).
    #[serde(default)]
    denoise: Option<f64>,
    /// Filename prefix for the saved image (default `image_gen`).
    #[serde(default)]
    filename_prefix: String,
    /// ComfyUI server base URL (default http://localhost:8188).
    #[serde(default)]
    server_url: String,
}

// ── Style presets ────────────────────────────────────────────────────────────

/// A named style preset: prompt modifiers plus sampling defaults. Explicit
/// `steps`/`cfg`/`sampler_name`/`scheduler` args always override these.
struct StylePreset {
    name: &'static str,
    description: &'static str,
    /// Positive-prompt modifiers appended to the user's prompt.
    positive: &'static str,
    /// Negative-prompt terms appended to the user's negative prompt.
    negative: &'static str,
    cfg: f64,
    steps: u32,
    sampler_name: &'static str,
    scheduler: &'static str,
}

const STYLES: &[StylePreset] = &[
    StylePreset {
        name: "standard",
        description: "Neutral baseline with no style modifiers.",
        positive: "",
        negative: "lowres, blurry, watermark, text, signature",
        cfg: 7.0,
        steps: 20,
        sampler_name: "euler",
        scheduler: "normal",
    },
    StylePreset {
        name: "anime",
        description: "Anime / illustration look with vibrant colors and clean lines.",
        positive: "anime style, vibrant colors, clean line art, detailed illustration",
        negative: "photorealistic, 3d render, realistic skin, photo",
        cfg: 6.5,
        steps: 25,
        sampler_name: "dpmpp_2m",
        scheduler: "karras",
    },
    StylePreset {
        name: "photo",
        description: "Photorealistic with natural lighting and sharp focus.",
        positive: "photorealistic, high detail, natural lighting, sharp focus, 8k uhd",
        negative: "anime, cartoon, illustration, painting, lowres",
        cfg: 4.5,
        steps: 30,
        sampler_name: "dpmpp_2m_sde_gpu",
        scheduler: "karras",
    },
    StylePreset {
        name: "illustration",
        description: "Clean digital illustration / concept art.",
        positive: "digital illustration, clean lines, detailed, professional concept art",
        negative: "photorealistic, 3d render, blurry",
        cfg: 6.0,
        steps: 25,
        sampler_name: "dpmpp_2m",
        scheduler: "karras",
    },
    StylePreset {
        name: "oil_painting",
        description: "Classical oil painting with textured brushstrokes.",
        positive: "oil painting, textured brushstrokes, classical fine art, rich colors",
        negative: "photorealistic, digital, 3d render, photo",
        cfg: 7.0,
        steps: 30,
        sampler_name: "euler",
        scheduler: "normal",
    },
];

fn find_style(name: &str) -> Option<&'static StylePreset> {
    let norm = name.trim().to_ascii_lowercase();
    STYLES.iter().find(|s| s.name == norm)
}

fn style_names() -> Vec<String> {
    STYLES.iter().map(|s| s.name.to_string()).collect()
}

// ── Resolved parameters ──────────────────────────────────────────────────────

/// Fully-resolved generation parameters after applying style defaults and
/// explicit overrides. Bundled into a struct to keep signatures small and the
/// resolution logic unit-testable without a live server.
#[derive(Debug)]
struct Resolved {
    model: String,
    positive: String,
    negative: String,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    sampler_name: String,
    scheduler: String,
    denoise: f64,
    filename_prefix: String,
}

/// A single generated image plus where (if anywhere) it was saved locally.
#[derive(Debug)]
struct SavedImage {
    filename: String,
    subfolder: String,
    typ: String,
    /// Absolute path in the system temp dir if the bytes were downloaded and
    /// written; `None` when the download failed (fall back to the ComfyUI `/view` URL).
    local_path: Option<PathBuf>,
}

fn resolve_params(args: &ImageGenArgs) -> Result<Resolved> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for image_gen generate.");
    }
    let model = args.model.trim();
    if model.is_empty() {
        bail!(
            "A `model` (checkpoint filename) is required. Run image_gen with action=models to list the checkpoints available on your ComfyUI server."
        );
    }
    let style = find_style(&args.style).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown style '{}'. Available styles: {}.",
            args.style,
            style_names().join(", ")
        )
    })?;

    let positive = if style.positive.is_empty() {
        args.prompt.trim().to_string()
    } else {
        format!("{} {}", args.prompt.trim(), style.positive)
    };
    let mut neg_parts: Vec<&str> = Vec::new();
    if !args.negative_prompt.trim().is_empty() {
        neg_parts.push(args.negative_prompt.trim());
    }
    if !style.negative.is_empty() {
        neg_parts.push(style.negative);
    }
    let negative = neg_parts.join(", ");

    Ok(Resolved {
        model: model.to_string(),
        positive,
        negative,
        width: args.width.unwrap_or(DEFAULT_WIDTH),
        height: args.height.unwrap_or(DEFAULT_HEIGHT),
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(style.steps),
        cfg: args.cfg.unwrap_or(style.cfg),
        sampler_name: if args.sampler_name.trim().is_empty() {
            style.sampler_name.to_string()
        } else {
            args.sampler_name.trim().to_string()
        },
        scheduler: if args.scheduler.trim().is_empty() {
            style.scheduler.to_string()
        } else {
            args.scheduler.trim().to_string()
        },
        denoise: args.denoise.unwrap_or(1.0),
        filename_prefix: if args.filename_prefix.trim().is_empty() {
            DEFAULT_FILENAME_PREFIX.to_string()
        } else {
            args.filename_prefix.trim().to_string()
        },
    })
}

// ── ComfyUI node graph ───────────────────────────────────────────────────────

/// Build a standard txt2img ComfyUI node graph.
///
/// Node wiring (per ComfyUI conventions):
/// - `CheckpointLoaderSimple` outputs `[0]=model`, `[1]=clip`, `[2]=vae`
/// - `KSampler` consumes model / positive / negative / latent_image
/// - `VAEDecode` decodes samples using the checkpoint's vae
/// - `SaveImage` writes the result with the given filename prefix
fn build_prompt_graph(p: &Resolved) -> Value {
    json!({
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": p.model }
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": p.positive, "clip": ["1", 1] }
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": p.negative, "clip": ["1", 1] }
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": p.seed,
                "steps": p.steps,
                "cfg": p.cfg,
                "sampler_name": p.sampler_name,
                "scheduler": p.scheduler,
                "denoise": p.denoise,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0]
            }
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["5", 0], "vae": ["1", 2] }
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": { "images": ["6", 0], "filename_prefix": p.filename_prefix }
        }
    })
}

// ── HTTP helpers ─────────────────────────────────────────────────────────────

/// Resolve the ComfyUI base URL and build an SSRF-checked, IP-pinned client.
async fn build_client(server_url: &str, ctx: &ToolContext) -> Result<(Client, Url)> {
    let base_raw = if server_url.trim().is_empty() {
        DEFAULT_SERVER_URL
    } else {
        server_url.trim()
    };
    let mut base = Url::parse(base_raw)
        .with_context(|| format!("Invalid ComfyUI server URL: '{base_raw}'"))?;
    // Ensure the base path ends with '/' so that `Url::join("prompt")` appends
    // rather than replacing the last segment (e.g. `http://host/comfyui/prompt`
    // instead of `http://host/prompt`).
    if !base.path().ends_with('/') {
        base.set_path(&format!("{}/", base.path().trim_end_matches('/')));
    }
    let policy = SsrfPolicy::from_config(
        ctx.config.app.http_allow_private,
        &ctx.config.app.http_allowed_cidrs,
    );
    let addrs = validate_public_url(&base, &policy)
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "ComfyUI server '{base}' is not reachable: {e}. For a local server, set app.http_allow_private=true or add its CIDR (e.g. \"127.0.0.1/32\") to app.http_allowed_cidrs in your config."
            )
        })?;
    let client = build_pinned_client(&base, &addrs)?;
    Ok((client, base))
}

/// Produce a pseudo-random seed from wall-clock nanos mixed with the process id.
/// Sufficient entropy for image-generation seeds without pulling in `rand`.
fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0) as u64;
    nanos ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

// ── Actions: generate / models / styles ──────────────────────────────────────

async fn run_generate(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_params(args)?;
    let graph = build_prompt_graph(&params);

    let (client, base) = build_client(&args.server_url, ctx).await?;

    // 1. Submit the workflow. ComfyUI expects a raw JSON body wrapped in
    //    `{"prompt": <node_graph>, "client_id": ...}` with no special headers.
    let prompt_url = base
        .join("prompt")
        .with_context(|| "Failed to build /prompt URL")?;
    let body = json!({ "prompt": graph, "client_id": CLIENT_ID }).to_string();
    let resp = client
        .post(prompt_url)
        .body(body)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .send()
        .await
        .with_context(|| "Failed to POST workflow to ComfyUI /prompt")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read /prompt response body")?;
    if !status.is_success() {
        bail!("ComfyUI /prompt returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON from ComfyUI /prompt: {text}"))?;
    let prompt_id = parsed
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("ComfyUI /prompt response missing 'prompt_id': {text}"))?
        .to_string();

    // 2. Poll until the workflow completes (or times out). While running,
    //    `/history/{id}` returns an empty object; once done it carries `outputs`.
    let history_url = base
        .join(&format!("history/{prompt_id}"))
        .with_context(|| "Failed to build /history URL")?;
    let deadline = Instant::now() + Duration::from_secs(GENERATE_POLL_TIMEOUT_SECS);
    loop {
        let resp = client
            .get(history_url.clone())
            .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .send()
            .await
            .with_context(|| "Failed to GET ComfyUI /history")?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .context("Failed to read /history response body")?;
        if !status.is_success() {
            bail!("ComfyUI /history returned HTTP {status}: {text}");
        }
        let hist: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if let Some(entry) = hist.get(prompt_id.as_str()) {
            // Surface a hard failure early instead of polling to the deadline.
            if let Some(status_str) = entry
                .get("status")
                .and_then(|s| s.get("status_str"))
                .and_then(Value::as_str)
                && (status_str == "error" || status_str == "failure")
            {
                let detail = entry
                    .get("status")
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                bail!("ComfyUI generation failed (prompt_id={prompt_id}): {detail}");
            }
            if let Some(outputs) = entry.get("outputs") {
                let images = extract_images(outputs);
                if !images.is_empty() {
                    let mut saved: Vec<SavedImage> = Vec::with_capacity(images.len());
                    for (filename, subfolder, typ) in images {
                        let local_path = download_and_save(
                            &client, &base, &filename, &subfolder, &typ, std::env::temp_dir().as_path(),
                        )
                        .await;
                        saved.push(SavedImage {
                            filename,
                            subfolder,
                            typ,
                            local_path,
                        });
                    }
                    return Ok(format_generate_result(&base, &params, &saved));
                }
            }
        }
        if Instant::now() >= deadline {
            bail!(
                "Timed out after {GENERATE_POLL_TIMEOUT_SECS}s waiting for ComfyUI to finish (prompt_id={prompt_id}). The image may still be rendering — check the ComfyUI UI or retry."
            );
        }
        tokio::time::sleep(Duration::from_millis(GENERATE_POLL_INTERVAL_MS)).await;
    }
}

/// Pull `(filename, subfolder, type)` tuples out of a ComfyUI `/history` outputs object.
fn extract_images(outputs: &Value) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    if let Some(nodes) = outputs.as_object() {
        for node in nodes.values() {
            if let Some(images) = node.get("images").and_then(Value::as_array) {
                for img in images {
                    let filename = img
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if filename.is_empty() {
                        continue;
                    }
                    let subfolder = img
                        .get("subfolder")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let typ = img
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("output")
                        .to_string();
                    out.push((filename.to_string(), subfolder, typ));
                }
            }
        }
    }
    out
}

fn format_generate_result(base: &Url, p: &Resolved, images: &[SavedImage]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Generated {} image(s) via ComfyUI.", images.len());
    let _ = writeln!(out, "  model: {}", p.model);
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  positive: {}", p.positive);
    if !p.negative.is_empty() {
        let _ = writeln!(out, "  negative: {}", p.negative);
    }
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    for img in images {
        if let Some(local) = &img.local_path {
            // Saved to the system temp dir — the TUI detects the image path and
            // opens it with mpv on Enter (see ui/open.rs).
            let _ = writeln!(out, "  image: {}", local.display());
            let _ = writeln!(
                out,
                "    (saved locally — press Enter in the TUI to open with mpv)"
            );
        } else {
            let url = view_url(base, &img.filename, &img.subfolder, &img.typ);
            let _ = writeln!(out, "  image: {}", img.filename);
            let _ = writeln!(out, "    view: {url}");
            let _ = writeln!(
                out,
                "    (could not download locally — open the URL in a browser)"
            );
        }
    }
    out.trim_end().to_string()
}

/// Build a ComfyUI `/view` URL for a saved image.
fn view_url(base: &Url, filename: &str, subfolder: &str, typ: &str) -> String {
    let mut url = match base.join("view") {
        Ok(u) => u,
        Err(_) => return format!("{base}/view?filename={filename}&type={typ}"),
    };
    {
        let mut q = url.query_pairs_mut();
        q.append_pair("filename", filename);
        if !subfolder.is_empty() {
            q.append_pair("subfolder", subfolder);
        }
        q.append_pair("type", typ);
    }
    url.to_string()
}

/// Resolve a destination path inside `root` for a downloaded image, rejecting
/// absolute paths and any `..` traversal so an LLM- or server-supplied filename
/// cannot write outside the target directory. Pure and unit-testable.
fn dest_path(root: &Path, filename: &str) -> Result<PathBuf> {
    let name = filename.trim();
    if name.is_empty() || Path::new(name).is_absolute() {
        bail!("Refusing to write image outside the target directory: '{name}'");
    }
    if Path::new(name)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!("Refusing to write image outside the target directory (traversal): '{name}'");
    }
    Ok(root.join(name))
}

/// Download a generated image from ComfyUI's `/view` endpoint and write it into
/// the system temp dir so the TUI can open it locally (with `mpv`) instead of
/// relying on a browser. Best-effort: returns `None` on any failure so callers
/// can fall back to the remote `/view` URL.
async fn download_and_save(
    client: &Client,
    base: &Url,
    filename: &str,
    subfolder: &str,
    typ: &str,
    root: &Path,
) -> Option<PathBuf> {
    let url = view_url(base, filename, subfolder, typ);
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if bytes.is_empty() {
        return None;
    }
    let dest = dest_path(root, filename).ok()?;
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await.ok()?;
    }
    tokio::fs::write(&dest, &bytes).await.ok()?;
    Some(dest)
}

async fn run_models(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let url = base
        .join("object_info/CheckpointLoaderSimple")
        .with_context(|| "Failed to build object_info URL")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .send()
        .await
        .with_context(|| "Failed to GET ComfyUI /object_info/CheckpointLoaderSimple")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read object_info response body")?;
    if !status.is_success() {
        bail!("ComfyUI object_info returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON from ComfyUI object_info: {text}"))?;
    // ComfyUI's object_info returns `ckpt_name` as a two-element array:
    //   [ ["model_a.safetensors", "model_b.safetensors", ...], {"tooltip": "..."} ]
    // We need the first element (the actual list of filenames).
    let names = parsed
        .get("CheckpointLoaderSimple")
        .and_then(|v| v.get("input"))
        .and_then(|v| v.get("required"))
        .and_then(|v| v.get("ckpt_name"))
        .and_then(Value::as_array)
        .and_then(|outer| outer.first())
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if names.is_empty() {
        return Ok("No checkpoints found on the ComfyUI server.".to_string());
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Available models (checkpoints) — {} total:",
        names.len()
    );
    for name in &names {
        let _ = writeln!(out, "  - {name}");
    }
    Ok(out.trim_end().to_string())
}

fn run_styles() -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Available style presets (pass via `style=`):");
    for s in STYLES {
        let _ = writeln!(out, "  - {} — {}", s.name, s.description);
        let _ = writeln!(
            out,
            "      cfg={} steps={} sampler={} scheduler={}",
            s.cfg, s.steps, s.sampler_name, s.scheduler
        );
        if !s.positive.is_empty() {
            let _ = writeln!(out, "      positive: {}", s.positive);
        }
        if !s.negative.is_empty() {
            let _ = writeln!(out, "      negative: {}", s.negative);
        }
    }
    out.trim_end().to_string()
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "image_gen";
    const DESCRIPTION: &'static str = "Generate images via a local ComfyUI server, with selectable models (checkpoints) and style presets. Actions: `generate` (default — create an image from a prompt), `models` (list available checkpoints), `styles` (list built-in style presets). Encapsulates the full ComfyUI submit/poll flow so the manual curl-based workflow is not needed.";
    const SUBACTIONS: &'static [&'static str] = &["generate", "models", "styles"];
    const DEFAULT_ACTION: Option<&'static str> = Some("generate");
    const PARAM_HINT: &'static str = "<generate|models|styles> [prompt=...] [model=...] [style=...] [width=..] [height=..] [seed=..]";
    const SHORT_SUMMARY: &'static str = "Generate images via ComfyUI with selectable models and style presets (generate, list models, list styles).";
    type Args = ImageGenArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        &["action", "prompt", "model", "style"]
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("generate");
        match action {
            "models" => Some("models".to_string()),
            "styles" => Some("styles".to_string()),
            _ => {
                let model = args
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let style = args
                    .get("style")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if model.is_empty() && style.is_empty() {
                    Some("generate".to_string())
                } else {
                    let m = if model.is_empty() { "-" } else { model };
                    let s = if style.is_empty() { "-" } else { style };
                    Some(format!("generate [model={m} style={s}]"))
                }
            }
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            ImageGenAction::Generate => run_generate(&args, ctx).await,
            ImageGenAction::Models => run_models(&args, ctx).await,
            ImageGenAction::Styles => Ok(run_styles()),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn resolved(model: &str, positive: &str, negative: &str) -> Resolved {
        Resolved {
            model: model.into(),
            positive: positive.into(),
            negative: negative.into(),
            width: 512,
            height: 768,
            seed: 42,
            steps: 20,
            cfg: 7.0,
            sampler_name: "euler".into(),
            scheduler: "normal".into(),
            denoise: 1.0,
            filename_prefix: "image_gen".into(),
        }
    }

    #[test]
    fn build_prompt_graph_has_expected_nodes_and_wiring() {
        let p = resolved("model.safetensors", "a cat", "blurry");
        let g = build_prompt_graph(&p);
        let obj = g.as_object().unwrap();
        assert_eq!(obj.len(), 7);

        // Checkpoint loader.
        assert_eq!(obj["1"]["class_type"], "CheckpointLoaderSimple");
        assert_eq!(obj["1"]["inputs"]["ckpt_name"], "model.safetensors");

        // Positive/negative CLIP encodes wired to clip output [1].
        assert_eq!(obj["2"]["class_type"], "CLIPTextEncode");
        assert_eq!(obj["2"]["inputs"]["text"], "a cat");
        assert_eq!(obj["2"]["inputs"]["clip"], json!(["1", 1]));

        // KSampler wiring.
        let ks = &obj["5"]["inputs"];
        assert_eq!(ks["seed"], 42);
        assert_eq!(ks["steps"], 20);
        assert_eq!(ks["cfg"], 7.0);
        assert_eq!(ks["sampler_name"], "euler");
        assert_eq!(ks["scheduler"], "normal");
        assert_eq!(ks["denoise"], 1.0);
        assert_eq!(ks["model"], json!(["1", 0]));
        assert_eq!(ks["positive"], json!(["2", 0]));
        assert_eq!(ks["negative"], json!(["3", 0]));
        assert_eq!(ks["latent_image"], json!(["4", 0]));

        // VAE decode uses the checkpoint's vae output [2].
        assert_eq!(obj["6"]["inputs"]["vae"], json!(["1", 2]));

        // Save image prefix.
        assert_eq!(obj["7"]["class_type"], "SaveImage");
        assert_eq!(obj["7"]["inputs"]["filename_prefix"], "image_gen");
    }

    #[test]
    fn find_style_resolves_known_and_rejects_unknown() {
        assert!(find_style("standard").is_some());
        assert!(find_style("Anime").is_some()); // case-insensitive
        assert!(find_style("  photo ").is_some()); // trims whitespace
        assert!(find_style("does_not_exist").is_none());
    }

    #[test]
    fn style_presets_have_sane_defaults() {
        for s in STYLES {
            assert!(!s.name.is_empty());
            assert!(s.steps > 0);
            assert!(s.cfg > 0.0);
            assert!(!s.sampler_name.is_empty());
            assert!(!s.scheduler.is_empty());
        }
    }

    #[test]
    fn resolve_params_applies_style_defaults_and_overrides() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "style": "photo"
        }))
        .unwrap();
        let p = resolve_params(&args).unwrap();
        assert_eq!(p.model, "m.safetensors");
        assert!(p.positive.starts_with("a cat"));
        assert!(p.positive.contains("photorealistic")); // style modifier appended
        assert_eq!(p.cfg, 4.5); // photo preset cfg
        assert_eq!(p.steps, 30); // photo preset steps
        assert_eq!(p.sampler_name, "dpmpp_2m_sde_gpu");
        assert_eq!(p.scheduler, "karras");
        assert_eq!(p.width, DEFAULT_WIDTH);
        assert_eq!(p.height, DEFAULT_HEIGHT);
        assert_eq!(p.denoise, 1.0);

        // Explicit overrides win over style defaults.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "style": "photo",
            "cfg": 9.0,
            "steps": 50
        }))
        .unwrap();
        let p2 = resolve_params(&args2).unwrap();
        assert_eq!(p2.cfg, 9.0);
        assert_eq!(p2.steps, 50);
    }

    #[test]
    fn resolve_params_requires_prompt_and_model() {
        let no_prompt: ImageGenArgs = serde_json::from_value(json!({ "model": "m" })).unwrap();
        assert!(resolve_params(&no_prompt).is_err());

        let no_model: ImageGenArgs = serde_json::from_value(json!({ "prompt": "a cat" })).unwrap();
        assert!(resolve_params(&no_model).is_err());

        let bad_style: ImageGenArgs =
            serde_json::from_value(json!({ "prompt": "a cat", "model": "m", "style": "nope" }))
                .unwrap();
        let err = resolve_params(&bad_style).unwrap_err().to_string();
        assert!(err.contains("Unknown style"), "unexpected: {err}");
    }

    #[test]
    fn view_url_includes_filename_type_and_subfolder() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let url = view_url(&base, "image_gen_00001_.png", "portraits", "output");
        assert!(url.starts_with("http://localhost:8188/view?"));
        assert!(url.contains("filename=image_gen_00001_.png"));
        assert!(url.contains("subfolder=portraits"));
        assert!(url.contains("type=output"));

        // Empty subfolder is omitted.
        let url2 = view_url(&base, "shot.png", "", "output");
        assert!(!url2.contains("subfolder="));
    }

    #[test]
    fn extract_images_collects_all_outputs() {
        let outputs = json!({
            "7": { "images": [
                { "filename": "a.png", "subfolder": "", "type": "output" },
                { "filename": "b.png", "subfolder": "portraits", "type": "temp" }
            ]},
            "9": { "gifs": [ { "filename": "ignored.gif" } ] }
        });
        let imgs = extract_images(&outputs);
        assert_eq!(imgs.len(), 2);
        assert_eq!(
            imgs[0],
            ("a.png".to_string(), "".to_string(), "output".to_string())
        );
        assert_eq!(
            imgs[1],
            (
                "b.png".to_string(),
                "portraits".to_string(),
                "temp".to_string()
            )
        );
    }

    #[test]
    fn format_generate_result_shows_local_path_when_saved() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let p = resolved("m.safetensors", "a cat", "blurry");
        let img = SavedImage {
            filename: "image_gen_00004_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/image_gen_00004_.png")),
        };
        let out = format_generate_result(&base, &p, &[img]);
        // Local path is surfaced so the TUI can open it with mpv.
        assert!(
            out.contains("/tmp/image_gen_00004_.png"),
            "unexpected: {out}"
        );
        assert!(out.contains("saved locally"), "unexpected: {out}");
        // No remote /view URL is emitted when the file was saved locally.
        assert!(!out.contains("/view?"), "unexpected: {out}");
    }

    #[test]
    fn format_generate_result_falls_back_to_url_when_not_saved() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let p = resolved("m.safetensors", "a cat", "blurry");
        let img = SavedImage {
            filename: "image_gen_00004_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
        };
        let out = format_generate_result(&base, &p, &[img]);
        // Filename + remote /view URL are emitted as the fallback.
        assert!(out.contains("image_gen_00004_.png"), "unexpected: {out}");
        assert!(
            out.contains("/view?filename=image_gen_00004_.png"),
            "unexpected: {out}"
        );
        assert!(
            out.contains("could not download locally"),
            "unexpected: {out}"
        );
    }

    #[test]
    fn dest_path_accepts_relative_and_rejects_absolute_or_traversal() {
        let root = Path::new("/tmp");
        // Normal relative filename is accepted and joined under the target dir.
        assert_eq!(
            dest_path(root, "image_gen_00004_.png").unwrap(),
            PathBuf::from("/tmp/image_gen_00004_.png")
        );
        // Absolute paths are rejected.
        assert!(dest_path(root, "/etc/cron.d/evil").is_err());
        // Any `..` traversal is rejected.
        assert!(dest_path(root, "../../evil.png").is_err());
        assert!(dest_path(root, "a/../../evil.png").is_err());
        // Empty / whitespace-only names are rejected.
        assert!(dest_path(root, "").is_err());
        assert!(dest_path(root, "   ").is_err());
    }

    #[test]
    fn args_reject_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "image_gen",
            &json!({ "prompt": "a cat", "bogus_field": 1 }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown field `bogus_field`"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn args_default_action_is_generate_and_accept_numeric_strings() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "width": "512",
            "seed": "42"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Generate);
        assert_eq!(args.width, Some(512));
        assert_eq!(args.seed, Some(42));
        assert_eq!(args.style, "standard");
    }

    #[test]
    fn url_join_appends_correctly_with_path_prefix() {
        // Simulates the normalized base URL (always ends with '/') that
        // `build_client` produces after path normalization.
        let base = Url::parse("http://host:8188/comfyui/").unwrap();
        assert_eq!(
            base.join("prompt").unwrap().as_str(),
            "http://host:8188/comfyui/prompt"
        );
        assert_eq!(
            base.join("history/abc123").unwrap().as_str(),
            "http://host:8188/comfyui/history/abc123"
        );

        // Without trailing slash, join would replace the last segment — this is
        // why build_client normalizes. Verify the broken case for documentation.
        let no_slash = Url::parse("http://host:8188/comfyui").unwrap();
        assert_eq!(
            no_slash.join("prompt").unwrap().as_str(),
            "http://host:8188/prompt", // wrong! last segment replaced
        );
    }
}
