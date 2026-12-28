//! Read-only ComfyUI server inspection actions: `history`, `queue`, `models`,
//! and `system_stats`.

use super::{
    ComfyUiArgs,
    client::{
        OutputItem, api_url, build_client, comfy_status_error_detail, extract_outputs, view_url,
    },
};
use crate::config::ComfyUiSettings;
use crate::tools::ToolContext;
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use reqwest::Url;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::time::Duration;

pub(super) const ALL_OUTPUT_KEYS: &[&str] = &["images", "videos", "gifs", "audio"];
const DEFAULT_HISTORY_LIMIT: usize = 5;
const MAX_HISTORY_LIMIT: usize = 50;
const DEFAULT_MODELS_LIMIT: usize = 50;
const MAX_MODELS_LIMIT: usize = 500;
const PROMPT_PREVIEW_CHARS: usize = 200;

/// Validate a single URL path segment (e.g. `prompt_id` or model `folder`)
/// so caller-supplied values cannot traverse paths or inject query strings.
pub(super) fn validate_path_segment<'a>(raw: &'a str, label: &str) -> Result<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Empty `{label}`.");
    }
    if trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('%')
        || trimmed.chars().any(char::is_whitespace)
    {
        bail!(
            "Invalid `{label}`: '{trimmed}' (must be a single identifier without path separators or whitespace)."
        );
    }
    Ok(trimmed)
}

// ── History ──────────────────────────────────────────────────────────────────

#[derive(Debug, Default, PartialEq)]
pub(super) struct SamplingSummary {
    pub seed: Option<i64>,
    pub steps: Option<u64>,
    pub cfg: Option<f64>,
    pub sampler_name: Option<String>,
    pub scheduler: Option<String>,
    pub denoise: Option<f64>,
}

impl SamplingSummary {
    fn is_empty(&self) -> bool {
        self.seed.is_none()
            && self.steps.is_none()
            && self.cfg.is_none()
            && self.sampler_name.is_none()
            && self.scheduler.is_none()
            && self.denoise.is_none()
    }
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct DimensionsSummary {
    pub width: Option<u64>,
    pub height: Option<u64>,
    pub batch_size: Option<u64>,
    pub length: Option<u64>,
    pub fps: Option<f64>,
}

impl DimensionsSummary {
    fn is_empty(&self) -> bool {
        self.width.is_none()
            && self.height.is_none()
            && self.batch_size.is_none()
            && self.length.is_none()
            && self.fps.is_none()
    }
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct WorkflowSummary {
    pub node_count: usize,
    pub models: Vec<(String, String)>,
    pub loras: Vec<(String, Option<f64>)>,
    pub prompts: Vec<(String, String)>,
    pub sampling: SamplingSummary,
    pub dimensions: DimensionsSummary,
    pub input_media: Vec<(String, String)>,
}

#[derive(Debug, PartialEq)]
pub(super) struct HistoryErrorDetail {
    pub node_id: Option<String>,
    pub node_type: Option<String>,
    pub exception_type: Option<String>,
    pub message: String,
}

#[derive(Debug, PartialEq)]
pub(super) struct HistoryRun {
    pub prompt_id: String,
    pub queue_number: Option<i64>,
    pub status_str: String,
    pub completed: Option<bool>,
    pub started_ms: Option<i64>,
    pub ended_ms: Option<i64>,
    pub cached_nodes: usize,
    pub error: Option<HistoryErrorDetail>,
    pub workflow: WorkflowSummary,
    pub outputs: Vec<OutputItem>,
}

impl HistoryRun {
    fn sort_key(&self) -> (i64, i64, String) {
        let ts = self.ended_ms.or(self.started_ms).unwrap_or(i64::MIN);
        let q = self.queue_number.unwrap_or(i64::MIN);
        (ts, q, self.prompt_id.clone())
    }

    fn duration_secs(&self) -> Option<f64> {
        let (start, end) = (self.started_ms?, self.ended_ms?);
        (end >= start).then_some((end - start) as f64 / 1000.0)
    }
}

fn node_sort_key(id: &str) -> (u8, u64, &str) {
    match id.parse::<u64>() {
        Ok(n) => (0, n, id),
        Err(_) => (1, 0, id),
    }
}

fn push_unique_pair(vec: &mut Vec<(String, String)>, k: &str, v: &str) {
    let val = v.trim();
    if val.is_empty() {
        return;
    }
    if !vec.iter().any(|(ek, ev)| ek == k && ev == val) {
        vec.push((k.to_string(), val.to_string()));
    }
}

/// Extract a concise, workflow-agnostic summary from a ComfyUI prompt graph
/// object (`entry["prompt"][2]` or `queue_item[2]`).
pub(super) fn summarize_workflow_graph(graph: &Value) -> WorkflowSummary {
    let mut summary = WorkflowSummary::default();
    let Some(nodes) = graph.as_object() else {
        return summary;
    };
    summary.node_count = nodes.len();

    let mut ordered: Vec<(&String, &Value)> = nodes.iter().collect();
    ordered.sort_by(|(a, _), (b, _)| node_sort_key(a).cmp(&node_sort_key(b)));

    for (_, node) in ordered {
        let class_type = node
            .get("class_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let title = node
            .get("_meta")
            .and_then(|m| m.get("title"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(inputs) = node.get("inputs").and_then(Value::as_object) else {
            continue;
        };

        // Models
        for (input_key, label) in [
            ("ckpt_name", "checkpoint"),
            ("unet_name", "unet"),
            ("clip_name", "clip"),
            ("clip_name1", "clip"),
            ("clip_name2", "clip"),
            ("vae_name", "vae"),
            ("audio_encoder_name", "audio_encoder"),
            ("control_net_name", "controlnet"),
            ("model_name", "model"),
        ] {
            if let Some(name) = inputs.get(input_key).and_then(Value::as_str) {
                push_unique_pair(&mut summary.models, label, name);
            }
        }

        // LoRAs
        if let Some(lora_name) = inputs.get("lora_name").and_then(Value::as_str) {
            let trimmed = lora_name.trim();
            if !trimmed.is_empty() {
                let strength = inputs.get("strength_model").and_then(Value::as_f64);
                summary.loras.push((trimmed.to_string(), strength));
            }
        }

        // Input media
        match class_type {
            "LoadImage" | "LoadImageMask" => {
                if let Some(img) = inputs.get("image").and_then(Value::as_str) {
                    push_unique_pair(&mut summary.input_media, "image", img);
                }
            }
            "LoadVideo" | "VHS_LoadVideo" => {
                if let Some(vid) = inputs
                    .get("file")
                    .or_else(|| inputs.get("video"))
                    .and_then(Value::as_str)
                {
                    push_unique_pair(&mut summary.input_media, "video", vid);
                }
            }
            "LoadAudio" | "VHS_LoadAudio" => {
                if let Some(aud) = inputs
                    .get("audio")
                    .or_else(|| inputs.get("file"))
                    .and_then(Value::as_str)
                {
                    push_unique_pair(&mut summary.input_media, "audio", aud);
                }
            }
            _ => {}
        }

        // Prompts: capture string `text` / `prompt` / `style` / `lyrics` inputs
        // from text-encoding or prompt-bearing nodes (skipping node-link arrays
        // and empty strings).
        let is_prompt_node = class_type.contains("TextEncode")
            || class_type.contains("MiniMaxH3")
            || class_type.contains("YuE2")
            || class_type.contains("Prompt")
            || class_type.contains("CLIPText");
        for prompt_key in ["prompt", "text", "style", "lyrics"] {
            if let Some(val) = inputs.get(prompt_key).and_then(Value::as_str) {
                let trimmed = val.trim();
                let should_capture = !trimmed.is_empty()
                    && (is_prompt_node || prompt_key == "prompt")
                    && (prompt_key == "prompt"
                        || prompt_key == "text"
                        || class_type.contains("YuE2"));
                if should_capture {
                    let base_label = title.unwrap_or(class_type);
                    let label = if base_label.is_empty() {
                        prompt_key.to_string()
                    } else if matches!(prompt_key, "style" | "lyrics") {
                        format!("{base_label}.{prompt_key}")
                    } else {
                        base_label.to_string()
                    };
                    if !summary
                        .prompts
                        .iter()
                        .any(|(_, existing)| existing == trimmed)
                    {
                        summary.prompts.push((label, trimmed.to_string()));
                    }
                }
            }
        }

        // Sampling parameters (supports both monolithic KSampler and modular
        // SamplerCustomAdvanced + RandomNoise + KSamplerSelect + BasicScheduler + CFGGuider).
        let is_sampler_related = class_type.contains("Sampler")
            || class_type.contains("Noise")
            || class_type.contains("Scheduler")
            || class_type.contains("Guider");
        if is_sampler_related {
            if summary.sampling.seed.is_none() {
                summary.sampling.seed = inputs
                    .get("seed")
                    .or_else(|| inputs.get("noise_seed"))
                    .and_then(Value::as_i64);
            }
            if summary.sampling.steps.is_none() {
                summary.sampling.steps = inputs.get("steps").and_then(Value::as_u64);
            }
            if summary.sampling.cfg.is_none() {
                summary.sampling.cfg = inputs.get("cfg").and_then(Value::as_f64);
            }
            if summary.sampling.sampler_name.is_none() {
                summary.sampling.sampler_name = inputs
                    .get("sampler_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
            }
            if summary.sampling.scheduler.is_none() {
                summary.sampling.scheduler = inputs
                    .get("scheduler")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
            }
            if summary.sampling.denoise.is_none() {
                summary.sampling.denoise = inputs.get("denoise").and_then(Value::as_f64);
            }
        }

        // Dimensions / video length / fps
        let is_latent_or_video = class_type.contains("Latent")
            || class_type.contains("MiniMaxH3")
            || class_type.contains("Video");
        if is_latent_or_video {
            if summary.dimensions.width.is_none() {
                summary.dimensions.width = inputs.get("width").and_then(Value::as_u64);
            }
            if summary.dimensions.height.is_none() {
                summary.dimensions.height = inputs.get("height").and_then(Value::as_u64);
            }
            if summary.dimensions.batch_size.is_none() {
                summary.dimensions.batch_size = inputs
                    .get("batch_size")
                    .and_then(Value::as_u64)
                    .filter(|&b| b > 1);
            }
            if summary.dimensions.length.is_none() {
                summary.dimensions.length = inputs.get("length").and_then(Value::as_u64);
            }
            if summary.dimensions.fps.is_none() {
                summary.dimensions.fps = inputs.get("fps").and_then(Value::as_f64);
            }
        }
    }

    summary
}

/// Parse a single entry from ComfyUI `/history` or `/history/{prompt_id}`.
pub(super) fn parse_history_entry(prompt_id: &str, entry: &Value) -> HistoryRun {
    let queue_number = entry
        .get("prompt")
        .and_then(|p| p.get(0))
        .and_then(Value::as_i64);
    let workflow = entry
        .get("prompt")
        .and_then(|p| p.get(2))
        .map(summarize_workflow_graph)
        .unwrap_or_default();

    let status = entry.get("status");
    let status_str = status
        .and_then(|s| s.get("status_str"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let completed = status
        .and_then(|s| s.get("completed"))
        .and_then(Value::as_bool);

    let mut started_ms: Option<i64> = None;
    let mut ended_ms: Option<i64> = None;
    let mut cached_nodes: usize = 0;
    let mut error: Option<HistoryErrorDetail> = None;

    if let Some(messages) = status
        .and_then(|s| s.get("messages"))
        .and_then(Value::as_array)
    {
        for msg in messages {
            let kind = msg.get(0).and_then(Value::as_str).unwrap_or_default();
            let payload = msg.get(1);
            let ts = payload
                .and_then(|p| p.get("timestamp"))
                .and_then(Value::as_i64);

            match kind {
                "execution_start" => {
                    if let Some(t) = ts {
                        started_ms = Some(started_ms.map_or(t, |cur| cur.min(t)));
                    }
                }
                "execution_cached" => {
                    if let Some(nodes) = payload
                        .and_then(|p| p.get("nodes"))
                        .and_then(Value::as_array)
                    {
                        cached_nodes += nodes.len();
                    }
                }
                "execution_success" | "execution_interrupted" => {
                    if let Some(t) = ts {
                        ended_ms = Some(ended_ms.map_or(t, |cur| cur.max(t)));
                    }
                }
                "execution_error" => {
                    if let Some(t) = ts {
                        ended_ms = Some(ended_ms.map_or(t, |cur| cur.max(t)));
                    }
                    let node_id = payload
                        .and_then(|p| p.get("node_id"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let node_type = payload
                        .and_then(|p| p.get("node_type"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let exception_type = payload
                        .and_then(|p| p.get("exception_type"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    let message = payload
                        .and_then(|p| p.get("exception_message"))
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            status.map(comfy_status_error_detail).unwrap_or_default()
                        });
                    error = Some(HistoryErrorDetail {
                        node_id,
                        node_type,
                        exception_type,
                        message,
                    });
                }
                _ => {}
            }
        }
    }

    if error.is_none() && (status_str == "error" || status_str == "failure") {
        let message = status.map(comfy_status_error_detail).unwrap_or_default();
        if !message.is_empty() {
            error = Some(HistoryErrorDetail {
                node_id: None,
                node_type: None,
                exception_type: None,
                message,
            });
        }
    }

    let outputs = entry
        .get("outputs")
        .map(|o| extract_outputs(o, ALL_OUTPUT_KEYS))
        .unwrap_or_default();

    HistoryRun {
        prompt_id: prompt_id.to_string(),
        queue_number,
        status_str,
        completed,
        started_ms,
        ended_ms,
        cached_nodes,
        error,
        workflow,
        outputs,
    }
}

/// Parse an entire `/history` response object and sort runs newest-first.
pub(super) fn parse_history_map(hist: &Value) -> Vec<HistoryRun> {
    let Some(obj) = hist.as_object() else {
        return Vec::new();
    };
    let mut runs: Vec<HistoryRun> = obj
        .iter()
        .map(|(id, entry)| parse_history_entry(id, entry))
        .collect();
    runs.sort_by_key(|a| std::cmp::Reverse(a.sort_key()));
    runs
}

fn format_timestamp_ms(ms: i64) -> Option<String> {
    DateTime::<Utc>::from_timestamp_millis(ms)
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S UTC").to_string())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let single_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let truncated: String = single_line.chars().take(max_chars).collect();
    if single_line.chars().nth(max_chars).is_some() {
        format!("{truncated}…")
    } else {
        truncated
    }
}

fn format_workflow_lines(out: &mut String, wf: &WorkflowSummary, full_prompts: bool, indent: &str) {
    if !wf.models.is_empty() {
        let items: Vec<String> = wf.models.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let _ = writeln!(out, "{indent}models: {}", items.join(", "));
    }
    if !wf.loras.is_empty() {
        let items: Vec<String> = wf
            .loras
            .iter()
            .map(|(name, strength)| match strength {
                Some(s) => format!("{name} ({s})"),
                None => name.clone(),
            })
            .collect();
        let _ = writeln!(out, "{indent}loras: {}", items.join(", "));
    }
    if !wf.input_media.is_empty() {
        let items: Vec<String> = wf
            .input_media
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let _ = writeln!(out, "{indent}inputs: {}", items.join(", "));
    }
    if !wf.dimensions.is_empty() {
        let mut parts = Vec::new();
        if let (Some(w), Some(h)) = (wf.dimensions.width, wf.dimensions.height) {
            parts.push(format!("{w}x{h}"));
        }
        if let Some(len) = wf.dimensions.length {
            if let Some(fps) = wf.dimensions.fps {
                parts.push(format!("{len} frames @ {fps}fps"));
            } else {
                parts.push(format!("{len} frames"));
            }
        } else if let Some(fps) = wf.dimensions.fps {
            parts.push(format!("{fps}fps"));
        }
        if let Some(b) = wf.dimensions.batch_size {
            parts.push(format!("batch={b}"));
        }
        if !parts.is_empty() {
            let _ = writeln!(out, "{indent}size: {}", parts.join("  "));
        }
    }
    if !wf.sampling.is_empty() {
        let mut parts = Vec::new();
        if let Some(seed) = wf.sampling.seed {
            parts.push(format!("seed={seed}"));
        }
        if let Some(steps) = wf.sampling.steps {
            parts.push(format!("steps={steps}"));
        }
        if let Some(cfg) = wf.sampling.cfg {
            parts.push(format!("cfg={cfg}"));
        }
        if let Some(sampler) = &wf.sampling.sampler_name {
            parts.push(format!("sampler={sampler}"));
        }
        if let Some(sched) = &wf.sampling.scheduler {
            parts.push(format!("scheduler={sched}"));
        }
        if let Some(denoise) = wf.sampling.denoise {
            parts.push(format!("denoise={denoise}"));
        }
        if !parts.is_empty() {
            let _ = writeln!(out, "{indent}sampling: {}", parts.join(" "));
        }
    }
    for (label, text) in &wf.prompts {
        let rendered = if full_prompts {
            text.clone()
        } else {
            truncate_chars(text, PROMPT_PREVIEW_CHARS)
        };
        let _ = writeln!(out, "{indent}prompt ({label}): {rendered}");
    }
}

fn format_history_run(
    out: &mut String,
    base: &Url,
    run: &HistoryRun,
    full_prompts: bool,
    index_prefix: Option<usize>,
) {
    let mut header = String::new();
    if let Some(idx) = index_prefix {
        let _ = write!(header, "{idx}. ");
    }
    let _ = write!(header, "prompt_id={}", run.prompt_id);
    if let Some(q) = run.queue_number {
        let _ = write!(header, " (#{q})");
    }
    let _ = write!(header, " — status={}", run.status_str);
    if let Some(dur) = run.duration_secs() {
        let _ = write!(header, " ({dur:.2}s)");
    }
    let _ = writeln!(out, "{header}");

    if let Some(ts) = run
        .ended_ms
        .or(run.started_ms)
        .and_then(format_timestamp_ms)
    {
        let mut meta = format!("  time: {ts}");
        if run.workflow.node_count > 0 {
            let _ = write!(meta, "  nodes: {}", run.workflow.node_count);
            if run.cached_nodes > 0 {
                let _ = write!(meta, " ({} cached)", run.cached_nodes);
            }
        }
        let _ = writeln!(out, "{meta}");
    } else if run.workflow.node_count > 0 {
        let _ = writeln!(out, "  nodes: {}", run.workflow.node_count);
    }

    if let Some(err) = &run.error {
        let mut where_str = String::new();
        if let Some(nt) = &err.node_type {
            where_str.push_str(nt);
        }
        if let Some(nid) = &err.node_id {
            if !where_str.is_empty() {
                where_str.push(' ');
            }
            let _ = write!(where_str, "[node {nid}]");
        }
        if let Some(et) = &err.exception_type {
            if !where_str.is_empty() {
                where_str.push_str(" — ");
            }
            where_str.push_str(et);
        }
        if where_str.is_empty() {
            let _ = writeln!(out, "  error: {}", err.message);
        } else {
            let _ = writeln!(out, "  error ({where_str}): {}", err.message);
        }
    }

    format_workflow_lines(out, &run.workflow, full_prompts, "  ");

    if run.outputs.is_empty() {
        let _ = writeln!(out, "  outputs: (none)");
    } else {
        let _ = writeln!(out, "  outputs ({}):", run.outputs.len());
        for item in &run.outputs {
            let url = view_url(base, &item.filename, &item.subfolder, &item.typ);
            let display_name = if item.subfolder.is_empty() {
                item.filename.clone()
            } else {
                format!("{}/{}", item.subfolder, item.filename)
            };
            let _ = writeln!(
                out,
                "    - {display_name} [node {}, type={}]",
                item.node_id, item.typ
            );
            let _ = writeln!(out, "      view: {url}");
        }
    }
}

pub(super) async fn run_history(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let include_raw = args.raw.unwrap_or(false);
    let raw_json = args.raw_json.unwrap_or(false);

    let requested_id = args.prompt_id.trim();
    if !requested_id.is_empty() {
        let pid = validate_path_segment(requested_id, "prompt_id")?;
        let url = api_url(&base, &format!("history/{pid}"))?;
        let resp = client
            .get(url)
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
            .with_context(|| format!("Failed to GET ComfyUI /history/{pid}"))?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .context("Failed to read ComfyUI /history response body")?;
        if !status.is_success() {
            bail!("ComfyUI /history/{pid} returned HTTP {status}: {text}");
        }
        if raw_json {
            return Ok(text);
        }
        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON from ComfyUI /history/{pid}"))?;
        let Some(entry) = parsed.get(pid) else {
            return Ok(format!(
                "No ComfyUI history entry found for prompt_id '{pid}'."
            ));
        };
        let run = parse_history_entry(pid, entry);
        let mut out = String::new();
        format_history_run(&mut out, &base, &run, true, None);
        if include_raw && let Some(graph) = entry.get("prompt").and_then(|p| p.get(2)) {
            let pretty = serde_json::to_string_pretty(graph).unwrap_or_else(|_| graph.to_string());
            let _ = writeln!(out, "\nRaw prompt graph:\n{pretty}");
        }
        return Ok(out.trim_end().to_string());
    }

    let limit = args
        .limit
        .unwrap_or(DEFAULT_HISTORY_LIMIT)
        .clamp(1, MAX_HISTORY_LIMIT);

    let mut url = api_url(&base, "history")?;
    url.query_pairs_mut()
        .append_pair("max_items", &limit.to_string());

    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to GET ComfyUI /history")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /history response body")?;
    if !status.is_success() {
        bail!("ComfyUI /history returned HTTP {status}: {text}");
    }
    if raw_json {
        return Ok(text);
    }
    let parsed: Value =
        serde_json::from_str(&text).context("Invalid JSON from ComfyUI /history")?;

    let mut runs = parse_history_map(&parsed);
    if runs.is_empty() {
        return Ok("No runs recorded in ComfyUI history.".to_string());
    }
    runs.truncate(limit);

    let full_prompts = runs.len() == 1 || include_raw;
    let mut out = String::new();
    let _ = writeln!(out, "ComfyUI recent runs (showing {} newest):", runs.len());
    for (idx, run) in runs.iter().enumerate() {
        out.push('\n');
        format_history_run(&mut out, &base, run, full_prompts, Some(idx + 1));
    }
    if include_raw
        && runs.len() == 1
        && let Some(graph) = parsed
            .get(&runs[0].prompt_id)
            .and_then(|e| e.get("prompt"))
            .and_then(|p| p.get(2))
    {
        let pretty = serde_json::to_string_pretty(graph).unwrap_or_else(|_| graph.to_string());
        let _ = writeln!(out, "\nRaw prompt graph:\n{pretty}");
    }
    Ok(out.trim_end().to_string())
}

// ── Queue ────────────────────────────────────────────────────────────────────

fn format_queue_items(out: &mut String, label: &str, items: &[Value]) {
    let _ = writeln!(out, "{label} ({}):", items.len());
    if items.is_empty() {
        let _ = writeln!(out, "  (none)");
        return;
    }
    for (idx, item) in items.iter().enumerate() {
        let qnum = item.get(0).and_then(Value::as_i64);
        let pid = item.get(1).and_then(Value::as_str).unwrap_or("<unknown>");
        let mut header = format!("  {}. prompt_id={pid}", idx + 1);
        if let Some(n) = qnum {
            let _ = write!(header, " (#{n})");
        }
        let _ = writeln!(out, "{header}");
        if let Some(graph) = item.get(2) {
            let wf = summarize_workflow_graph(graph);
            format_workflow_lines(out, &wf, false, "     ");
        }
    }
}

pub(super) fn format_queue_response(queue: &Value) -> String {
    let running = queue
        .get("queue_running")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let pending = queue
        .get("queue_pending")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if running.is_empty() && pending.is_empty() {
        return "ComfyUI queue is idle (0 running, 0 pending).".to_string();
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "ComfyUI queue ({} running, {} pending):\n",
        running.len(),
        pending.len()
    );
    format_queue_items(&mut out, "Running", running);
    out.push('\n');
    format_queue_items(&mut out, "Pending", pending);
    out.trim_end().to_string()
}

pub(super) async fn run_queue(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let url = api_url(&base, "queue")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to GET ComfyUI /queue")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /queue response body")?;
    if !status.is_success() {
        bail!("ComfyUI /queue returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text).context("Invalid JSON from ComfyUI /queue")?;
    Ok(format_queue_response(&parsed))
}

// ── Models ───────────────────────────────────────────────────────────────────

/// Domain scope for filtering ComfyUI models so image, video, and audio models
/// stay cleanly isolated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(in crate::tools) enum ModelScope {
    /// Show all models across all ComfyUI folders (unfiltered by modality).
    #[default]
    All,
    /// Show only image-generation models (grouped by `[comfyui.model_prefixes].image`).
    Image,
    /// Show only video-generation models (grouped by `[comfyui.model_prefixes].video`).
    Video,
    /// Show only audio-generation models (grouped by `[comfyui.model_prefixes].audio`,
    /// plus `audio_encoders`, `YuE2Options.checkpoint` labels, and detected audio nodes).
    Audio,
    /// Show models that do not match any configured `image`, `video`, or `audio`
    /// prefix (useful for spotting newly downloaded or uncategorized files).
    Unassigned,
}

impl ModelScope {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Unassigned => "unassigned",
        }
    }

    fn allowed_folders(self) -> Option<&'static [&'static str]> {
        match self {
            Self::All | Self::Unassigned => None,
            Self::Image => Some(&[
                "diffusion_models",
                "unet",
                "text_encoders",
                "clip",
                "vae",
                "loras",
                "checkpoints",
            ]),
            Self::Video => Some(&[
                "diffusion_models",
                "unet",
                "text_encoders",
                "clip",
                "vae",
                "loras",
            ]),
            Self::Audio => Some(&["checkpoints", "loras", "audio_encoders"]),
        }
    }

    fn is_unfiltered_folder(self, folder: &str) -> bool {
        matches!(self, Self::Audio) && folder.eq_ignore_ascii_case("audio_encoders")
    }

    fn resolved_prefixes(self, settings: &ComfyUiSettings) -> Vec<String> {
        match self {
            Self::All => Vec::new(),
            Self::Image => settings.model_prefixes.resolved_image(),
            Self::Video => settings.model_prefixes.resolved_video(),
            Self::Audio => settings.model_prefixes.resolved_audio(),
            Self::Unassigned => settings.model_prefixes.all_resolved(),
        }
    }
}

/// Request parameters for the shared ComfyUI model-listing engine used by
/// `comfyui models`, `image_gen list_models`, `video_gen list_models`, and
/// `audio_gen list_models`.
pub(in crate::tools) struct ModelsListRequest<'a> {
    pub scope: ModelScope,
    pub folder: &'a str,
    pub query: &'a str,
    pub limit: Option<usize>,
    pub server_url: &'a str,
}

#[derive(Debug, Default)]
pub(super) struct AudioNodeDiagnostics {
    pub yue2_options_checkpoints: Vec<String>,
    pub detected_nodes: Vec<String>,
}

const AUDIO_DIAGNOSTIC_NODES: &[&str] = &[
    "YuE2GenerateMusic",
    "YuE2GenerateABC",
    "EmptyYuE2LatentAudio",
    "SheetSage2AudioToABC",
    "SaveAudioAdvanced",
    "YuE2LoRA",
    "YuE2Options",
    "YuE2GenerateSong",
];

fn normalize_model_path(name: &str) -> String {
    name.replace('\\', "/")
}

fn match_longest_prefix<'a>(name: &str, prefixes: &'a [String]) -> Option<&'a str> {
    let norm = normalize_model_path(name);
    prefixes
        .iter()
        .filter(|p| norm.starts_with(p.as_str()))
        .max_by_key(|p| p.len())
        .map(String::as_str)
}

fn matches_root_prefixed_label(label: &str, prefixes: &[String]) -> bool {
    let trimmed = label.trim();
    if trimmed.eq_ignore_ascii_case("auto") || prefixes.is_empty() {
        return true;
    }
    let norm = normalize_model_path(trimmed);
    if prefixes.iter().any(|p| norm.starts_with(p.as_str())) {
        return true;
    }
    if let Some((_, rest)) = norm.split_once('/') {
        return prefixes.iter().any(|p| rest.starts_with(p.as_str()));
    }
    false
}

fn folder_order_rank(folder: &str) -> (usize, String) {
    let rank = match folder.to_ascii_lowercase().as_str() {
        "diffusion_models" => 0,
        "unet" => 1,
        "text_encoders" => 2,
        "clip" => 3,
        "vae" => 4,
        "loras" => 5,
        "checkpoints" => 6,
        "audio_encoders" => 7,
        _ => 100,
    };
    (rank, folder.to_ascii_lowercase())
}

fn sort_dedup_names(mut names: Vec<String>) -> Vec<String> {
    names.retain(|n| !n.trim().is_empty());
    names.sort_by_key(|s| s.to_ascii_lowercase());
    names.dedup();
    names
}

fn filter_model_names(mut names: Vec<String>, query: &str) -> Vec<String> {
    let q = query.trim().to_ascii_lowercase();
    if !q.is_empty() {
        names.retain(|n| n.to_ascii_lowercase().contains(&q));
    }
    sort_dedup_names(names)
}

fn dedup_alias_folders(folders: &mut Vec<(String, Vec<String>)>) {
    let dm = folders
        .iter()
        .find(|(f, _)| f.eq_ignore_ascii_case("diffusion_models"))
        .map(|(_, v)| v.clone());
    let te = folders
        .iter()
        .find(|(f, _)| f.eq_ignore_ascii_case("text_encoders"))
        .map(|(_, v)| v.clone());
    folders.retain(|(f, v)| {
        if f.eq_ignore_ascii_case("unet")
            && let Some(ref dm_v) = dm
            && dm_v == v
        {
            return false;
        }
        if f.eq_ignore_ascii_case("clip")
            && let Some(ref te_v) = te
            && te_v == v
        {
            return false;
        }
        true
    });
}

fn append_folder_model_list(out: &mut String, folder: &str, items: &[String], limit: usize) {
    let total = items.len();
    let _ = writeln!(out, "### {folder} ({total})");
    for item in items.iter().take(limit) {
        let _ = writeln!(out, "  - {item}");
    }
    if total > limit {
        let _ = writeln!(
            out,
            "  ... and {} more (raise `limit` or pass `query=` to filter)",
            total - limit
        );
    }
    out.push('\n');
}

fn append_indented_folder_model_list(
    out: &mut String,
    folder: &str,
    items: &[String],
    limit: usize,
) {
    let total = items.len();
    let _ = writeln!(out, "  {folder} ({total}):");
    for item in items.iter().take(limit) {
        let _ = writeln!(out, "    - {item}");
    }
    if total > limit {
        let _ = writeln!(
            out,
            "    ... and {} more (raise `limit` or pass `query=` to filter)",
            total - limit
        );
    }
}

/// Fallback for older ComfyUI builds without `/models` REST routes: extract
/// model file lists from `/object_info` across common loader nodes.
pub(super) fn extract_models_from_object_info(info: &Value) -> BTreeMap<String, Vec<String>> {
    const NODE_MAPPINGS: &[(&str, &str, &str)] = &[
        ("CheckpointLoaderSimple", "ckpt_name", "checkpoints"),
        ("UNETLoader", "unet_name", "diffusion_models"),
        ("CLIPLoader", "clip_name", "text_encoders"),
        ("DualCLIPLoader", "clip_name1", "text_encoders"),
        ("VAELoader", "vae_name", "vae"),
        ("LoraLoaderModelOnly", "lora_name", "loras"),
        ("LoraLoader", "lora_name", "loras"),
        ("AudioEncoderLoader", "audio_encoder_name", "audio_encoders"),
        ("ControlNetLoader", "control_net_name", "controlnet"),
        ("UpscaleModelLoader", "model_name", "upscale_models"),
        ("CLIPVisionLoader", "clip_name", "clip_vision"),
    ];

    let mut folders: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    for &(node, param, folder) in NODE_MAPPINGS {
        let Some(list) = info
            .get(node)
            .and_then(|n| n.get("input"))
            .and_then(|i| i.get("required"))
            .and_then(|r| r.get(param))
            .and_then(|spec| spec.get(0))
            .and_then(Value::as_array)
        else {
            continue;
        };
        let entry = folders.entry(folder.to_string()).or_default();
        for item in list {
            if let Some(s) = item.as_str()
                && !s.trim().is_empty()
            {
                entry.insert(s.to_string());
            }
        }
    }

    folders
        .into_iter()
        .map(|(k, set)| {
            let mut v: Vec<String> = set.into_iter().collect();
            v.sort_by_key(|s| s.to_ascii_lowercase());
            (k, v)
        })
        .collect()
}

pub(super) fn extract_audio_diagnostics(info: &Value) -> AudioNodeDiagnostics {
    let mut diag = AudioNodeDiagnostics::default();
    if let Some(yue2_opts) = info.get("YuE2Options") {
        for section in ["optional", "required"] {
            if let Some(list) = yue2_opts
                .get("input")
                .and_then(|i| i.get(section))
                .and_then(|s| s.get("checkpoint"))
                .and_then(|spec| spec.get(0))
                .and_then(Value::as_array)
            {
                for item in list {
                    if let Some(s) = item.as_str()
                        && !s.trim().is_empty()
                        && !diag.yue2_options_checkpoints.iter().any(|e| e == s)
                    {
                        diag.yue2_options_checkpoints.push(s.to_string());
                    }
                }
            }
        }
    }
    for &node in AUDIO_DIAGNOSTIC_NODES {
        if info.get(node).is_some_and(Value::is_object) {
            diag.detected_nodes.push(node.to_string());
        }
    }
    diag
}

async fn fetch_full_object_info(
    client: &reqwest::Client,
    base: &Url,
    request_secs: u64,
) -> Result<Value> {
    let url = api_url(base, "object_info")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to GET ComfyUI /object_info")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /object_info response body")?;
    if !status.is_success() {
        bail!("ComfyUI /object_info returned HTTP {status}: {text}");
    }
    serde_json::from_str(&text).context("Invalid JSON from ComfyUI /object_info")
}

async fn fetch_single_object_info_node(
    client: &reqwest::Client,
    base: &Url,
    request_secs: u64,
    node: &str,
) -> Option<Result<Option<Value>, u16>> {
    let url = api_url(base, &format!("object_info/{node}")).ok()?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .ok()?;
    let status = resp.status();
    if status.as_u16() == 404 || status.as_u16() == 405 {
        return Some(Err(status.as_u16()));
    }
    if !status.is_success() {
        return None;
    }
    let text = resp.text().await.ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    Some(Ok(parsed.get(node).filter(|v| v.is_object()).cloned()))
}

async fn fetch_audio_diagnostics(
    client: &reqwest::Client,
    base: &Url,
    request_secs: u64,
    cached_object_info: Option<&Value>,
) -> AudioNodeDiagnostics {
    if let Some(info) = cached_object_info {
        return extract_audio_diagnostics(info);
    }

    // Query only the 8 audio nodes concurrently to avoid transferring the full
    // multi-MB `/object_info` registry on servers that support `/object_info/{node}`.
    let (r0, r1, r2, r3, r4, r5, r6, r7) = tokio::join!(
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[0]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[1]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[2]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[3]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[4]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[5]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[6]),
        fetch_single_object_info_node(client, base, request_secs, AUDIO_DIAGNOSTIC_NODES[7]),
    );
    let results = [r0, r1, r2, r3, r4, r5, r6, r7];
    if results.iter().any(|r| matches!(r, Some(Err(_)))) {
        if let Ok(info) = fetch_full_object_info(client, base, request_secs).await {
            return extract_audio_diagnostics(&info);
        }
        return AudioNodeDiagnostics::default();
    }

    let mut synthetic = serde_json::Map::new();
    for (&node, res) in AUDIO_DIAGNOSTIC_NODES.iter().zip(results) {
        if let Some(Ok(Some(node_val))) = res {
            synthetic.insert(node.to_string(), node_val);
        }
    }
    extract_audio_diagnostics(&Value::Object(synthetic))
}

struct FetchedFolders {
    folders: Vec<(String, Vec<String>)>,
    empty_folders: Vec<String>,
    all_server_folders: Vec<String>,
    via_object_info: bool,
    object_info: Option<Value>,
}

async fn fetch_models_for_scope(
    client: &reqwest::Client,
    base: &Url,
    request_secs: u64,
    scope: ModelScope,
    folder_raw: &str,
) -> Result<FetchedFolders> {
    if !folder_raw.is_empty() {
        let folder = validate_path_segment(folder_raw, "folder")?;
        let url = api_url(base, &format!("models/{folder}"))?;
        let resp = client
            .get(url)
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
            .with_context(|| format!("Failed to GET ComfyUI /models/{folder}"))?;
        let status = resp.status();
        if status.as_u16() == 404 || status.as_u16() == 405 {
            let info = fetch_full_object_info(client, base, request_secs).await?;
            let by_folder = extract_models_from_object_info(&info);
            let folders = by_folder
                .into_iter()
                .filter(|(f, _)| f.eq_ignore_ascii_case(folder))
                .collect();
            return Ok(FetchedFolders {
                folders,
                empty_folders: Vec::new(),
                all_server_folders: vec![folder.to_string()],
                via_object_info: true,
                object_info: Some(info),
            });
        }
        let text = resp
            .text()
            .await
            .context("Failed to read ComfyUI /models response body")?;
        if !status.is_success() {
            bail!("ComfyUI /models/{folder} returned HTTP {status}: {text}");
        }
        let raw_list: Vec<String> = serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON array from ComfyUI /models/{folder}"))?;
        let sorted = sort_dedup_names(raw_list);
        let (folders, empty_folders) = if sorted.is_empty() {
            (Vec::new(), vec![folder.to_string()])
        } else {
            (vec![(folder.to_string(), sorted)], Vec::new())
        };
        return Ok(FetchedFolders {
            folders,
            empty_folders,
            all_server_folders: vec![folder.to_string()],
            via_object_info: false,
            object_info: None,
        });
    }

    let root_url = api_url(base, "models")?;
    let resp = client
        .get(root_url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to GET ComfyUI /models")?;
    let status = resp.status();
    if status.as_u16() == 404 || status.as_u16() == 405 {
        let info = fetch_full_object_info(client, base, request_secs).await?;
        let by_folder = extract_models_from_object_info(&info);
        let mut folders: Vec<(String, Vec<String>)> = match scope.allowed_folders() {
            Some(allowed) => by_folder
                .into_iter()
                .filter(|(f, _)| allowed.iter().any(|a| a.eq_ignore_ascii_case(f)))
                .collect(),
            None => by_folder.into_iter().collect(),
        };
        folders.sort_by_key(|(f, _)| folder_order_rank(f));
        return Ok(FetchedFolders {
            folders,
            empty_folders: Vec::new(),
            all_server_folders: Vec::new(),
            via_object_info: true,
            object_info: Some(info),
        });
    }
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /models response body")?;
    if !status.is_success() {
        bail!("ComfyUI /models returned HTTP {status}: {text}");
    }
    let mut server_folders: Vec<String> =
        serde_json::from_str(&text).context("Invalid JSON array from ComfyUI /models")?;
    server_folders.sort();
    server_folders.dedup();

    let target_folders: Vec<String> = match scope.allowed_folders() {
        Some(allowed) => {
            let mut picked = Vec::new();
            for &want in allowed {
                if let Some(found) = server_folders
                    .iter()
                    .find(|sf| sf.eq_ignore_ascii_case(want))
                    && !picked
                        .iter()
                        .any(|p: &String| p.eq_ignore_ascii_case(found))
                {
                    picked.push(found.clone());
                }
            }
            picked
        }
        None => server_folders.clone(),
    };

    let mut folders: Vec<(String, Vec<String>)> = Vec::new();
    let mut empty_folders: Vec<String> = Vec::new();

    for folder in &target_folders {
        if validate_path_segment(folder, "folder").is_err() {
            continue;
        }
        let Ok(url) = api_url(base, &format!("models/{folder}")) else {
            continue;
        };
        let Ok(r) = client
            .get(url)
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
        else {
            continue;
        };
        if !r.status().is_success() {
            continue;
        }
        let Ok(body) = r.text().await else {
            continue;
        };
        let Ok(items) = serde_json::from_str::<Vec<String>>(&body) else {
            continue;
        };
        let sorted = sort_dedup_names(items);
        if sorted.is_empty() {
            empty_folders.push(folder.clone());
        } else {
            folders.push((folder.clone(), sorted));
        }
    }

    if scope != ModelScope::All {
        dedup_alias_folders(&mut folders);
        folders.sort_by_key(|(f, _)| folder_order_rank(f));
    }

    Ok(FetchedFolders {
        folders,
        empty_folders,
        all_server_folders: server_folders,
        via_object_info: false,
        object_info: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_scoped_models(
    scope: ModelScope,
    folders: &[(String, Vec<String>)],
    empty_folders: &[String],
    all_server_folders: &[String],
    prefixes: &[String],
    folder_filter: &str,
    query: &str,
    limit: usize,
    via_object_info: bool,
    audio_diag: Option<&AudioNodeDiagnostics>,
) -> String {
    let query = query.trim();
    let folder_filter = folder_filter.trim();

    // 1. Unscoped (`all`): preserve folder-grouped server overview.
    if scope == ModelScope::All {
        let mut non_empty: Vec<(String, Vec<String>)> = Vec::new();
        let mut empty_out: Vec<String> = empty_folders.to_vec();
        for (folder, items) in folders {
            let filtered = filter_model_names(items.clone(), query);
            if filtered.is_empty() {
                if !empty_out.contains(folder) {
                    empty_out.push(folder.clone());
                }
            } else {
                non_empty.push((folder.clone(), filtered));
            }
        }

        if !folder_filter.is_empty() && !via_object_info {
            if non_empty.is_empty() {
                return if query.is_empty() {
                    format!("No models found in ComfyUI folder '{folder_filter}'.")
                } else {
                    format!(
                        "No models in ComfyUI folder '{folder_filter}' matched query '{query}'."
                    )
                };
            }
            let mut out = String::new();
            if !query.is_empty() {
                let _ = writeln!(out, "Filter: query=\"{query}\"\n");
            }
            for (folder, items) in &non_empty {
                append_folder_model_list(&mut out, folder, items, limit);
            }
            return out.trim_end().to_string();
        }

        if non_empty.is_empty() {
            if via_object_info {
                return if !folder_filter.is_empty() || !query.is_empty() {
                    format!(
                        "No ComfyUI models matched (folder={:?}, query={:?}).",
                        folder_filter, query
                    )
                } else {
                    "No models reported by ComfyUI.".to_string()
                };
            }
            return if query.is_empty() {
                if all_server_folders.is_empty() {
                    "ComfyUI reported no model folders.".to_string()
                } else {
                    format!(
                        "No models installed across folders: {}.",
                        all_server_folders.join(", ")
                    )
                }
            } else {
                format!("No ComfyUI models matched query '{query}'.")
            };
        }

        let mut out = String::new();
        if via_object_info {
            let _ = writeln!(out, "ComfyUI models (via /object_info fallback):\n");
        } else {
            let total_models: usize = non_empty.iter().map(|(_, v)| v.len()).sum();
            if query.is_empty() {
                let _ = writeln!(
                    out,
                    "ComfyUI models ({total_models} total across {} non-empty folder(s)):\n",
                    non_empty.len()
                );
            } else {
                let _ = writeln!(
                    out,
                    "ComfyUI models matching \"{query}\" ({total_models} match(es) across {} folder(s)):\n",
                    non_empty.len()
                );
            }
        }
        for (folder, items) in &non_empty {
            append_folder_model_list(&mut out, folder, items, limit);
        }
        if !via_object_info && query.is_empty() && !empty_out.is_empty() {
            let _ = writeln!(out, "Empty folders: {}", empty_out.join(", "));
        }
        return out.trim_end().to_string();
    }

    // 2. Unassigned: models outside all configured image/video/audio prefixes.
    if scope == ModelScope::Unassigned {
        let mut unassigned: Vec<(String, Vec<String>)> = Vec::new();
        let mut assigned_count = 0usize;

        for (folder, items) in folders {
            if folder.eq_ignore_ascii_case("audio_encoders") {
                assigned_count += items.len();
                continue;
            }
            let mut kept = Vec::new();
            for item in items {
                if match_longest_prefix(item, prefixes).is_some() {
                    assigned_count += 1;
                } else {
                    kept.push(item.clone());
                }
            }
            let filtered = filter_model_names(kept, query);
            if !filtered.is_empty() {
                unassigned.push((folder.clone(), filtered));
            }
        }

        if unassigned.is_empty() {
            let mut msg = if query.is_empty() {
                "No unassigned ComfyUI models found (every installed model matches a configured image/video/audio prefix).".to_string()
            } else {
                format!("No unassigned ComfyUI models matched query '{query}'.")
            };
            if assigned_count > 0 {
                let _ = write!(msg, " ({assigned_count} assigned model(s) excluded.)");
            }
            return msg;
        }

        let total: usize = unassigned.iter().map(|(_, v)| v.len()).sum();
        let mut out = String::new();
        let fallback_note = if via_object_info {
            ", via /object_info fallback"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "ComfyUI unassigned models ({total} match(es) outside configured prefixes{fallback_note}):\n"
        );
        for (folder, items) in &unassigned {
            append_folder_model_list(&mut out, folder, items, limit);
        }
        if assigned_count > 0 {
            let _ = writeln!(
                out,
                "({assigned_count} model(s) assigned to image/video/audio scopes hidden)"
            );
        }
        return out.trim_end().to_string();
    }

    // 3. Modality-scoped (`image`, `video`, `audio`):
    //    group by family prefix first, then folder, so architectures never mix.
    let scope_name = scope.as_str();
    let mut hidden_outside_scope = 0usize;
    let mut by_prefix: BTreeMap<usize, Vec<(String, Vec<String>)>> = BTreeMap::new();
    let mut unprefixed_folders: Vec<(String, Vec<String>)> = Vec::new();

    for (folder, items) in folders {
        let unfiltered_folder = scope.is_unfiltered_folder(folder) || prefixes.is_empty();
        if unfiltered_folder && prefixes.is_empty() {
            let filtered = filter_model_names(items.clone(), query);
            if !filtered.is_empty() {
                unprefixed_folders.push((folder.clone(), filtered));
            }
            continue;
        }

        let mut per_prefix: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        let mut folder_unprefixed: Vec<String> = Vec::new();

        for item in items {
            if let Some(matched) = match_longest_prefix(item, prefixes)
                && let Some(idx) = prefixes.iter().position(|p| p == matched)
            {
                per_prefix.entry(idx).or_default().push(item.clone());
            } else if unfiltered_folder {
                folder_unprefixed.push(item.clone());
            } else {
                hidden_outside_scope += 1;
            }
        }

        for (idx, group_items) in per_prefix {
            let filtered = filter_model_names(group_items, query);
            if !filtered.is_empty() {
                by_prefix
                    .entry(idx)
                    .or_default()
                    .push((folder.clone(), filtered));
            }
        }

        if !folder_unprefixed.is_empty() {
            let filtered = filter_model_names(folder_unprefixed, query);
            if !filtered.is_empty() {
                unprefixed_folders.push((folder.clone(), filtered));
            }
        }
    }

    // Audio-specific diagnostics (YuE2Options.checkpoint + detected custom nodes).
    let yue2_ckpts: Vec<String> = audio_diag
        .map(|d| {
            let kept: Vec<String> = d
                .yue2_options_checkpoints
                .iter()
                .filter(|c| matches_root_prefixed_label(c, prefixes))
                .cloned()
                .collect();
            if query.is_empty() {
                kept
            } else {
                let q = query.to_ascii_lowercase();
                kept.into_iter()
                    .filter(|c| c.to_ascii_lowercase().contains(&q))
                    .collect()
            }
        })
        .unwrap_or_default();
    let detected_audio_nodes: &[String] = audio_diag
        .map(|d| d.detected_nodes.as_slice())
        .unwrap_or(&[]);

    let has_models = !by_prefix.is_empty() || !unprefixed_folders.is_empty();
    let has_audio_extras = !yue2_ckpts.is_empty() || !detected_audio_nodes.is_empty();

    if !has_models && !has_audio_extras {
        let mut msg = if !query.is_empty() {
            format!("No ComfyUI {scope_name} models matched query '{query}'.")
        } else if !prefixes.is_empty() {
            format!(
                "No ComfyUI {scope_name} models matched prefixes [{}].",
                prefixes.join(", ")
            )
        } else {
            format!("No ComfyUI {scope_name} models found.")
        };
        if hidden_outside_scope > 0 {
            let _ = write!(
                msg,
                " ({hidden_outside_scope} model(s) outside configured {scope_name} prefixes hidden; run `comfyui models scope=all` to view all)"
            );
        }
        return msg;
    }

    let mut out = String::new();
    let mut meta_parts: Vec<String> = vec![format!("scope={scope_name}")];
    if !prefixes.is_empty() {
        meta_parts.push(format!("prefixes: {}", prefixes.join(", ")));
    }
    if !folder_filter.is_empty() {
        meta_parts.push(format!("folder={folder_filter}"));
    }
    if !query.is_empty() {
        meta_parts.push(format!("query=\"{query}\""));
    }
    if via_object_info {
        meta_parts.push("via /object_info fallback".to_string());
    }
    let _ = writeln!(
        out,
        "ComfyUI {scope_name} models ({}):\n",
        meta_parts.join(", ")
    );

    // Render prefix-grouped families first.
    for (idx, mut folder_lists) in by_prefix {
        let prefix = &prefixes[idx];
        folder_lists.sort_by_key(|(f, _)| folder_order_rank(f));
        let total: usize = folder_lists.iter().map(|(_, v)| v.len()).sum();
        let _ = writeln!(out, "### {prefix} ({total})");
        for (folder, items) in &folder_lists {
            append_indented_folder_model_list(&mut out, folder, items, limit);
        }
        out.push('\n');
    }

    // Render unprefixed folders (e.g. `audio_encoders`, or all folders when prefixes = []).
    unprefixed_folders.sort_by_key(|(f, _)| folder_order_rank(f));
    for (folder, items) in &unprefixed_folders {
        append_folder_model_list(&mut out, folder, items, limit);
    }

    // Audio extras: YuE2Options.checkpoint labels + detected custom nodes.
    if !yue2_ckpts.is_empty() {
        append_folder_model_list(&mut out, "YuE2Options.checkpoint", &yue2_ckpts, limit);
    }
    if !detected_audio_nodes.is_empty() {
        let _ = writeln!(
            out,
            "Detected audio nodes: {}",
            detected_audio_nodes.join(", ")
        );
    }

    if hidden_outside_scope > 0 {
        let _ = writeln!(
            out,
            "({hidden_outside_scope} model(s) outside configured {scope_name} prefixes hidden; run `comfyui models scope=all` to view all)"
        );
    }

    out.trim_end().to_string()
}

/// Render a compact header label for `*_gen list_models` actions.
pub(in crate::tools) fn format_list_models_label(args: &Value) -> String {
    let folder = args
        .get("folder")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    match (!folder.is_empty(), !query.is_empty()) {
        (true, true) => format!("list_models [{folder}: {query}]"),
        (true, false) => format!("list_models [{folder}]"),
        (false, true) => format!("list_models [query={query}]"),
        (false, false) => "list_models".to_string(),
    }
}

/// Shared ComfyUI model-listing entrypoint called by `comfyui models`,
/// `image_gen list_models`, `video_gen list_models`, and `audio_gen list_models`.
pub(in crate::tools) async fn list_models_for_scope(
    req: &ModelsListRequest<'_>,
    ctx: &ToolContext,
) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(req.server_url, ctx).await?;
    let limit = req
        .limit
        .unwrap_or(DEFAULT_MODELS_LIMIT)
        .clamp(1, MAX_MODELS_LIMIT);

    let fetched =
        fetch_models_for_scope(&client, &base, request_secs, req.scope, req.folder).await?;
    let prefixes = req.scope.resolved_prefixes(&ctx.config.comfyui);

    let audio_diag = if req.scope == ModelScope::Audio {
        Some(
            fetch_audio_diagnostics(&client, &base, request_secs, fetched.object_info.as_ref())
                .await,
        )
    } else {
        None
    };

    Ok(format_scoped_models(
        req.scope,
        &fetched.folders,
        &fetched.empty_folders,
        &fetched.all_server_folders,
        &prefixes,
        req.folder,
        req.query,
        limit,
        fetched.via_object_info,
        audio_diag.as_ref(),
    ))
}

pub(super) async fn run_models(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    list_models_for_scope(
        &ModelsListRequest {
            scope: args.scope,
            folder: &args.folder,
            query: &args.query,
            limit: args.limit,
            server_url: &args.server_url,
        },
        ctx,
    )
    .await
}

// ── System stats ─────────────────────────────────────────────────────────────

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_mem_usage(free: Option<u64>, total: Option<u64>) -> Option<String> {
    let total = total.filter(|&t| t > 0)?;
    if let Some(free) = free {
        let used = total.saturating_sub(free);
        let pct = (used as f64 / total as f64) * 100.0;
        Some(format!(
            "{} used / {} total ({} free, {pct:.1}% used)",
            format_bytes(used),
            format_bytes(total),
            format_bytes(free)
        ))
    } else {
        Some(format!("{} total", format_bytes(total)))
    }
}

pub(super) fn format_system_stats(stats: &Value) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "ComfyUI system stats:");

    if let Some(sys) = stats.get("system") {
        if let Some(v) = sys.get("comfyui_version").and_then(Value::as_str) {
            let _ = writeln!(out, "  comfyui: {v}");
        }
        if let Some(v) = sys.get("pytorch_version").and_then(Value::as_str) {
            let _ = writeln!(out, "  pytorch: {v}");
        }
        if let Some(v) = sys.get("python_version").and_then(Value::as_str) {
            let first_line = v.lines().next().unwrap_or(v).trim();
            let _ = writeln!(out, "  python: {first_line}");
        }
        if let Some(os) = sys.get("os").and_then(Value::as_str) {
            let _ = writeln!(out, "  os: {os}");
        }
        let ram_free = sys.get("ram_free").and_then(Value::as_u64);
        let ram_total = sys.get("ram_total").and_then(Value::as_u64);
        if let Some(ram) = format_mem_usage(ram_free, ram_total) {
            let _ = writeln!(out, "  ram: {ram}");
        }
    }

    if let Some(devices) = stats.get("devices").and_then(Value::as_array) {
        if devices.is_empty() {
            let _ = writeln!(out, "\nDevices: (none reported)");
        } else {
            let _ = writeln!(out, "\nDevices ({}):", devices.len());
            for dev in devices {
                let name = dev
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("<unknown>");
                let typ = dev.get("type").and_then(Value::as_str).unwrap_or("");
                let idx = dev.get("index").and_then(Value::as_u64);
                let mut label = name.to_string();
                if !typ.is_empty()
                    && !name
                        .to_ascii_lowercase()
                        .contains(&typ.to_ascii_lowercase())
                {
                    if let Some(i) = idx {
                        let _ = write!(label, " ({typ}:{i})");
                    } else {
                        let _ = write!(label, " ({typ})");
                    }
                }
                let _ = writeln!(out, "  - {label}");
                let vram_free = dev.get("vram_free").and_then(Value::as_u64);
                let vram_total = dev.get("vram_total").and_then(Value::as_u64);
                if let Some(vram) = format_mem_usage(vram_free, vram_total) {
                    let _ = writeln!(out, "    vram: {vram}");
                }
                let torch_free = dev.get("torch_vram_free").and_then(Value::as_u64);
                let torch_total = dev.get("torch_vram_total").and_then(Value::as_u64);
                if let Some(tvram) = format_mem_usage(torch_free, torch_total) {
                    let _ = writeln!(out, "    torch_vram: {tvram}");
                }
            }
        }
    }

    out.trim_end().to_string()
}

pub(super) async fn run_system_stats(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let url = api_url(&base, "system_stats")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to GET ComfyUI /system_stats")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /system_stats response body")?;
    if !status.is_success() {
        bail!("ComfyUI /system_stats returned HTTP {status}: {text}");
    }
    let parsed: Value =
        serde_json::from_str(&text).context("Invalid JSON from ComfyUI /system_stats")?;
    Ok(format_system_stats(&parsed))
}
