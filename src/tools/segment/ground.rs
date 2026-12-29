//! Structured VLM grounding helper for `segment` (`target="..."`).
//!
//! Delegates one-shot visual localization to the configured vision model
//! (`app.vision_model`, active session model, or `default_model`) using the
//! exact same provider stack as `image_analyze`, returning a tight bounding box
//! plus interior positive / adjacent negative prompt points for SAM 2.1.

use super::sam::{PromptBox, PromptPoint, SamPrompt};
use crate::attachments::{DEFAULT_VISION_MAX_DIM, encode_image_bytes_for_vision};
use crate::provider::Provider;
use crate::tools::ToolContext;
use crate::tools::executor::progress::TOOL_ACTIVE_MODEL;
use crate::tools::image_analyze::resolve_vision_model;
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;

const GROUNDING_SYSTEM_PROMPT: &str = "\
You are a precise 2D visual grounding engine for image segmentation (SAM 2.1).
Return ONLY a single JSON object (no markdown fences, no commentary) with this schema:
{
  \"found\": true,
  \"label\": \"<short label>\",
  \"box_2d\": [ymin, xmin, ymax, xmax],
  \"positive_points\": [[y, x], ...],
  \"negative_points\": [[y, x], ...]
}
Rules:
- ALL coordinates are integers on a 0..1000 normalized grid where (0, 0) is top-left and (1000, 1000) is bottom-right.
- Use [y, x] order for both `box_2d` ([ymin, xmin, ymax, xmax]) and every point ([y, x]).
- `box_2d` must tightly enclose the requested target.
- `positive_points`: 1 to 3 points placed squarely ON the target surface itself (for thin/ring-shaped items like a necklace or frame, place points on the pendant/chain/material, NOT on the skin or empty space inside it).
- `negative_points`: 0 to 2 points placed on immediately adjacent skin/clothing/background that must NOT be included in the mask.
- If the requested target is not present in the image, return {\"found\": false, \"reason\": \"<brief reason>\"}.";

/// Result of grounding a text `target` via the configured vision model.
#[derive(Debug, Clone)]
pub struct GroundingResult {
    pub prompt: SamPrompt,
    pub label: Option<String>,
    pub model: String,
    pub provider_label: &'static str,
}

fn provider_label(provider: Provider) -> &'static str {
    match provider {
        Provider::Gemini => "gemini",
        Provider::Ollama => "ollama",
    }
}

/// Ask the configured vision model to localize `target` inside `raw_image_bytes`
/// (`orig_w × orig_h`) and return pixel-space SAM prompt geometry.
pub async fn ground_target(
    raw_image_bytes: &[u8],
    orig_w: u32,
    orig_h: u32,
    target: &str,
    model_override: Option<&str>,
    ctx: &ToolContext,
) -> Result<GroundingResult> {
    let target = target.trim();
    if target.is_empty() {
        bail!("`target` description cannot be empty.");
    }

    let active_model = TOOL_ACTIVE_MODEL.try_with(Clone::clone).ok();
    let model = resolve_vision_model(&ctx.config, active_model.as_deref(), model_override);
    let provider = ctx.config.provider_for(&model);
    let client = provider.build_client(&ctx.config)?;
    let num_ctx = ctx.config.context_for_model(&model);

    let bytes_owned = raw_image_bytes.to_vec();
    let rendition = tokio::task::spawn_blocking(move || {
        encode_image_bytes_for_vision(&bytes_owned, DEFAULT_VISION_MAX_DIM)
    })
    .await
    .map_err(|e| anyhow!("Grounding image encoding task panicked: {e}"))??;

    let user_prompt = format!(
        "Locate the following target for pixel-accurate segmentation: \"{target}\".\n\
         Return ONLY the JSON object with `found`, `label`, `box_2d`, `positive_points`, and `negative_points`."
    );

    let (text, _pt, _et) = provider
        .complete_oneshot_with_image(
            client,
            model.clone(),
            ctx.config.clone(),
            num_ctx,
            GROUNDING_SYSTEM_PROMPT,
            user_prompt,
            vec![rendition.b64],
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
            anyhow!(
                "Visual grounding via '{model}' ({}) failed: {err}.{hint}",
                provider_label(provider)
            )
        })?;

    let (prompt, label) = parse_grounding_response(&text, orig_w, orig_h, target)?;
    Ok(GroundingResult {
        prompt,
        label,
        model,
        provider_label: provider_label(provider),
    })
}

#[derive(Debug, Deserialize)]
struct RawGroundingPayload {
    #[serde(default = "default_found")]
    found: bool,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default, alias = "bbox", alias = "box")]
    box_2d: Option<[f32; 4]>,
    #[serde(default, alias = "points")]
    positive_points: Vec<[f32; 2]>,
    #[serde(default)]
    negative_points: Vec<[f32; 2]>,
}

fn default_found() -> bool {
    true
}

/// Extract and parse a structured grounding JSON response into pixel-space
/// [`SamPrompt`] coordinates for an `(orig_w, orig_h)` image.
pub(crate) fn parse_grounding_response(
    raw: &str,
    orig_w: u32,
    orig_h: u32,
    target: &str,
) -> Result<(SamPrompt, Option<String>)> {
    let json_slice = extract_json_payload(raw).ok_or_else(|| {
        let preview: String = raw.trim().chars().take(240).collect();
        anyhow!(
            "Vision model did not return a JSON grounding object for \"{target}\". Raw output: {preview}"
        )
    })?;

    let payload: RawGroundingPayload = if json_slice.trim_start().starts_with('[') {
        let mut items: Vec<RawGroundingPayload> = serde_json::from_str(json_slice)
            .with_context(|| format!("Failed to parse JSON grounding array for \"{target}\""))?;
        if items.is_empty() {
            bail!("Vision model returned an empty grounding array for \"{target}\".");
        }
        items.remove(0)
    } else {
        serde_json::from_str(json_slice)
            .with_context(|| format!("Failed to parse JSON grounding object for \"{target}\""))?
    };

    if !payload.found {
        let detail = payload
            .reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|r| format!(": {r}"))
            .unwrap_or_default();
        bail!("Target \"{target}\" was not found in the image{detail}.");
    }

    let w = orig_w as f32;
    let h = orig_h as f32;

    let bbox = match payload.box_2d {
        Some([ymin, xmin, ymax, xmax]) => {
            if ![ymin, xmin, ymax, xmax].iter().all(|v| v.is_finite()) {
                bail!("Grounding response contained non-finite `box_2d` coordinates.");
            }
            let raw_box = PromptBox {
                x1: (xmin.clamp(0.0, 1000.0) / 1000.0) * w,
                y1: (ymin.clamp(0.0, 1000.0) / 1000.0) * h,
                x2: (xmax.clamp(0.0, 1000.0) / 1000.0) * w,
                y2: (ymax.clamp(0.0, 1000.0) / 1000.0) * h,
            };
            Some(raw_box.normalized(orig_w, orig_h)?)
        }
        None => None,
    };

    let mut points =
        Vec::with_capacity(payload.positive_points.len() + payload.negative_points.len());
    for [y, x] in payload.positive_points {
        if x.is_finite() && y.is_finite() {
            points.push(PromptPoint {
                x: (x.clamp(0.0, 1000.0) / 1000.0) * w,
                y: (y.clamp(0.0, 1000.0) / 1000.0) * h,
                positive: true,
            });
        }
    }
    for [y, x] in payload.negative_points {
        if x.is_finite() && y.is_finite() {
            points.push(PromptPoint {
                x: (x.clamp(0.0, 1000.0) / 1000.0) * w,
                y: (y.clamp(0.0, 1000.0) / 1000.0) * h,
                positive: false,
            });
        }
    }

    if bbox.is_none() && points.is_empty() {
        bail!("Vision model returned neither `box_2d` nor prompt points for \"{target}\".");
    }

    let label = payload
        .label
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    Ok((SamPrompt { bbox, points }, label))
}

/// Extract a JSON object or array from raw LLM text, stripping optional
/// markdown code fences (` ```json ... ``` `) or leading/trailing prose.
fn extract_json_payload(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Strip fenced markdown blocks first if present.
    let candidate = if let Some(fence_start) = trimmed.find("```") {
        let after_open = &trimmed[fence_start + 3..];
        let body_start = after_open.find('\n').map_or(0, |i| i + 1);
        let body = &after_open[body_start..];
        if let Some(fence_end) = body.find("```") {
            body[..fence_end].trim()
        } else {
            body.trim()
        }
    } else {
        trimmed
    };

    // Find the outermost balanced `{ ... }` or `[ ... ]`.
    let (open_ch, close_ch, start) = match (candidate.find('{'), candidate.find('[')) {
        (Some(o), Some(a)) if a < o => ('[', ']', a),
        (Some(o), _) => ('{', '}', o),
        (None, Some(a)) => ('[', ']', a),
        (None, None) => return None,
    };

    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (rel_idx, ch) in candidate[start..].char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            c if c == open_ch => depth += 1,
            c if c == close_ch => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let end = start + rel_idx + ch.len_utf8();
                    return Some(&candidate[start..end]);
                }
            }
            _ => {}
        }
    }
    None
}
