//! Mutating/control ComfyUI server actions: `free`, `interrupt`, and
//! `fetch_output`.

use super::{
    ComfyUiArgs,
    client::{
        SavedMedia, api_url, build_client, comfy_queue_contains_running, comfy_queue_prompt_ids,
        comfy_task_key, download_and_save, format_saved_media, has_audio_extension,
        has_video_extension, record_generated_audio_path, record_generated_images,
        register_generated_images_in_registry, resolve_audio_output_dir, resolve_image_output_dir,
        resolve_video_output_dir,
    },
    inspect::{parse_history_entry, parse_history_map, validate_path_segment},
};
use crate::tools::ToolContext;
use anyhow::{Context, Result, bail};
use reqwest::Url;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

// ── Free VRAM / unload models ────────────────────────────────────────────────

pub(super) async fn run_free(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let unload_models = args.unload_models.unwrap_or(true);
    let free_memory = args.free_memory.unwrap_or(true);
    if !unload_models && !free_memory {
        bail!("At least one of `unload_models` or `free_memory` must be true.");
    }

    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let url = api_url(&base, "free")?;

    let resp = client
        .post(url)
        .json(&json!({
            "unload_models": unload_models,
            "free_memory": free_memory,
        }))
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to POST ComfyUI /free")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read ComfyUI /free response body")?;
    if !status.is_success() {
        bail!("ComfyUI /free returned HTTP {status}: {text}");
    }

    let mut actions = Vec::new();
    if unload_models {
        actions.push("unloaded cached models");
    }
    if free_memory {
        actions.push("freed execution memory/cache");
    }
    Ok(format!(
        "ComfyUI /free succeeded: {}.",
        actions.join(" and ")
    ))
}

// ── Interrupt / cancel server queue ──────────────────────────────────────────

/// Cancel any active Archon background tasks polling `prompt_ids` on `base`
/// without firing their ComfyUI cancellation hooks (since `comfyui interrupt`
/// has already signalled ComfyUI directly).
fn cancel_matching_bg_tasks(ctx: &ToolContext, base: &Url, prompt_ids: &[String]) -> Vec<String> {
    if prompt_ids.is_empty() {
        return Vec::new();
    }
    let Some(spawner) = ctx.bg_tasks.as_ref() else {
        return Vec::new();
    };
    let target_keys: HashSet<String> = prompt_ids
        .iter()
        .map(|pid| comfy_task_key(base, pid))
        .collect();
    spawner.cancel_by_external_key_without_hook(|key| target_keys.contains(key))
}

fn append_cancelled_tasks_note(notes: &mut Vec<String>, cancelled_jobs: &[String]) {
    if !cancelled_jobs.is_empty() {
        notes.push(format!(
            "cancelled Archon background task(s): {}",
            cancelled_jobs.join(", ")
        ));
    }
}

pub(super) async fn run_interrupt(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let clear_queue = args.clear_queue.unwrap_or(false);
    let raw_pid = args.prompt_id.trim();

    let mut notes: Vec<String> = Vec::new();
    let mut cancelled_jobs: Vec<String> = Vec::new();

    if !raw_pid.is_empty() {
        let pid = validate_path_segment(raw_pid, "prompt_id")?;
        let queue_url = api_url(&base, "queue")?;

        // 1. Delete from pending queue (no-op if already running or finished).
        let del_resp = client
            .post(queue_url.clone())
            .json(&json!({ "delete": [pid] }))
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
            .context("Failed to POST ComfyUI /queue delete")?;
        if !del_resp.status().is_success() {
            let status = del_resp.status();
            let text = del_resp.text().await.unwrap_or_default();
            bail!("ComfyUI /queue delete returned HTTP {status}: {text}");
        }
        notes.push(format!(
            "requested pending queue removal for prompt_id={pid}"
        ));

        // 2. Only send /interrupt if this prompt_id is actively executing so we
        //    never interrupt an unrelated generation. Also snapshot pending IDs
        //    when `clear_queue=true` so matching Archon background pollers are
        //    stopped instead of hanging until timeout.
        let q_resp = client
            .get(queue_url.clone())
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
            .context("Failed to GET ComfyUI /queue")?;
        let queue_json: Option<Value> = if q_resp.status().is_success() {
            q_resp
                .text()
                .await
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        } else {
            None
        };
        let is_running = queue_json
            .as_ref()
            .is_some_and(|v| comfy_queue_contains_running(v, pid));
        let pending_ids = if clear_queue {
            queue_json
                .as_ref()
                .map(|v| comfy_queue_prompt_ids(v, "queue_pending"))
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        if is_running {
            let interrupt_url = api_url(&base, "interrupt")?;
            let int_resp = client
                .post(interrupt_url)
                .json(&json!({ "prompt_id": pid }))
                .timeout(Duration::from_secs(request_secs))
                .send()
                .await
                .context("Failed to POST ComfyUI /interrupt")?;
            if !int_resp.status().is_success() {
                let status = int_resp.status();
                let text = int_resp.text().await.unwrap_or_default();
                bail!("ComfyUI /interrupt returned HTTP {status}: {text}");
            }
            notes.push(format!("interrupted active run prompt_id={pid}"));
        }

        cancelled_jobs.extend(cancel_matching_bg_tasks(ctx, &base, &[pid.to_string()]));

        if clear_queue {
            let clr_resp = client
                .post(queue_url)
                .json(&json!({ "clear": true }))
                .timeout(Duration::from_secs(request_secs))
                .send()
                .await
                .context("Failed to POST ComfyUI /queue clear")?;
            if !clr_resp.status().is_success() {
                let status = clr_resp.status();
                let text = clr_resp.text().await.unwrap_or_default();
                bail!("ComfyUI /queue clear returned HTTP {status}: {text}");
            }
            notes.push("cleared all remaining pending queue items".to_string());
            cancelled_jobs.extend(cancel_matching_bg_tasks(ctx, &base, &pending_ids));
        }

        append_cancelled_tasks_note(&mut notes, &cancelled_jobs);
        return Ok(format!("ComfyUI interrupt: {}.", notes.join("; ")));
    }

    // Best-effort snapshot of active/pending prompt IDs before clearing or
    // interrupting so matching Archon background pollers are cancelled without
    // failing interrupt if `/queue` is temporarily unresponsive.
    let (running_ids, pending_ids) = if ctx.bg_tasks.is_some()
        && let Ok(queue_url) = api_url(&base, "queue")
        && let Ok(q_resp) = client
            .get(queue_url)
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
        && q_resp.status().is_success()
        && let Ok(text) = q_resp.text().await
        && let Ok(queue_json) = serde_json::from_str::<Value>(&text)
    {
        let running = comfy_queue_prompt_ids(&queue_json, "queue_running");
        let pending = if clear_queue {
            comfy_queue_prompt_ids(&queue_json, "queue_pending")
        } else {
            Vec::new()
        };
        (running, pending)
    } else {
        (Vec::new(), Vec::new())
    };

    if clear_queue {
        let queue_url = api_url(&base, "queue")?;
        let clr_resp = client
            .post(queue_url)
            .json(&json!({ "clear": true }))
            .timeout(Duration::from_secs(request_secs))
            .send()
            .await
            .context("Failed to POST ComfyUI /queue clear")?;
        if !clr_resp.status().is_success() {
            let status = clr_resp.status();
            let text = clr_resp.text().await.unwrap_or_default();
            bail!("ComfyUI /queue clear returned HTTP {status}: {text}");
        }
        notes.push("cleared pending queue".to_string());
        cancelled_jobs.extend(cancel_matching_bg_tasks(ctx, &base, &pending_ids));
    }

    let interrupt_url = api_url(&base, "interrupt")?;
    let int_resp = client
        .post(interrupt_url)
        .timeout(Duration::from_secs(request_secs))
        .send()
        .await
        .context("Failed to POST ComfyUI /interrupt")?;
    if !int_resp.status().is_success() {
        let status = int_resp.status();
        let text = int_resp.text().await.unwrap_or_default();
        bail!("ComfyUI /interrupt returned HTTP {status}: {text}");
    }
    notes.push("sent interrupt to current execution".to_string());
    cancelled_jobs.extend(cancel_matching_bg_tasks(ctx, &base, &running_ids));

    append_cancelled_tasks_note(&mut notes, &cancelled_jobs);
    Ok(format!("ComfyUI interrupt: {}.", notes.join("; ")))
}

// ── Fetch outputs from a history run ─────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputKind {
    Image,
    Video,
    Audio,
    Other,
}

fn classify_output(filename: &str) -> OutputKind {
    let path = Path::new(filename);
    if has_video_extension(path) {
        OutputKind::Video
    } else if has_audio_extension(path) {
        OutputKind::Audio
    } else if super::client::has_image_extension(path) {
        OutputKind::Image
    } else {
        OutputKind::Other
    }
}

pub(super) async fn run_fetch_output(args: &ComfyUiArgs, ctx: &ToolContext) -> Result<String> {
    let request_secs = ctx.config.comfyui.resolved_request_timeout_secs();
    let download_secs = request_secs.max(120);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    let raw_pid = args.prompt_id.trim();
    let run = if !raw_pid.is_empty() {
        let pid = validate_path_segment(raw_pid, "prompt_id")?;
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
        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON from ComfyUI /history/{pid}"))?;
        let Some(entry) = parsed.get(pid) else {
            bail!("No ComfyUI history entry found for prompt_id '{pid}'.");
        };
        parse_history_entry(pid, entry)
    } else {
        let mut url = api_url(&base, "history")?;
        url.query_pairs_mut().append_pair("max_items", "1");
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
        let parsed: Value =
            serde_json::from_str(&text).context("Invalid JSON from ComfyUI /history")?;
        let mut runs = parse_history_map(&parsed);
        let Some(latest) = runs.drain(..).next() else {
            bail!("No runs recorded in ComfyUI history.");
        };
        latest
    };

    let downloadable: Vec<_> = run
        .outputs
        .into_iter()
        .filter(|item| !item.typ.eq_ignore_ascii_case("input"))
        .collect();

    if downloadable.is_empty() {
        return Ok(format!(
            "ComfyUI run prompt_id={} (status={}) produced no downloadable outputs.",
            run.prompt_id, run.status_str
        ));
    }

    let image_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    let video_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let audio_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);

    let mut saved_images: Vec<SavedMedia> = Vec::new();
    let mut saved_videos: Vec<SavedMedia> = Vec::new();
    let mut saved_other: Vec<(String, SavedMedia)> = Vec::new();

    for item in downloadable {
        let kind = classify_output(&item.filename);
        let dest_dir = match kind {
            OutputKind::Image | OutputKind::Other => &image_dir,
            OutputKind::Video => &video_dir,
            OutputKind::Audio => &audio_dir,
        };
        let saved = match download_and_save(
            &client,
            &base,
            &item.filename,
            &item.subfolder,
            &item.typ,
            dest_dir,
            download_secs,
        )
        .await
        {
            Ok(path) => SavedMedia {
                node_id: item.node_id,
                filename: item.filename,
                subfolder: item.subfolder,
                typ: item.typ,
                local_path: Some(path),
                download_error: None,
                metadata: item.metadata,
                registry_id: None,
            },
            Err(e) => SavedMedia {
                node_id: item.node_id,
                filename: item.filename,
                subfolder: item.subfolder,
                typ: item.typ,
                local_path: None,
                download_error: Some(format!("{e:#}")),
                metadata: item.metadata,
                registry_id: None,
            },
        };

        match kind {
            OutputKind::Image => saved_images.push(saved),
            OutputKind::Video => saved_videos.push(saved),
            OutputKind::Audio => saved_other.push(("audio".to_string(), saved)),
            OutputKind::Other => saved_other.push(("file".to_string(), saved)),
        }
    }

    if !saved_images.is_empty() {
        record_generated_images(ctx.session_id.as_deref(), &saved_images);
        if let Some(reg) = ctx.attachments.as_deref() {
            register_generated_images_in_registry(
                reg,
                ctx.session_id.as_deref(),
                &mut saved_images,
                None,
            );
        }
    }
    for (noun, item) in &saved_other {
        if noun == "audio"
            && let Some(path) = item.local_path.as_ref()
        {
            record_generated_audio_path(ctx.session_id.as_deref(), path.clone());
        }
    }

    let total = saved_images.len() + saved_videos.len() + saved_other.len();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Fetched {total} output(s) from ComfyUI run prompt_id={} (status={}):",
        run.prompt_id, run.status_str
    );
    if !saved_images.is_empty() {
        format_saved_media(&mut out, &base, &saved_images, "image", false);
    }
    if !saved_videos.is_empty() {
        format_saved_media(&mut out, &base, &saved_videos, "video", true);
    }
    for (noun, item) in &saved_other {
        format_saved_media(&mut out, &base, std::slice::from_ref(item), noun, false);
    }

    Ok(out.trim_end().to_string())
}
