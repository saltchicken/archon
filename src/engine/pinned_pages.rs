use super::{CoreEngine, EngineEvent, spawn_and_flatten};
use crate::session::{ChatMessage, PinnedPage};
use crate::tools;
use std::{fmt::Write as _, sync::Arc};
use tracing::error;

impl CoreEngine {
    async fn persist_pinned_pages(&mut self) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let pages = self.session.pinned_pages.clone();
        if let Err(e) = spawn_and_flatten(move || sessions.save_pinned_pages(&id, &pages)).await {
            error!("Failed to persist pinned pages: {e}");
        }
    }

    pub(super) async fn handle_pin_page(
        &mut self,
        url: Option<String>,
        tab_id: Option<String>,
        mode: Option<tools::browser::CaptureMode>,
        selector: Option<String>,
    ) {
        const MAX_PIN_BYTES: usize = 65_536;

        let capture = if let Some(raw_url) = url.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            tools::browser::capture_url_for_pin(&self.config, raw_url, mode, selector.as_deref())
                .await
        } else {
            tools::browser::capture_page_for_pin(
                &self.config,
                tab_id.as_deref(),
                mode,
                selector.as_deref(),
            )
            .await
        };

        let (url, title, captured_kind, mut body) = match capture {
            Ok(res) => res,
            Err(e) => {
                self.emit_error(format!("Failed to pin page: {e}")).await;
                return;
            }
        };

        let mut truncated_note = "";
        if body.len() > MAX_PIN_BYTES {
            let cut = body.floor_char_boundary(MAX_PIN_BYTES);
            body.truncate(cut);
            body.push_str("\n\n[Truncated to 64 KB pin limit]");
            truncated_note = " (truncated to 64 KB)";
        }

        let pinned_at = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let bytes = body.len();
        let est_tokens = bytes.div_ceil(4);

        let (pin_id, action_word) =
            if let Some(existing) = self.session.pinned_pages.iter_mut().find(|p| p.url == url) {
                existing.title = title.clone();
                existing.captured_kind = captured_kind.clone();
                existing.content = body;
                existing.pinned_at = pinned_at;
                (existing.id.clone(), "Updated pinned page")
            } else {
                let next_num = self
                    .session
                    .pinned_pages
                    .iter()
                    .filter_map(|p| p.id.parse::<usize>().ok())
                    .max()
                    .unwrap_or(0)
                    + 1;
                let id = next_num.to_string();
                self.session.pinned_pages.push(PinnedPage {
                    id: id.clone(),
                    url: url.clone(),
                    title: title.clone(),
                    captured_kind: captured_kind.clone(),
                    content: body,
                    pinned_at,
                });
                (id, "Pinned page")
            };

        self.persist_pinned_pages().await;
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
            self.session.pinned_pages.clone(),
        ));

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/pin".into()),
            ..ChatMessage::new(
                "local",
                format!(
                    "{action_word} [{pin_id}]: {title}\nURL: {url}\nCaptured: {captured_kind} (~{est_tokens} tokens){truncated_note}"
                ),
            )
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_unpin_page(&mut self, target: Option<String>) {
        let report = match target.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("all") | Some("*") => {
                let count = self.session.pinned_pages.len();
                self.session.pinned_pages.clear();
                if count == 0 {
                    "No pinned pages to remove.".to_string()
                } else {
                    format!("Unpinned all {count} page(s).")
                }
            }
            Some(key) => {
                if let Some(pos) = self
                    .session
                    .pinned_pages
                    .iter()
                    .position(|p| p.id == key || p.url == key)
                {
                    let removed = self.session.pinned_pages.remove(pos);
                    format!(
                        "Unpinned [{}]: {} ({})",
                        removed.id, removed.title, removed.url
                    )
                } else {
                    self.emit_error(format!(
                        "No pinned page matching '{key}'. Use `/pins` to list active pins."
                    ))
                    .await;
                    return;
                }
            }
        };

        self.persist_pinned_pages().await;
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
            self.session.pinned_pages.clone(),
        ));

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/unpin".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_list_pinned_pages(&mut self) {
        let report = if self.session.pinned_pages.is_empty() {
            "No pages are currently pinned in this session.".to_string()
        } else {
            let mut out = format!("Pinned pages ({}):\n", self.session.pinned_pages.len());
            for p in &self.session.pinned_pages {
                let est_tokens = p.content.len().div_ceil(4);
                let _ = writeln!(
                    out,
                    "  [{}] {} ({}, ~{} tok)\n      {}",
                    p.id, p.title, p.captured_kind, est_tokens, p.url
                );
            }
            out.trim_end().to_string()
        };

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/pins".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
    }
}
