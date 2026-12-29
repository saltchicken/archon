use crate::attachments::{ImageStaging, PersistedImageMeta, PersistedImageRecord};
use crate::audio_registry::{AudioAttachment, AudioKind, AudioMetadata};
use crate::file_registry::FileAttachment;
use crate::video_registry::{VideoAttachment, VideoKind, VideoMetadata};
use anyhow::{Context, Result};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;

use super::{
    ChatMessage, FORK_TITLE_PREFIX, PinnedPage, SessionData, SessionDetails, SessionMatchSnippet,
    SessionSearchHit, SessionStats, SessionSummary, effective_title, strip_fork_prefix,
    truncate_str,
};

pub struct SessionManager {
    conn: Mutex<Connection>,
}

impl SessionManager {
    pub fn new(raw_dir: &str) -> Result<Self> {
        let conn = crate::db::open_archon_db(raw_dir)?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                 model TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 system_prompt TEXT NOT NULL,
                 num_ctx INTEGER NOT NULL,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 message_count INTEGER NOT NULL DEFAULT 0,
                 messages_json TEXT NOT NULL
             );

             CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
                 ON sessions(updated_at DESC);



             CREATE TABLE IF NOT EXISTS session_images (
                 session_id TEXT NOT NULL,
                 name TEXT NOT NULL,
                 data BLOB NOT NULL,
                 seq_id INTEGER NOT NULL DEFAULT 0,
                 kind TEXT NOT NULL DEFAULT '',
                 mime TEXT NOT NULL DEFAULT '',
                 width INTEGER NOT NULL DEFAULT 0,
                 height INTEGER NOT NULL DEFAULT 0,
                 sha256 TEXT NOT NULL DEFAULT '',
                 external_path TEXT,
                 parent_id INTEGER,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, seq_id),
                 FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
             );

             CREATE INDEX IF NOT EXISTS idx_session_images_session_name
                 ON session_images(session_id, name);

             CREATE TABLE IF NOT EXISTS session_pinned_pages (
                 session_id TEXT NOT NULL,
                 id TEXT NOT NULL,
                 url TEXT NOT NULL,
                 title TEXT NOT NULL,
                 captured_kind TEXT NOT NULL,
                 content TEXT NOT NULL,
                 pinned_at TEXT NOT NULL,
                 position INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, id)
             );

             CREATE INDEX IF NOT EXISTS idx_session_pinned_pages_session_pos
                 ON session_pinned_pages(session_id, position ASC);

             CREATE TABLE IF NOT EXISTS session_files (
                 session_id TEXT NOT NULL,
                 seq_id INTEGER NOT NULL,
                 is_dir INTEGER NOT NULL DEFAULT 0,
                 path TEXT NOT NULL,
                 name TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL DEFAULT 0,
                 line_count INTEGER,
                 is_binary INTEGER NOT NULL DEFAULT 0,
                 inline_pinned INTEGER NOT NULL DEFAULT 0,
                 pinned_at TEXT NOT NULL DEFAULT '',
                 position INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, is_dir, seq_id)
             );

             CREATE INDEX IF NOT EXISTS idx_session_files_session_pos
                 ON session_files(session_id, position ASC);

             CREATE TABLE IF NOT EXISTS session_videos (
                 session_id TEXT NOT NULL,
                 seq_id INTEGER NOT NULL,
                 path TEXT NOT NULL,
                 name TEXT NOT NULL,
                 kind TEXT NOT NULL,
                 parent_id INTEGER,
                 last_frame_path TEXT,
                 width INTEGER,
                 height INTEGER,
                 fps REAL,
                 duration REAL,
                 frame_count INTEGER,
                 has_audio INTEGER,
                 is_vfr INTEGER NOT NULL DEFAULT 0,
                 sent INTEGER NOT NULL DEFAULT 0,
                 position INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, seq_id)
             );

             CREATE INDEX IF NOT EXISTS idx_session_videos_session_pos
                 ON session_videos(session_id, position ASC);

             CREATE TABLE IF NOT EXISTS session_audios (
                 session_id TEXT NOT NULL,
                 seq_id INTEGER NOT NULL,
                 path TEXT NOT NULL,
                 name TEXT NOT NULL,
                 kind TEXT NOT NULL,
                 parent_id INTEGER,
                 duration REAL,
                 sample_rate INTEGER,
                 channels INTEGER,
                 codec TEXT,
                 bit_rate INTEGER,
                 sent INTEGER NOT NULL DEFAULT 0,
                 position INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, seq_id)
             );

             CREATE INDEX IF NOT EXISTS idx_session_audios_session_pos
                 ON session_audios(session_id, position ASC);

             CREATE TABLE IF NOT EXISTS prompt_history (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 prompt TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );

             CREATE INDEX IF NOT EXISTS idx_prompt_history_id
                 ON prompt_history(id DESC);",
        )
        .context("Failed to initialize database schema")?;

        migrate_session_images_schema(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn new_id() -> String {
        Local::now().format("%Y%m%d_%H%M%S_%3f").to_string()
    }

    fn lock_conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save(
        &self,
        id: &str,
        custom_title: Option<&str>,
        model: &str,
        system_prompt: &str,
        num_ctx: u32,
        messages: &[ChatMessage],
        new_images: &[(String, Vec<u8>)],
        is_fork: bool,
        is_pinned: bool,
    ) -> Result<()> {
        if messages.is_empty() && new_images.is_empty() && custom_title.is_none() && !is_pinned {
            let conn = self.lock_conn();
            let _ = conn.execute(
                "DELETE FROM sessions WHERE id = ?1 AND message_count = 0",
                params![id],
            );
            return Ok(());
        }

        let clean_msgs: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                images: None,
                ..m.clone()
            })
            .collect();
        let title = effective_title(custom_title, &clean_msgs, is_fork);

        let updated_at = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let messages_json = serde_json::to_string(&clean_msgs)?;
        let msg_count = clean_msgs.len() as i64;
        let pinned_int = i64::from(is_pinned);

        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;

        tx.execute(
            "INSERT INTO sessions (id, title, model, updated_at, system_prompt, num_ctx, pinned, message_count, messages_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
                 title = excluded.title,
                 model = excluded.model,
                 updated_at = excluded.updated_at,
                 system_prompt = excluded.system_prompt,
                 num_ctx = excluded.num_ctx,
                 pinned = excluded.pinned,
                 message_count = excluded.message_count,
                 messages_json = excluded.messages_json",
            params![
                id,
                title,
                model,
                updated_at,
                system_prompt,
                num_ctx,
                pinned_int,
                msg_count,
                messages_json
            ],
        )?;

        for (name, bytes) in new_images {
            let existing_seq: Option<i64> = tx
                .query_row(
                    "SELECT seq_id FROM session_images
                     WHERE session_id = ?1 AND name = ?2
                     ORDER BY seq_id DESC LIMIT 1",
                    params![id, name],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(seq_id) = existing_seq {
                tx.execute(
                    "UPDATE session_images SET data = ?3
                     WHERE session_id = ?1 AND seq_id = ?2",
                    params![id, seq_id, bytes],
                )?;
            } else {
                let next_seq: i64 = tx.query_row(
                    "SELECT COALESCE(MAX(seq_id), 0) + 1 FROM session_images WHERE session_id = ?1",
                    params![id],
                    |r| r.get(0),
                )?;
                tx.execute(
                    "INSERT INTO session_images (session_id, seq_id, name, data)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![id, next_seq, name, bytes],
                )?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    pub fn toggle_pinned(&self, id: &str) -> Result<bool> {
        let conn = self.lock_conn();
        let current: i64 = conn
            .query_row(
                "SELECT pinned FROM sessions WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .with_context(|| format!("Session '{id}' not found in database"))?;
        let next = current == 0;
        conn.execute(
            "UPDATE sessions SET pinned = ?1 WHERE id = ?2",
            params![i64::from(next), id],
        )?;
        Ok(next)
    }

    pub fn set_pinned(&self, id: &str, pinned: bool) -> Result<bool> {
        let conn = self.lock_conn();
        let updated = conn.execute(
            "UPDATE sessions SET pinned = ?1 WHERE id = ?2",
            params![i64::from(pinned), id],
        )?;
        if updated == 0 {
            anyhow::bail!("Session '{id}' not found in database");
        }
        Ok(pinned)
    }

    pub fn rename(&self, id: &str, new_title: &str) -> Result<String> {
        let cleaned = strip_fork_prefix(new_title.trim()).trim();
        if cleaned.is_empty() {
            anyhow::bail!("Session title cannot be empty.");
        }
        let conn = self.lock_conn();
        let current_title: String = conn
            .query_row(
                "SELECT title FROM sessions WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .with_context(|| format!("Session '{id}' not found in database"))?;

        let base = truncate_str(cleaned, 50);
        let final_title = if current_title.starts_with(FORK_TITLE_PREFIX) {
            format!("{FORK_TITLE_PREFIX}{base}")
        } else {
            base
        };

        conn.execute(
            "UPDATE sessions SET title = ?1 WHERE id = ?2",
            params![final_title, id],
        )?;
        Ok(final_title)
    }

    pub fn list_filtered(&self, pinned_only: bool, limit: usize) -> Vec<SessionDetails> {
        let conn = self.lock_conn();
        let sql = if pinned_only {
            "SELECT id, title, model, updated_at, message_count, pinned
             FROM sessions WHERE pinned = 1
             ORDER BY updated_at DESC, id DESC LIMIT ?1"
        } else {
            "SELECT id, title, model, updated_at, message_count, pinned
             FROM sessions
             ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?1"
        };

        let Ok(mut stmt) = conn.prepare(sql) else {
            return Vec::new();
        };

        let limit_i64 = limit as i64;
        stmt.query_map(params![limit_i64], |row| {
            Ok(SessionDetails {
                id: row.get(0)?,
                title: row.get(1)?,
                model: row.get(2)?,
                updated_at: row.get(3)?,
                messages: row.get::<_, i64>(4)?.max(0) as usize,
                pinned: row.get::<_, i64>(5).unwrap_or(0) != 0,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn search(
        &self,
        query: &str,
        is_regex: bool,
        pinned_only: bool,
        limit: usize,
    ) -> Result<Vec<SessionSearchHit>> {
        const MAX_SNIPPETS_PER_SESSION: usize = 3;

        let re = if is_regex {
            Some(regex::Regex::new(query).with_context(|| format!("Invalid regex: '{query}'"))?)
        } else {
            None
        };
        let query_lower = query.to_ascii_lowercase();

        let matches_text = |text: &str| -> Option<usize> {
            if let Some(ref r) = re {
                r.find(text).map(|m| m.start())
            } else {
                text.to_ascii_lowercase().find(&query_lower)
            }
        };

        let conn = self.lock_conn();
        let sql = if pinned_only {
            "SELECT id, title, model, updated_at, message_count, pinned, messages_json
             FROM sessions WHERE pinned = 1
             ORDER BY updated_at DESC, id DESC"
        } else {
            "SELECT id, title, model, updated_at, message_count, pinned, messages_json
             FROM sessions
             ORDER BY pinned DESC, updated_at DESC, id DESC"
        };

        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    SessionDetails {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        model: row.get(2)?,
                        updated_at: row.get(3)?,
                        messages: row.get::<_, i64>(4)?.max(0) as usize,
                        pinned: row.get::<_, i64>(5).unwrap_or(0) != 0,
                    },
                    row.get::<_, String>(6)?,
                ))
            })?
            .flatten()
            .collect::<Vec<_>>();

        let mut hits = Vec::new();
        for (details, messages_json) in rows {
            if hits.len() >= limit {
                break;
            }
            let title_matched = matches_text(&details.title).is_some();
            let mut snippets = Vec::new();

            if let Ok(msgs) = serde_json::from_str::<Vec<ChatMessage>>(&messages_json) {
                for (idx, msg) in msgs.iter().enumerate() {
                    if msg.role == "error" || msg.content.trim().is_empty() {
                        continue;
                    }
                    if let Some(byte_pos) = matches_text(&msg.content) {
                        let start = msg.content.floor_char_boundary(byte_pos.saturating_sub(60));
                        let end = msg
                            .content
                            .ceil_char_boundary((byte_pos + 120).min(msg.content.len()));
                        let raw_excerpt = msg.content[start..end].replace('\n', " ");
                        let prefix = if start > 0 { "..." } else { "" };
                        let suffix = if end < msg.content.len() { "..." } else { "" };
                        snippets.push(SessionMatchSnippet {
                            message_index: idx + 1,
                            role: msg.role.clone(),
                            excerpt: format!("{prefix}{}{suffix}", raw_excerpt.trim()),
                        });
                        if snippets.len() >= MAX_SNIPPETS_PER_SESSION {
                            break;
                        }
                    }
                }
            }

            if title_matched || !snippets.is_empty() {
                hits.push(SessionSearchHit {
                    session: details,
                    title_matched,
                    snippets,
                });
            }
        }

        Ok(hits)
    }

    pub fn stats(&self) -> Result<SessionStats> {
        let conn = self.lock_conn();
        let (total_sessions, pinned_sessions, total_messages): (i64, i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(pinned), 0), COALESCE(SUM(message_count), 0) FROM sessions",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;

        let mut stmt = conn.prepare(
            "SELECT model, COUNT(*) FROM sessions GROUP BY model ORDER BY COUNT(*) DESC, model ASC",
        )?;
        let models: Vec<(String, usize)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?.max(0) as usize,
                ))
            })?
            .flatten()
            .collect();

        Ok(SessionStats {
            total_sessions: total_sessions.max(0) as usize,
            pinned_sessions: pinned_sessions.max(0) as usize,
            total_messages: total_messages.max(0) as usize,
            models,
        })
    }

    pub fn list(&self) -> Vec<SessionSummary> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, title, message_count, pinned
             FROM sessions
             ORDER BY updated_at DESC, id DESC",
        ) else {
            return Vec::new();
        };

        stmt.query_map([], |row| {
            Ok(SessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                messages: row.get::<_, i64>(2)?.max(0) as usize,
                pinned: row.get::<_, i64>(3).unwrap_or(0) != 0,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn load(&self, id: &str) -> Result<SessionData> {
        let conn = self.lock_conn();
        let (mut session, messages_json) = conn
            .query_row(
                "SELECT title, model, updated_at, system_prompt, num_ctx, pinned, messages_json
                 FROM sessions
                 WHERE id = ?1",
                params![id],
                |row| {
                    Ok((
                        SessionData {
                            id: id.to_string(),
                            title: row.get(0)?,
                            model: row.get(1)?,
                            updated_at: row.get(2)?,
                            system_prompt: row.get(3)?,
                            num_ctx: row.get(4)?,
                            pinned: row.get::<_, i64>(5).unwrap_or(0) != 0,
                            messages: Vec::new(),
                        },
                        row.get::<_, String>(6)?,
                    ))
                },
            )
            .with_context(|| format!("Session '{id}' not found in database"))?;

        session.messages = serde_json::from_str(&messages_json)
            .with_context(|| format!("Failed to parse messages JSON for session '{id}'"))?;
        Ok(session)
    }

    pub fn load_images(&self, session_id: &str, names: &[String]) -> Vec<(String, Vec<u8>)> {
        if names.is_empty() {
            return Vec::new();
        }
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT data, external_path FROM session_images
             WHERE session_id = ?1 AND name = ?2
             ORDER BY seq_id DESC LIMIT 1",
        ) else {
            return Vec::new();
        };

        names
            .iter()
            .filter_map(|name| {
                let row: Option<(Vec<u8>, Option<String>)> = stmt
                    .query_row(params![session_id, name], |r| Ok((r.get(0)?, r.get(1)?)))
                    .optional()
                    .ok()
                    .flatten();
                let (data, external_path) = row?;
                if !data.is_empty() {
                    return Some((name.clone(), data));
                }
                let ext = external_path?;
                std::fs::read(ext).ok().map(|bytes| (name.clone(), bytes))
            })
            .collect()
    }

    /// Load raw bytes for a single persisted session image by its exact 1-based
    /// `seq_id`, reading inline SQLite BLOB bytes or falling back to
    /// `external_path` on disk.
    pub fn load_image_by_id(&self, session_id: &str, seq_id: u64) -> Option<Vec<u8>> {
        let conn = self.lock_conn();
        let row: Option<(Vec<u8>, Option<String>)> = conn
            .query_row(
                "SELECT data, external_path FROM session_images
                 WHERE session_id = ?1 AND seq_id = ?2",
                params![session_id, seq_id as i64],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()
            .flatten();
        let (data, external_path) = row?;
        if !data.is_empty() {
            return Some(data);
        }
        let ext = external_path?;
        std::fs::read(ext).ok()
    }

    /// Delete a single image entry by `(session_id, seq_id)` from
    /// `session_images`.
    pub fn delete_image_by_id(&self, session_id: &str, seq_id: u64) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "DELETE FROM session_images WHERE session_id = ?1 AND seq_id = ?2",
            params![session_id, seq_id as i64],
        )?;
        Ok(())
    }

    pub fn load_images_base64(&self, session_id: &str, names: &[String]) -> Vec<String> {
        self.load_images(session_id, names)
            .into_iter()
            .map(|(_, bytes)| ImageStaging::encode_bytes(&bytes))
            .collect()
    }

    /// Persist [`SessionImageRegistry`](crate::attachments::SessionImageRegistry)
    /// metadata for `session_id` without inserting new inline BLOBs.
    pub fn upsert_image_registry(
        &self,
        session_id: &str,
        entries: &[PersistedImageMeta],
    ) -> Result<()> {
        self.upsert_image_registry_with_blobs(session_id, entries, &HashMap::new())
    }

    /// Atomically persist [`SessionImageRegistry`](crate::attachments::SessionImageRegistry)
    /// metadata and any newly-sent inline BLOBs keyed by exact `seq_id`.
    ///
    /// - External-path entries (`Generated`, `Edited`, `VideoFrame`) are
    ///   inserted/updated with an empty inline BLOB so multi-MB tool outputs
    ///   are not duplicated into SQLite.
    /// - Inline entries with a blob in `blobs_by_id` are upserted with both
    ///   their BLOB and full metadata in one shot (never wiping metadata).
    /// - Inline entries without a blob update metadata on already-persisted
    ///   rows (leaving unsent attachments out of SQLite until sent).
    pub fn upsert_image_registry_with_blobs(
        &self,
        session_id: &str,
        entries: &[PersistedImageMeta],
        blobs_by_id: &HashMap<u64, Vec<u8>>,
    ) -> Result<()> {
        if entries.is_empty() && blobs_by_id.is_empty() {
            return Ok(());
        }
        let mut conn = self.lock_conn();
        let session_exists: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            != 0;
        if !session_exists {
            return Ok(());
        }

        let tx = conn.transaction()?;
        for entry in entries {
            let seq_id = entry.seq_id as i64;
            let width = i64::from(entry.width);
            let height = i64::from(entry.height);
            let parent_id = entry.parent_id.map(|p| p as i64);
            let pinned_int = i64::from(entry.pinned);
            if let Some(ext_path) = entry.external_path.as_ref() {
                let ext_str = ext_path.to_string_lossy();
                tx.execute(
                    "INSERT INTO session_images
                        (session_id, seq_id, name, data, kind, mime, width, height, sha256, external_path, parent_id, pinned)
                     VALUES (?1, ?2, ?3, X'', ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                     ON CONFLICT(session_id, seq_id) DO UPDATE SET
                        name = excluded.name,
                        kind = excluded.kind,
                        mime = excluded.mime,
                        width = excluded.width,
                        height = excluded.height,
                        sha256 = excluded.sha256,
                        external_path = excluded.external_path,
                        parent_id = excluded.parent_id,
                        pinned = excluded.pinned",
                    params![
                        session_id,
                        seq_id,
                        entry.name,
                        entry.kind.as_str(),
                        entry.mime,
                        width,
                        height,
                        entry.sha256,
                        ext_str.as_ref(),
                        parent_id,
                        pinned_int
                    ],
                )?;
            } else if let Some(bytes) = blobs_by_id.get(&entry.seq_id) {
                tx.execute(
                    "INSERT INTO session_images
                        (session_id, seq_id, name, data, kind, mime, width, height, sha256, external_path, parent_id, pinned)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, NULL, ?10, ?11)
                     ON CONFLICT(session_id, seq_id) DO UPDATE SET
                        name = excluded.name,
                        data = excluded.data,
                        kind = excluded.kind,
                        mime = excluded.mime,
                        width = excluded.width,
                        height = excluded.height,
                        sha256 = excluded.sha256,
                        external_path = NULL,
                        parent_id = excluded.parent_id,
                        pinned = excluded.pinned",
                    params![
                        session_id,
                        seq_id,
                        entry.name,
                        bytes,
                        entry.kind.as_str(),
                        entry.mime,
                        width,
                        height,
                        entry.sha256,
                        parent_id,
                        pinned_int
                    ],
                )?;
            } else {
                let updated = tx.execute(
                    "UPDATE session_images
                     SET name = ?3,
                         kind = ?4,
                         mime = ?5,
                         width = ?6,
                         height = ?7,
                         sha256 = ?8,
                         parent_id = ?9,
                         pinned = ?10
                     WHERE session_id = ?1 AND seq_id = ?2",
                    params![
                        session_id,
                        seq_id,
                        entry.name,
                        entry.kind.as_str(),
                        entry.mime,
                        width,
                        height,
                        entry.sha256,
                        parent_id,
                        pinned_int
                    ],
                )?;
                if updated == 0 {
                    // Fallback for legacy callers that inserted a blob by name
                    // via `save()` before metadata existed.
                    let _ = tx.execute(
                        "UPDATE session_images
                         SET seq_id = ?3,
                             kind = ?4,
                             mime = ?5,
                             width = ?6,
                             height = ?7,
                             sha256 = ?8,
                             parent_id = ?9,
                             pinned = ?10
                         WHERE session_id = ?1 AND name = ?2",
                        params![
                            session_id,
                            entry.name,
                            seq_id,
                            entry.kind.as_str(),
                            entry.mime,
                            width,
                            height,
                            entry.sha256,
                            parent_id,
                            pinned_int
                        ],
                    );
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Load all persisted image rows (inline blobs + external outputs +
    /// metadata) for `session_id` in deterministic `seq_id` order.
    pub fn load_image_registry(&self, session_id: &str) -> Vec<PersistedImageRecord> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id, pinned
             FROM session_images
             WHERE session_id = ?1
             ORDER BY CASE WHEN seq_id > 0 THEN 0 ELSE 1 END, seq_id ASC, rowid ASC",
        ) else {
            return Vec::new();
        };

        stmt.query_map(params![session_id], |row| {
            let seq_raw: i64 = row.get(2)?;
            let width_raw: i64 = row.get(5)?;
            let height_raw: i64 = row.get(6)?;
            let parent_raw: Option<i64> = row.get(9)?;
            let pinned_raw: i64 = row.get(10)?;
            Ok(PersistedImageRecord {
                name: row.get(0)?,
                data: row.get(1)?,
                seq_id: u64::try_from(seq_raw).unwrap_or(0),
                kind: row.get(3)?,
                mime: row.get(4)?,
                width: u32::try_from(width_raw).unwrap_or(0),
                height: u32::try_from(height_raw).unwrap_or(0),
                sha256: row.get(7)?,
                external_path: row.get(8)?,
                parent_id: parent_raw.and_then(|v| u64::try_from(v).ok()),
                pinned: pinned_raw != 0,
            })
        })
        .ok()
        .map(|rows| rows.flatten().collect())
        .unwrap_or_default()
    }

    /// Copy all `session_images` rows (inline blobs + registry metadata) from
    /// `from_session_id` into `to_session_id`.
    pub fn clone_image_registry(&self, from_session_id: &str, to_session_id: &str) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "INSERT OR REPLACE INTO session_images
                (session_id, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id, pinned)
             SELECT ?2, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id, pinned
             FROM session_images
             WHERE session_id = ?1",
            params![from_session_id, to_session_id],
        )?;
        Ok(())
    }

    pub fn set_image_pinned(&self, session_id: &str, seq_id: u64, pinned: bool) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "UPDATE session_images SET pinned = ?3 WHERE session_id = ?1 AND seq_id = ?2",
            params![session_id, seq_id as i64, i64::from(pinned)],
        )?;
        Ok(())
    }

    pub fn load_pinned_pages(&self, session_id: &str) -> Vec<PinnedPage> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, url, title, captured_kind, content, pinned_at
             FROM session_pinned_pages
             WHERE session_id = ?1
             ORDER BY position ASC, id ASC",
        ) else {
            return Vec::new();
        };

        stmt.query_map(params![session_id], |row| {
            Ok(PinnedPage {
                id: row.get(0)?,
                url: row.get(1)?,
                title: row.get(2)?,
                captured_kind: row.get(3)?,
                content: row.get(4)?,
                pinned_at: row.get(5)?,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .collect()
    }

    pub fn save_pinned_pages(&self, session_id: &str, pages: &[PinnedPage]) -> Result<()> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM session_pinned_pages WHERE session_id = ?1",
            params![session_id],
        )?;
        for (pos, page) in pages.iter().enumerate() {
            tx.execute(
                "INSERT INTO session_pinned_pages
                 (session_id, id, url, title, captured_kind, content, pinned_at, position)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    session_id,
                    page.id,
                    page.url,
                    page.title,
                    page.captured_kind,
                    page.content,
                    page.pinned_at,
                    pos as i64
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn clone_pinned_pages(&self, from_id: &str, to_id: &str) -> Result<()> {
        let pages = self.load_pinned_pages(from_id);
        self.save_pinned_pages(to_id, &pages)
    }

    pub fn load_session_files(&self, session_id: &str) -> Vec<FileAttachment> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT seq_id, is_dir, path, name, size_bytes, line_count, is_binary, inline_pinned, pinned_at
             FROM session_files
             WHERE session_id = ?1
             ORDER BY position ASC, seq_id ASC",
        ) else {
            return Vec::new();
        };

        stmt.query_map(params![session_id], |row| {
            let seq_raw: i64 = row.get(0)?;
            let is_dir_raw: i64 = row.get(1)?;
            let path_str: String = row.get(2)?;
            let size_raw: i64 = row.get(4)?;
            let lines_raw: Option<i64> = row.get(5)?;
            let bin_raw: i64 = row.get(6)?;
            let inline_raw: i64 = row.get(7)?;
            Ok(FileAttachment {
                id: u64::try_from(seq_raw).unwrap_or(1),
                is_dir: is_dir_raw != 0,
                path: PathBuf::from(path_str),
                name: row.get(3)?,
                size_bytes: u64::try_from(size_raw).unwrap_or(0),
                line_count: lines_raw.and_then(|v| u64::try_from(v).ok()),
                is_binary: bin_raw != 0,
                inline_pinned: inline_raw != 0,
                pinned_at: row.get(8)?,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            if e.is_dir {
                e.path.is_dir()
            } else {
                e.path.is_file()
            }
        })
        .collect()
    }

    pub fn save_session_files(&self, session_id: &str, files: &[FileAttachment]) -> Result<()> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM session_files WHERE session_id = ?1",
            params![session_id],
        )?;
        for (pos, entry) in files.iter().enumerate() {
            let path_str = entry.path.to_string_lossy();
            tx.execute(
                "INSERT INTO session_files
                 (session_id, seq_id, is_dir, path, name, size_bytes, line_count, is_binary, inline_pinned, pinned_at, position)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    session_id,
                    entry.id as i64,
                    i64::from(entry.is_dir),
                    path_str.as_ref(),
                    entry.name,
                    entry.size_bytes as i64,
                    entry.line_count.map(|n| n as i64),
                    i64::from(entry.is_binary),
                    i64::from(entry.inline_pinned),
                    entry.pinned_at,
                    pos as i64
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn clone_session_files(&self, from_id: &str, to_id: &str) -> Result<()> {
        let files = self.load_session_files(from_id);
        self.save_session_files(to_id, &files)
    }

    pub fn load_session_videos(&self, session_id: &str) -> Vec<VideoAttachment> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT seq_id, path, name, kind, parent_id, last_frame_path, width, height, fps, duration, frame_count, has_audio, is_vfr, sent
             FROM session_videos
             WHERE session_id = ?1
             ORDER BY position ASC, seq_id ASC",
        ) else {
            return Vec::new();
        };

        stmt.query_map(params![session_id], |row| {
            let seq_raw: i64 = row.get(0)?;
            let path_str: String = row.get(1)?;
            let kind_str: String = row.get(3)?;
            let parent_raw: Option<i64> = row.get(4)?;
            let last_frame_raw: Option<String> = row.get(5)?;
            let width_raw: Option<i64> = row.get(6)?;
            let height_raw: Option<i64> = row.get(7)?;
            let fps: Option<f64> = row.get(8)?;
            let duration: Option<f64> = row.get(9)?;
            let frame_count_raw: Option<i64> = row.get(10)?;
            let has_audio_raw: Option<i64> = row.get(11)?;
            let is_vfr_raw: i64 = row.get(12)?;
            let sent_raw: i64 = row.get(13)?;

            let kind = match kind_str.as_str() {
                "edited" => VideoKind::Edited,
                "generated" => VideoKind::Generated,
                _ => VideoKind::Attached,
            };
            Ok(VideoAttachment {
                id: u64::try_from(seq_raw).unwrap_or(1),
                path: PathBuf::from(path_str),
                name: row.get(2)?,
                kind,
                parent_id: parent_raw.and_then(|v| u64::try_from(v).ok()),
                last_frame_path: last_frame_raw.map(PathBuf::from),
                meta: VideoMetadata {
                    width: width_raw.and_then(|v| u32::try_from(v).ok()),
                    height: height_raw.and_then(|v| u32::try_from(v).ok()),
                    fps,
                    duration,
                    frame_count: frame_count_raw.and_then(|v| u64::try_from(v).ok()),
                    has_audio: has_audio_raw.map(|v| v != 0),
                    is_vfr: is_vfr_raw != 0,
                },
                queued_for_prompt: false,
                sent: sent_raw != 0,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .filter(|v| {
            (!v.path.as_os_str().is_empty() && v.path.is_file())
                || v.last_frame_path.as_ref().is_some_and(|p| p.is_file())
        })
        .collect()
    }

    pub fn save_session_videos(&self, session_id: &str, videos: &[VideoAttachment]) -> Result<()> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM session_videos WHERE session_id = ?1",
            params![session_id],
        )?;
        for (pos, v) in videos.iter().enumerate() {
            let path_str = v.path.to_string_lossy();
            let last_frame = v
                .last_frame_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            tx.execute(
                "INSERT INTO session_videos
                 (session_id, seq_id, path, name, kind, parent_id, last_frame_path, width, height, fps, duration, frame_count, has_audio, is_vfr, sent, position)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
                params![
                    session_id,
                    v.id as i64,
                    path_str.as_ref(),
                    v.name,
                    v.kind.as_str(),
                    v.parent_id.map(|p| p as i64),
                    last_frame,
                    v.meta.width.map(i64::from),
                    v.meta.height.map(i64::from),
                    v.meta.fps,
                    v.meta.duration,
                    v.meta.frame_count.map(|n| n as i64),
                    v.meta.has_audio.map(i64::from),
                    i64::from(v.meta.is_vfr),
                    i64::from(v.sent),
                    pos as i64
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn clone_session_videos(&self, from_id: &str, to_id: &str) -> Result<()> {
        let videos = self.load_session_videos(from_id);
        self.save_session_videos(to_id, &videos)
    }

    pub fn load_session_audios(&self, session_id: &str) -> Vec<AudioAttachment> {
        let conn = self.lock_conn();
        let Ok(mut stmt) = conn.prepare(
            "SELECT seq_id, path, name, kind, parent_id, duration, sample_rate, channels, codec, bit_rate, sent
             FROM session_audios
             WHERE session_id = ?1
             ORDER BY position ASC, seq_id ASC",
        ) else {
            return Vec::new();
        };

        stmt.query_map(params![session_id], |row| {
            let seq_raw: i64 = row.get(0)?;
            let path_str: String = row.get(1)?;
            let kind_str: String = row.get(3)?;
            let parent_raw: Option<i64> = row.get(4)?;
            let duration: Option<f64> = row.get(5)?;
            let sr_raw: Option<i64> = row.get(6)?;
            let ch_raw: Option<i64> = row.get(7)?;
            let codec: Option<String> = row.get(8)?;
            let br_raw: Option<i64> = row.get(9)?;
            let sent_raw: i64 = row.get(10)?;

            let kind = match kind_str.as_str() {
                "edited" => AudioKind::Edited,
                "generated" => AudioKind::Generated,
                _ => AudioKind::Attached,
            };
            Ok(AudioAttachment {
                id: u64::try_from(seq_raw).unwrap_or(1),
                path: PathBuf::from(path_str),
                name: row.get(2)?,
                kind,
                parent_id: parent_raw.and_then(|v| u64::try_from(v).ok()),
                meta: AudioMetadata {
                    duration,
                    sample_rate: sr_raw.and_then(|v| u32::try_from(v).ok()),
                    channels: ch_raw.and_then(|v| u32::try_from(v).ok()),
                    codec,
                    bit_rate: br_raw.and_then(|v| u64::try_from(v).ok()),
                },
                queued_for_prompt: false,
                sent: sent_raw != 0,
            })
        })
        .into_iter()
        .flatten()
        .flatten()
        .filter(|a| !a.path.as_os_str().is_empty() && a.path.is_file())
        .collect()
    }

    pub fn save_session_audios(&self, session_id: &str, audios: &[AudioAttachment]) -> Result<()> {
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM session_audios WHERE session_id = ?1",
            params![session_id],
        )?;
        for (pos, a) in audios.iter().enumerate() {
            let path_str = a.path.to_string_lossy();
            tx.execute(
                "INSERT INTO session_audios
                 (session_id, seq_id, path, name, kind, parent_id, duration, sample_rate, channels, codec, bit_rate, sent, position)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    session_id,
                    a.id as i64,
                    path_str.as_ref(),
                    a.name,
                    a.kind.as_str(),
                    a.parent_id.map(|p| p as i64),
                    a.meta.duration,
                    a.meta.sample_rate.map(i64::from),
                    a.meta.channels.map(i64::from),
                    a.meta.codec,
                    a.meta.bit_rate.map(|n| n as i64),
                    i64::from(a.sent),
                    pos as i64
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn clone_session_audios(&self, from_id: &str, to_id: &str) -> Result<()> {
        let audios = self.load_session_audios(from_id);
        self.save_session_audios(to_id, &audios)
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "DELETE FROM session_pinned_pages WHERE session_id = ?1",
            params![id],
        )?;
        conn.execute(
            "DELETE FROM session_files WHERE session_id = ?1",
            params![id],
        )?;
        conn.execute(
            "DELETE FROM session_videos WHERE session_id = ?1",
            params![id],
        )?;
        conn.execute(
            "DELETE FROM session_audios WHERE session_id = ?1",
            params![id],
        )?;
        conn.execute("DELETE FROM sessions WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Loads up to `limit` entries from the shared cross-session prompt history,
    /// returned in oldest → newest order so the last element is the most recent.
    pub fn load_prompt_history(&self, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        let conn = self.lock_conn();
        let Ok(mut stmt) =
            conn.prepare("SELECT prompt FROM prompt_history ORDER BY id DESC LIMIT ?1")
        else {
            return Vec::new();
        };

        let limit_i64 = limit.min(i64::MAX as usize) as i64;
        let mut prompts: Vec<String> = stmt
            .query_map(params![limit_i64], |row| row.get(0))
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        prompts.reverse();
        prompts
    }

    /// Records a prompt in the shared cross-session prompt history using
    /// move-to-end deduplication and trims older rows beyond `max_entries`.
    pub fn record_prompt(&self, prompt: &str, max_entries: usize) -> Result<()> {
        if max_entries == 0 || prompt.trim().is_empty() {
            return Ok(());
        }

        let created_at = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let max_entries_i64 = max_entries.min(i64::MAX as usize) as i64;
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;

        tx.execute(
            "DELETE FROM prompt_history WHERE prompt = ?1",
            params![prompt],
        )?;
        tx.execute(
            "INSERT INTO prompt_history (prompt, created_at) VALUES (?1, ?2)",
            params![prompt, created_at],
        )?;
        tx.execute(
            "DELETE FROM prompt_history
             WHERE id NOT IN (
                 SELECT id FROM prompt_history ORDER BY id DESC LIMIT ?1
             )",
            params![max_entries_i64],
        )?;

        tx.commit()?;
        Ok(())
    }
}

/// Idempotently upgrades existing `session_images` tables:
/// 1. Adds missing image registry metadata columns (`seq_id`, `kind`, `mime`,
///    `width`, `height`, `sha256`, `external_path`, `parent_id`).
/// 2. Migrates legacy `PRIMARY KEY (session_id, name)` tables to
///    `PRIMARY KEY (session_id, seq_id)` (assigning deterministic sequential
///    `seq_id`s to any `seq_id <= 0` rows per session) so distinct external
///    images sharing a basename never overwrite each other.
fn migrate_session_images_schema(conn: &Connection) -> Result<()> {
    let mut existing = HashSet::new();
    let mut name_is_pk = false;
    {
        let mut stmt = conn.prepare("PRAGMA table_info(session_images)")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(1)?, row.get::<_, i64>(5)?))
        })?;
        for (col, pk) in rows.flatten() {
            if col == "name" && pk > 0 {
                name_is_pk = true;
            }
            existing.insert(col);
        }
    }

    const MIGRATIONS: &[(&str, &str)] = &[
        (
            "seq_id",
            "ALTER TABLE session_images ADD COLUMN seq_id INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "kind",
            "ALTER TABLE session_images ADD COLUMN kind TEXT NOT NULL DEFAULT ''",
        ),
        (
            "mime",
            "ALTER TABLE session_images ADD COLUMN mime TEXT NOT NULL DEFAULT ''",
        ),
        (
            "width",
            "ALTER TABLE session_images ADD COLUMN width INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "height",
            "ALTER TABLE session_images ADD COLUMN height INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "sha256",
            "ALTER TABLE session_images ADD COLUMN sha256 TEXT NOT NULL DEFAULT ''",
        ),
        (
            "external_path",
            "ALTER TABLE session_images ADD COLUMN external_path TEXT",
        ),
        (
            "parent_id",
            "ALTER TABLE session_images ADD COLUMN parent_id INTEGER",
        ),
        (
            "pinned",
            "ALTER TABLE session_images ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
        ),
    ];

    for &(col, sql) in MIGRATIONS {
        if !existing.contains(col) {
            conn.execute(sql, [])
                .with_context(|| format!("Failed migrating session_images column '{col}'"))?;
        }
    }

    if name_is_pk {
        conn.execute_batch(
            "BEGIN IMMEDIATE;
             CREATE TABLE session_images_v2 (
                 session_id TEXT NOT NULL,
                 name TEXT NOT NULL,
                 data BLOB NOT NULL,
                 seq_id INTEGER NOT NULL DEFAULT 0,
                 kind TEXT NOT NULL DEFAULT '',
                 mime TEXT NOT NULL DEFAULT '',
                 width INTEGER NOT NULL DEFAULT 0,
                 height INTEGER NOT NULL DEFAULT 0,
                 sha256 TEXT NOT NULL DEFAULT '',
                 external_path TEXT,
                 parent_id INTEGER,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (session_id, seq_id),
                 FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
             );",
        )
        .context("Failed starting session_images PK migration")?;

        let migrate_rows = (|| -> Result<()> {
            let mut select = conn.prepare(
                "SELECT session_id, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id, pinned
                 FROM session_images
                 ORDER BY session_id ASC, CASE WHEN seq_id > 0 THEN 0 ELSE 1 END, seq_id ASC, rowid ASC",
            )?;
            let mut insert = conn.prepare(
                "INSERT INTO session_images_v2
                    (session_id, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id, pinned)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            )?;

            let mut used_ids: HashMap<String, HashSet<i64>> = HashMap::new();
            let mut next_id_for: HashMap<String, i64> = HashMap::new();

            let rows = select.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, i64>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, Option<String>>(9)?,
                    r.get::<_, Option<i64>>(10)?,
                    r.get::<_, i64>(11)?,
                ))
            })?;

            for row in rows {
                let (sid, name, data, raw_seq, kind, mime, w, h, sha, ext, parent, pinned) = row?;
                let used = used_ids.entry(sid.clone()).or_default();
                let next = next_id_for.entry(sid.clone()).or_insert(1);
                let seq = if raw_seq > 0 && !used.contains(&raw_seq) {
                    if raw_seq >= *next {
                        *next = raw_seq + 1;
                    }
                    raw_seq
                } else {
                    while used.contains(next) {
                        *next += 1;
                    }
                    let assigned = *next;
                    *next += 1;
                    assigned
                };
                used.insert(seq);
                insert.execute(params![
                    sid, name, data, seq, kind, mime, w, h, sha, ext, parent, pinned
                ])?;
            }
            Ok(())
        })();

        if let Err(err) = migrate_rows {
            let _ = conn.execute_batch("ROLLBACK;");
            return Err(err).context("Failed copying rows during session_images PK migration");
        }

        conn.execute_batch(
            "DROP TABLE session_images;
             ALTER TABLE session_images_v2 RENAME TO session_images;
             CREATE INDEX IF NOT EXISTS idx_session_images_session_name
                 ON session_images(session_id, name);
             COMMIT;",
        )
        .context("Failed finalizing session_images PK migration")?;
    } else {
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_images_session_name
                 ON session_images(session_id, name)",
            [],
        )
        .context("Failed ensuring session_images name index")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_manager() -> Result<(tempfile::TempDir, SessionManager)> {
        let tmp = tempfile::tempdir()?;
        let mgr = SessionManager::new(&tmp.path().to_string_lossy())?;
        Ok((tmp, mgr))
    }

    #[test]
    fn prompt_history_orders_oldest_to_newest_and_moves_duplicates_to_end() -> Result<()> {
        let (_tmp, mgr) = temp_manager()?;

        mgr.record_prompt("", 10)?;
        mgr.record_prompt("   \n\t ", 10)?;
        mgr.record_prompt("first", 10)?;
        mgr.record_prompt("second", 10)?;
        mgr.record_prompt("third", 10)?;
        mgr.record_prompt("first", 10)?;

        assert_eq!(
            mgr.load_prompt_history(10),
            vec!["second", "third", "first"]
        );
        assert_eq!(mgr.load_prompt_history(2), vec!["third", "first"]);
        Ok(())
    }

    #[test]
    fn prompt_history_respects_max_entries_and_zero_cap() -> Result<()> {
        let (_tmp, mgr) = temp_manager()?;

        for i in 1..=5 {
            mgr.record_prompt(&format!("prompt-{i}"), 3)?;
        }
        assert_eq!(
            mgr.load_prompt_history(10),
            vec!["prompt-3", "prompt-4", "prompt-5"]
        );

        // Zero cap disables persistence and returns empty history.
        mgr.record_prompt("ignored", 0)?;
        assert_eq!(
            mgr.load_prompt_history(10),
            vec!["prompt-3", "prompt-4", "prompt-5"]
        );
        assert!(mgr.load_prompt_history(0).is_empty());
        Ok(())
    }

    #[test]
    fn image_registry_persists_inline_and_external_metadata_and_clones() -> Result<()> {
        let (tmp, mgr) = temp_manager()?;
        let ext_file = tmp.path().join("Krea2_00001_.png");
        std::fs::write(&ext_file, b"\x89PNG\r\n\x1a\nfake")?;

        let msg = ChatMessage {
            image_names: Some(vec!["paste_0001.png".into()]),
            ..ChatMessage::new("user", "edit this")
        };
        mgr.save(
            "sess-1",
            None,
            "qwen3.8:27b",
            "",
            32_768,
            &[msg],
            &[("paste_0001.png".into(), b"inline-bytes".to_vec())],
            false,
            false,
        )?;

        mgr.upsert_image_registry(
            "sess-1",
            &[
                PersistedImageMeta {
                    seq_id: 1,
                    name: "paste_0001.png".into(),
                    kind: crate::attachments::ImageKind::Paste,
                    mime: "image/png".into(),
                    width: 640,
                    height: 480,
                    sha256: "hash1".into(),
                    external_path: None,
                    parent_id: None,
                    pinned: false,
                },
                PersistedImageMeta {
                    seq_id: 2,
                    name: "Krea2_00001_.png".into(),
                    kind: crate::attachments::ImageKind::Generated,
                    mime: "image/png".into(),
                    width: 1024,
                    height: 1024,
                    sha256: "hash2".into(),
                    external_path: Some(ext_file.clone()),
                    parent_id: Some(1),
                    pinned: false,
                },
            ],
        )?;

        let records = mgr.load_image_registry("sess-1");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].seq_id, 1);
        assert_eq!(records[0].kind, "paste");
        assert_eq!(records[0].data, b"inline-bytes");
        assert_eq!(records[0].width, 640);
        assert_eq!(records[1].seq_id, 2);
        assert_eq!(records[1].kind, "generated");
        assert!(records[1].data.is_empty());
        assert_eq!(
            records[1].external_path.as_deref(),
            Some(ext_file.to_string_lossy().as_ref())
        );
        assert_eq!(records[1].parent_id, Some(1));

        // Clone into a second session and verify full preservation.
        mgr.save(
            "sess-2",
            None,
            "qwen3.8:27b",
            "",
            32_768,
            &[ChatMessage::new("user", "forked")],
            &[],
            true,
            false,
        )?;
        mgr.clone_image_registry("sess-1", "sess-2")?;
        let cloned = mgr.load_image_registry("sess-2");
        assert_eq!(cloned.len(), 2);
        assert_eq!(cloned[1].parent_id, Some(1));
        assert_eq!(cloned[1].sha256, "hash2");
        Ok(())
    }

    #[test]
    fn migrate_session_images_schema_upgrades_legacy_table_idempotently() -> Result<()> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY);
             INSERT INTO sessions (id) VALUES ('old');
             CREATE TABLE session_images (
                 session_id TEXT NOT NULL,
                 name TEXT NOT NULL,
                 data BLOB NOT NULL,
                 PRIMARY KEY (session_id, name)
             );
             INSERT INTO session_images (session_id, name, data) VALUES ('old', 'paste_1.png', X'89504E47');",
        )?;

        migrate_session_images_schema(&conn)?;
        // Second call must be a clean no-op.
        migrate_session_images_schema(&conn)?;

        let (seq_id, kind, ext): (i64, String, Option<String>) = conn.query_row(
            "SELECT seq_id, kind, external_path FROM session_images WHERE session_id = 'old' AND name = 'paste_1.png'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        assert_eq!(seq_id, 1);
        assert_eq!(kind, "");
        assert_eq!(ext, None);
        Ok(())
    }

    #[test]
    fn session_images_pk_by_seq_id_preserves_colliding_filenames_and_deletes_by_id() -> Result<()> {
        let (tmp, mgr) = temp_manager()?;
        let dir_a = tmp.path().join("dir_a");
        let dir_b = tmp.path().join("dir_b");
        std::fs::create_dir_all(&dir_a)?;
        std::fs::create_dir_all(&dir_b)?;
        let file_a = dir_a.join("out.png");
        let file_b = dir_b.join("out.png");
        std::fs::write(&file_a, b"bytes-from-dir-a")?;
        std::fs::write(&file_b, b"bytes-from-dir-b")?;

        mgr.save(
            "sess-collide",
            None,
            "qwen3.8:27b",
            "",
            32_768,
            &[ChatMessage::new("user", "two outs")],
            &[],
            false,
            false,
        )?;

        mgr.upsert_image_registry(
            "sess-collide",
            &[
                PersistedImageMeta {
                    seq_id: 1,
                    name: "out.png".into(),
                    kind: crate::attachments::ImageKind::Generated,
                    mime: "image/png".into(),
                    width: 100,
                    height: 100,
                    sha256: "ha".into(),
                    external_path: Some(file_a),
                    parent_id: None,
                    pinned: false,
                },
                PersistedImageMeta {
                    seq_id: 2,
                    name: "out.png".into(),
                    kind: crate::attachments::ImageKind::Edited,
                    mime: "image/png".into(),
                    width: 200,
                    height: 200,
                    sha256: "hb".into(),
                    external_path: Some(file_b),
                    parent_id: Some(1),
                    pinned: false,
                },
            ],
        )?;

        let records = mgr.load_image_registry("sess-collide");
        assert_eq!(
            records.len(),
            2,
            "distinct seq_ids sharing a basename must not collide"
        );
        assert_eq!(
            mgr.load_image_by_id("sess-collide", 1).as_deref(),
            Some(b"bytes-from-dir-a".as_slice())
        );
        assert_eq!(
            mgr.load_image_by_id("sess-collide", 2).as_deref(),
            Some(b"bytes-from-dir-b".as_slice())
        );

        mgr.delete_image_by_id("sess-collide", 1)?;
        let remaining = mgr.load_image_registry("sess-collide");
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].seq_id, 2);
        Ok(())
    }

    #[test]
    fn session_files_videos_audios_persist_clone_and_delete() -> Result<()> {
        let (tmp, mgr) = temp_manager()?;
        let doc = tmp.path().join("spec.md");
        let ext_dir = tmp.path().join("docs");
        let clip = tmp.path().join("clip.mp4");
        let track = tmp.path().join("song.flac");
        std::fs::write(&doc, "# Spec\nline 2\n")?;
        std::fs::create_dir_all(&ext_dir)?;
        std::fs::write(&clip, b"mp4")?;
        std::fs::write(&track, b"flac")?;

        let files = vec![
            FileAttachment {
                id: 1,
                path: doc.clone(),
                name: "spec.md".into(),
                is_dir: false,
                size_bytes: 14,
                line_count: Some(2),
                is_binary: false,
                inline_pinned: true,
                pinned_at: "2026-12-28 12:00:00".into(),
            },
            FileAttachment {
                id: 1,
                path: ext_dir.clone(),
                name: "docs".into(),
                is_dir: true,
                size_bytes: 0,
                line_count: None,
                is_binary: false,
                inline_pinned: false,
                pinned_at: "2026-12-28 12:00:01".into(),
            },
        ];
        mgr.save_session_files("s-src", &files)?;
        let loaded_files = mgr.load_session_files("s-src");
        assert_eq!(loaded_files.len(), 2);
        assert!(loaded_files[0].inline_pinned);
        assert!(loaded_files[1].is_dir);

        let videos = vec![VideoAttachment {
            id: 1,
            path: clip,
            name: "clip.mp4".into(),
            kind: VideoKind::Attached,
            parent_id: None,
            last_frame_path: None,
            meta: VideoMetadata {
                width: Some(1920),
                height: Some(1080),
                fps: Some(24.0),
                duration: Some(3.5),
                ..Default::default()
            },
            queued_for_prompt: true,
            sent: true,
        }];
        mgr.save_session_videos("s-src", &videos)?;
        let loaded_vids = mgr.load_session_videos("s-src");
        assert_eq!(loaded_vids.len(), 1);
        assert_eq!(loaded_vids[0].meta.fps, Some(24.0));
        assert!(!loaded_vids[0].queued_for_prompt);

        let audios = vec![AudioAttachment {
            id: 1,
            path: track,
            name: "song.flac".into(),
            kind: AudioKind::Attached,
            parent_id: None,
            meta: AudioMetadata {
                duration: Some(12.0),
                sample_rate: Some(48_000),
                channels: Some(2),
                codec: Some("flac".into()),
                bit_rate: None,
            },
            queued_for_prompt: false,
            sent: true,
        }];
        mgr.save_session_audios("s-src", &audios)?;
        let loaded_auds = mgr.load_session_audios("s-src");
        assert_eq!(loaded_auds.len(), 1);
        assert_eq!(loaded_auds[0].meta.codec.as_deref(), Some("flac"));

        // Clone into a forked session and verify all three registries copied cleanly.
        mgr.clone_session_files("s-src", "s-fork")?;
        mgr.clone_session_videos("s-src", "s-fork")?;
        mgr.clone_session_audios("s-src", "s-fork")?;
        assert_eq!(mgr.load_session_files("s-fork").len(), 2);
        assert_eq!(mgr.load_session_videos("s-fork").len(), 1);
        assert_eq!(mgr.load_session_audios("s-fork").len(), 1);

        // Deleting s-src clears its rows while keeping s-fork intact.
        mgr.delete("s-src")?;
        assert!(mgr.load_session_files("s-src").is_empty());
        assert!(mgr.load_session_videos("s-src").is_empty());
        assert!(mgr.load_session_audios("s-src").is_empty());
        assert_eq!(mgr.load_session_files("s-fork").len(), 2);
        Ok(())
    }
}
