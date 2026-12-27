use crate::attachments::{ImageStaging, PersistedImageMeta, PersistedImageRecord};
use anyhow::{Context, Result};
use chrono::Local;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::HashSet;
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
                 PRIMARY KEY (session_id, name),
                 FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
             );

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
            tx.execute(
                "INSERT OR REPLACE INTO session_images (session_id, name, data)
                 VALUES (?1, ?2, ?3)",
                params![id, name, bytes],
            )?;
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
            "SELECT data, external_path FROM session_images WHERE session_id = ?1 AND name = ?2",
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

    pub fn load_images_base64(&self, session_id: &str, names: &[String]) -> Vec<String> {
        self.load_images(session_id, names)
            .into_iter()
            .map(|(_, bytes)| ImageStaging::encode_bytes(&bytes))
            .collect()
    }

    /// Persist [`SessionImageRegistry`](crate::attachments::SessionImageRegistry)
    /// metadata for `session_id`.
    ///
    /// - External-path entries (`Generated`, `Edited`, `VideoFrame`) are
    ///   inserted/updated with an empty inline BLOB so multi-MB tool outputs
    ///   are not duplicated into SQLite.
    /// - Inline staged entries update the metadata columns on rows whose BLOB
    ///   was already persisted via [`Self::save`] (leaving unsent attachments
    ///   out of SQLite until sent).
    pub fn upsert_image_registry(
        &self,
        session_id: &str,
        entries: &[PersistedImageMeta],
    ) -> Result<()> {
        if entries.is_empty() {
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
            if let Some(ext_path) = entry.external_path.as_ref() {
                let ext_str = ext_path.to_string_lossy();
                tx.execute(
                    "INSERT INTO session_images
                        (session_id, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id)
                     VALUES (?1, ?2, X'', ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
                     ON CONFLICT(session_id, name) DO UPDATE SET
                        seq_id = excluded.seq_id,
                        kind = excluded.kind,
                        mime = excluded.mime,
                        width = excluded.width,
                        height = excluded.height,
                        sha256 = excluded.sha256,
                        external_path = excluded.external_path,
                        parent_id = excluded.parent_id",
                    params![
                        session_id,
                        entry.name,
                        seq_id,
                        entry.kind.as_str(),
                        entry.mime,
                        width,
                        height,
                        entry.sha256,
                        ext_str.as_ref(),
                        parent_id
                    ],
                )?;
            } else {
                tx.execute(
                    "UPDATE session_images
                     SET seq_id = ?3,
                         kind = ?4,
                         mime = ?5,
                         width = ?6,
                         height = ?7,
                         sha256 = ?8,
                         parent_id = ?9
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
                        parent_id
                    ],
                )?;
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
            "SELECT name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id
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
                (session_id, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id)
             SELECT ?2, name, data, seq_id, kind, mime, width, height, sha256, external_path, parent_id
             FROM session_images
             WHERE session_id = ?1",
            params![from_session_id, to_session_id],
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

    pub fn delete(&self, id: &str) -> Result<()> {
        let conn = self.lock_conn();
        conn.execute(
            "DELETE FROM session_pinned_pages WHERE session_id = ?1",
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

/// Idempotently adds Phase-2 image registry metadata columns to existing
/// `session_images` tables created before metadata tracking existed.
fn migrate_session_images_schema(conn: &Connection) -> Result<()> {
    let mut existing = HashSet::new();
    let mut stmt = conn.prepare("PRAGMA table_info(session_images)")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    for col in rows.flatten() {
        existing.insert(col);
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
    ];

    for &(col, sql) in MIGRATIONS {
        if !existing.contains(col) {
            conn.execute(sql, [])
                .with_context(|| format!("Failed migrating session_images column '{col}'"))?;
        }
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
        assert_eq!(seq_id, 0);
        assert_eq!(kind, "");
        assert_eq!(ext, None);
        Ok(())
    }
}
