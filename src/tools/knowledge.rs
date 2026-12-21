//! Minimal, zero-daemon local knowledge tool backed by a dedicated SQLite FTS5 BM25 database (`knowledge.db`).

use super::{
    AsyncTool, ToolContext, ToolMeta,
    browser::{CaptureMode, capture_url_for_pin},
    executor::utils::fs::{FileOutcome, read_text_file_inspected},
};
use crate::config::{KnowledgeSettings, format_tilde_path};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write as _,
    path::Path,
};

const DEFAULT_QUERY_LIMIT: usize = 6;
const MAX_QUERY_LIMIT: usize = 20;
const MAX_FILE_BYTES: u64 = 1_048_576; // 1 MiB
const MAX_DIR_FILES: usize = 200;
const MAX_AUTO_TITLE_CHARS: usize = 80;

pub struct Tool;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeAction {
    /// Full-text search indexed knowledge via SQLite FTS5 BM25 ranking. Use directly for lookups — do not call `list` before or alongside `query`.
    Query,
    /// Store a note or lesson directly into a collection.
    Add,
    /// Index a local file, directory, or HTTP(S) URL into a collection.
    Ingest,
    /// Only for explicit inventory, curation, or finding IDs to `remove` (not for lookups). Without `collection`, returns a compact per-collection summary; pass `collection` to list its individual sources.
    List,
    /// Remove a source by ID, or remove all sources in a collection.
    Remove,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeScope {
    /// Global knowledge shared across all workspaces (`scope = ''`).
    Global,
    /// Workspace-scoped knowledge tied to the current workspace.
    Workspace,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct KnowledgeArgs {
    /// Operation to perform: `query`, `add`, `ingest`, `list`, or `remove`. Use `query` directly for lookups; reserve `list` for explicit inventory, curation, or finding IDs to `remove`.
    pub action: KnowledgeAction,
    /// Search query string (required for `query`).
    #[serde(default)]
    pub query: Option<String>,
    /// Collection name (required for `add` and `ingest`; optional filter for `query` and `remove`; for `list`, omit for a compact collection summary or specify to list individual sources in that collection).
    #[serde(default)]
    pub collection: Option<String>,
    /// Scope: `global` or `workspace`. For `query`, `list`, and `remove`, omitting targets both global and the current workspace. For `add` and `ingest`, defaults to `global`.
    #[serde(default)]
    pub scope: Option<KnowledgeScope>,
    /// Note or lesson body text (required for `add`).
    #[serde(default)]
    pub content: Option<String>,
    /// Optional title for `add` or `ingest` (defaults to heading, page title, filename, or first line).
    #[serde(default)]
    pub title: Option<String>,
    /// Local file path, directory path, or HTTP(S) URL to index (required for `ingest`).
    #[serde(default, alias = "path", alias = "url", alias = "source")]
    pub target: Option<String>,
    /// Source ID to delete (for `remove`).
    #[serde(default)]
    pub id: Option<String>,
    /// Maximum number of chunks to return for `query` (default: 6, max: 20).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Chunk {
    heading: String,
    content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpsertOutcome {
    Indexed(usize),
    Unchanged,
}

#[derive(Debug, Clone)]
struct QueryHit {
    collection: String,
    title: String,
    heading: String,
    locator: String,
    content: String,
    score: f64,
}

#[derive(Debug, Clone)]
struct SourceSummary {
    id: String,
    collection: String,
    scope: String,
    title: String,
    locator: String,
    updated_at: String,
    chunk_count: i64,
}

#[derive(Debug, Clone)]
struct CollectionSummary {
    collection: String,
    scope: String,
    source_count: i64,
    chunk_count: i64,
}

/// Compact, scope-merged entry representing an indexed knowledge collection
/// for system-prompt catalog injection. Intentionally omits source/chunk counts
/// so routine writes to an existing collection never alter the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnowledgeCollectionEntry {
    pub name: String,
    pub has_global: bool,
    pub has_workspace: bool,
}

impl KnowledgeCollectionEntry {
    #[must_use]
    pub fn scope_label(&self) -> &'static str {
        match (self.has_global, self.has_workspace) {
            (true, true) => "global, workspace",
            (true, false) => "global",
            (false, true) => "workspace",
            (false, false) => "unknown",
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, &word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

fn deterministic_source_id(collection: &str, scope: &str, locator: &str) -> String {
    let input = format!("{collection}\0{scope}\0{locator}");
    sha256_hex(input.as_bytes())[..16].to_string()
}

fn slugify(input: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                slug.push(lc);
            }
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 64 {
            break;
        }
    }
    slug.trim_end_matches('-').to_string()
}

fn derive_note_title(content: &str) -> String {
    let first_line = content
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("Untitled note");
    let stripped = first_line
        .trim_start_matches('#')
        .trim_start_matches(['-', '*', '>'])
        .trim();
    let base = if stripped.is_empty() {
        first_line
    } else {
        stripped
    };
    if base.chars().count() <= MAX_AUTO_TITLE_CHARS {
        base.to_string()
    } else {
        let cut: String = base.chars().take(MAX_AUTO_TITLE_CHARS).collect();
        format!("{}...", cut.trim_end())
    }
}

fn extract_first_markdown_heading(text: &str) -> Option<String> {
    let mut fence: Option<(char, usize)> = None;
    for line in text.lines() {
        if let Some((fch, flen)) = fence {
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            continue;
        }
        if let Some(opened) = parse_opening_fence(line) {
            fence = Some(opened);
            continue;
        }
        if let Some((_, heading)) = parse_atx_heading(line) {
            return Some(heading);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// SQLite Schema & Persistence
// ---------------------------------------------------------------------------

fn open_knowledge_db(settings: &KnowledgeSettings) -> Result<Connection> {
    let db_path = settings.resolved_db_path();
    let conn = crate::db::open_sqlite_db(&db_path)?;
    init_schema(&conn)?;
    Ok(conn)
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS knowledge_sources (
             id TEXT PRIMARY KEY,
             collection TEXT NOT NULL,
             scope TEXT NOT NULL DEFAULT '',
             title TEXT NOT NULL,
             locator TEXT NOT NULL,
             content_hash TEXT NOT NULL,
             updated_at TEXT NOT NULL
         );

         CREATE INDEX IF NOT EXISTS idx_knowledge_sources_collection_scope
             ON knowledge_sources(collection, scope);

         CREATE TABLE IF NOT EXISTS knowledge_chunks (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
             chunk_index INTEGER NOT NULL,
             heading TEXT NOT NULL DEFAULT '',
             content TEXT NOT NULL
         );

         CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_source_idx
             ON knowledge_chunks(source_id, chunk_index);

         CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
             heading,
             content,
             content='knowledge_chunks',
             content_rowid='id',
             tokenize='porter unicode61'
         );

         CREATE TRIGGER IF NOT EXISTS knowledge_chunks_ai AFTER INSERT ON knowledge_chunks BEGIN
             INSERT INTO knowledge_fts(rowid, heading, content)
             VALUES (new.id, new.heading, new.content);
         END;

         CREATE TRIGGER IF NOT EXISTS knowledge_chunks_ad AFTER DELETE ON knowledge_chunks BEGIN
             INSERT INTO knowledge_fts(knowledge_fts, rowid, heading, content)
             VALUES ('delete', old.id, old.heading, old.content);
         END;",
    )
    .context("Failed to initialize knowledge FTS5 schema")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn upsert_source(
    conn: &mut Connection,
    id: &str,
    collection: &str,
    scope: &str,
    title: &str,
    locator: &str,
    content: &str,
    chunk_chars: usize,
    chunk_overlap: usize,
) -> Result<UpsertOutcome> {
    let content_hash = sha256_hex(content.as_bytes());

    let existing_hash: Option<String> = conn
        .query_row(
            "SELECT content_hash FROM knowledge_sources WHERE id = ?1",
            params![id],
            |row| row.get(0),
        )
        .optional()?;

    if existing_hash.as_deref() == Some(content_hash.as_str()) {
        return Ok(UpsertOutcome::Unchanged);
    }

    let chunks = chunk_markdown(content, chunk_chars, chunk_overlap);
    let now = Utc::now().to_rfc3339();
    let tx = conn.transaction()?;

    tx.execute(
        "DELETE FROM knowledge_chunks WHERE source_id = ?1",
        params![id],
    )?;

    tx.execute(
        "INSERT INTO knowledge_sources (id, collection, scope, title, locator, content_hash, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(id) DO UPDATE SET
             collection = excluded.collection,
             scope = excluded.scope,
             title = excluded.title,
             locator = excluded.locator,
             content_hash = excluded.content_hash,
             updated_at = excluded.updated_at",
        params![id, collection, scope, title, locator, content_hash, now],
    )?;

    {
        let mut stmt = tx.prepare(
            "INSERT INTO knowledge_chunks (source_id, chunk_index, heading, content)
             VALUES (?1, ?2, ?3, ?4)",
        )?;
        for (idx, chunk) in chunks.iter().enumerate() {
            stmt.execute(params![id, idx as i64, chunk.heading, chunk.content])?;
        }
    }

    tx.commit()?;
    Ok(UpsertOutcome::Indexed(chunks.len()))
}

// ---------------------------------------------------------------------------
// FTS5 Query Sanitization & Search
// ---------------------------------------------------------------------------

/// Sanitizes a user search string into a safe FTS5 `MATCH` expression by
/// extracting alphanumeric/underscore tokens, quoting each token, and joining
/// them with `OR` so arbitrary punctuation or operators never cause FTS5
/// syntax errors.
pub(crate) fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut quoted = Vec::new();
    let mut seen = HashSet::new();
    let mut current = String::new();

    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            let key = current.to_lowercase();
            if seen.insert(key) {
                quoted.push(format!("\"{current}\""));
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        let key = current.to_lowercase();
        if seen.insert(key) {
            quoted.push(format!("\"{current}\""));
        }
    }

    if quoted.is_empty() {
        None
    } else {
        Some(quoted.join(" OR "))
    }
}

fn scope_filter_mode(scope: Option<KnowledgeScope>) -> &'static str {
    match scope {
        None => "both",
        Some(KnowledgeScope::Global) => "global",
        Some(KnowledgeScope::Workspace) => "workspace",
    }
}

fn query_chunks(
    conn: &Connection,
    fts_expr: &str,
    collection: Option<&str>,
    scope: Option<KnowledgeScope>,
    workspace_key: &str,
    limit: usize,
) -> Result<Vec<QueryHit>> {
    let collection_filter = collection.unwrap_or("");
    let scope_mode = scope_filter_mode(scope);

    let mut stmt = conn.prepare(
        "SELECT
             s.collection,
             s.title,
             c.heading,
             s.locator,
             c.content,
             bm25(knowledge_fts, 2.0, 1.0) AS score
         FROM knowledge_fts
         JOIN knowledge_chunks c ON c.id = knowledge_fts.rowid
         JOIN knowledge_sources s ON s.id = c.source_id
         WHERE knowledge_fts MATCH ?1
           AND (?2 = '' OR s.collection = ?2)
           AND (
               (?3 = 'both' AND s.scope IN ('', ?4))
               OR (?3 = 'global' AND s.scope = '')
               OR (?3 = 'workspace' AND s.scope = ?4)
           )
         ORDER BY score ASC, c.id ASC
         LIMIT ?5",
    )?;

    let hits = stmt
        .query_map(
            params![
                fts_expr,
                collection_filter,
                scope_mode,
                workspace_key,
                limit as i64
            ],
            |row| {
                Ok(QueryHit {
                    collection: row.get(0)?,
                    title: row.get(1)?,
                    heading: row.get(2)?,
                    locator: row.get(3)?,
                    content: row.get(4)?,
                    score: row.get(5)?,
                })
            },
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(hits)
}

fn list_sources(
    conn: &Connection,
    collection: Option<&str>,
    scope: Option<KnowledgeScope>,
    workspace_key: &str,
) -> Result<Vec<SourceSummary>> {
    let collection_filter = collection.unwrap_or("");
    let scope_mode = scope_filter_mode(scope);

    let mut stmt = conn.prepare(
        "SELECT
             s.id,
             s.collection,
             s.scope,
             s.title,
             s.locator,
             s.updated_at,
             COUNT(c.id) AS chunk_count
         FROM knowledge_sources s
         LEFT JOIN knowledge_chunks c ON c.source_id = s.id
         WHERE (?1 = '' OR s.collection = ?1)
           AND (
               (?2 = 'both' AND s.scope IN ('', ?3))
               OR (?2 = 'global' AND s.scope = '')
               OR (?2 = 'workspace' AND s.scope = ?3)
           )
         GROUP BY s.id
         ORDER BY s.updated_at DESC, s.collection ASC, s.title ASC",
    )?;

    let rows = stmt
        .query_map(
            params![collection_filter, scope_mode, workspace_key],
            |row| {
                Ok(SourceSummary {
                    id: row.get(0)?,
                    collection: row.get(1)?,
                    scope: row.get(2)?,
                    title: row.get(3)?,
                    locator: row.get(4)?,
                    updated_at: row.get(5)?,
                    chunk_count: row.get(6)?,
                })
            },
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(rows)
}

fn list_collections(
    conn: &Connection,
    scope: Option<KnowledgeScope>,
    workspace_key: &str,
) -> Result<Vec<CollectionSummary>> {
    let scope_mode = scope_filter_mode(scope);

    let mut stmt = conn.prepare(
        "SELECT
             s.collection,
             s.scope,
             COUNT(DISTINCT s.id) AS source_count,
             COUNT(c.id) AS chunk_count
         FROM knowledge_sources s
         LEFT JOIN knowledge_chunks c ON c.source_id = s.id
         WHERE (
             (?1 = 'both' AND s.scope IN ('', ?2))
             OR (?1 = 'global' AND s.scope = '')
             OR (?1 = 'workspace' AND s.scope = ?2)
         )
         GROUP BY s.collection, s.scope
         ORDER BY s.collection ASC, s.scope ASC",
    )?;

    let rows = stmt
        .query_map(params![scope_mode, workspace_key], |row| {
            Ok(CollectionSummary {
                collection: row.get(0)?,
                scope: row.get(1)?,
                source_count: row.get(2)?,
                chunk_count: row.get(3)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(rows)
}

/// Loads the sorted, scope-merged list of knowledge collections visible to the
/// given `workspace_key` (global + workspace) without creating or mutating the
/// database file on disk. Returns an empty `Vec` if the database does not exist,
/// has not been initialized, or cannot be opened read-only.
#[must_use]
pub fn load_collection_catalog(
    settings: &KnowledgeSettings,
    workspace_key: &str,
) -> Vec<KnowledgeCollectionEntry> {
    let db_path = settings.resolved_db_path();
    if !db_path.is_file() {
        return Vec::new();
    }

    match load_collection_catalog_from_path(&db_path, workspace_key) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(
                "Skipping knowledge collection catalog read from {}: {err}",
                db_path.display()
            );
            Vec::new()
        }
    }
}

fn load_collection_catalog_from_path(
    db_path: &Path,
    workspace_key: &str,
) -> Result<Vec<KnowledgeCollectionEntry>> {
    let conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| {
        format!(
            "Failed to open knowledge database read-only at {}",
            db_path.display()
        )
    })?;
    let _ = conn.execute_batch("PRAGMA busy_timeout = 1000;");

    let mut stmt = conn.prepare(
        "SELECT DISTINCT collection, scope
         FROM knowledge_sources
         WHERE scope IN ('', ?1)
         ORDER BY collection ASC, scope ASC",
    )?;

    let mut merged: BTreeMap<String, (bool, bool)> = BTreeMap::new();
    let rows = stmt.query_map(params![workspace_key], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;

    for row in rows {
        let (collection, scope) = row?;
        let trimmed = collection.trim();
        if trimmed.is_empty() {
            continue;
        }
        let flags = merged.entry(trimmed.to_string()).or_insert((false, false));
        if scope.is_empty() {
            flags.0 = true;
        } else if !workspace_key.is_empty() && scope == workspace_key {
            flags.1 = true;
        }
    }

    Ok(merged
        .into_iter()
        .filter(|(_, (has_global, has_workspace))| *has_global || *has_workspace)
        .map(
            |(name, (has_global, has_workspace))| KnowledgeCollectionEntry {
                name,
                has_global,
                has_workspace,
            },
        )
        .collect())
}

fn delete_by_id(
    conn: &Connection,
    id: &str,
    scope: Option<KnowledgeScope>,
    workspace_key: &str,
) -> Result<usize> {
    let affected = match scope {
        None => conn.execute("DELETE FROM knowledge_sources WHERE id = ?1", params![id])?,
        Some(KnowledgeScope::Global) => conn.execute(
            "DELETE FROM knowledge_sources WHERE id = ?1 AND scope = ''",
            params![id],
        )?,
        Some(KnowledgeScope::Workspace) => conn.execute(
            "DELETE FROM knowledge_sources WHERE id = ?1 AND scope = ?2",
            params![id, workspace_key],
        )?,
    };
    Ok(affected)
}

fn delete_by_collection(
    conn: &Connection,
    collection: &str,
    scope: Option<KnowledgeScope>,
    workspace_key: &str,
) -> Result<usize> {
    let affected = match scope {
        None => conn.execute(
            "DELETE FROM knowledge_sources WHERE collection = ?1 AND scope IN ('', ?2)",
            params![collection, workspace_key],
        )?,
        Some(KnowledgeScope::Global) => conn.execute(
            "DELETE FROM knowledge_sources WHERE collection = ?1 AND scope = ''",
            params![collection],
        )?,
        Some(KnowledgeScope::Workspace) => conn.execute(
            "DELETE FROM knowledge_sources WHERE collection = ?1 AND scope = ?2",
            params![collection, workspace_key],
        )?,
    };
    Ok(affected)
}

// ---------------------------------------------------------------------------
// Markdown-Aware Chunker
// ---------------------------------------------------------------------------

fn strip_up_to_3_spaces(line: &str) -> Option<&str> {
    let spaces = line.bytes().take_while(|&b| b == b' ').count();
    if spaces > 3 {
        None
    } else {
        Some(&line[spaces..])
    }
}

fn parse_opening_fence(line: &str) -> Option<(char, usize)> {
    let rest = strip_up_to_3_spaces(line)?;
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = rest.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let info = &rest[count..];
    // Per CommonMark, backtick fence info strings may not contain backticks.
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, count))
}

fn is_closing_fence(line: &str, fence_ch: char, min_len: usize) -> bool {
    let Some(rest) = strip_up_to_3_spaces(line) else {
        return false;
    };
    let count = rest.chars().take_while(|&c| c == fence_ch).count();
    count >= min_len && rest[count..].trim().is_empty()
}

fn parse_atx_heading(line: &str) -> Option<(usize, String)> {
    let rest = strip_up_to_3_spaces(line)?;
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let after = &rest[hashes..];
    if !after.is_empty() && !after.starts_with([' ', '\t']) {
        return None;
    }
    let trimmed = after.trim();
    // Strip optional CommonMark closing `#` sequence preceded by whitespace.
    let without_closing = trimmed.trim_end_matches('#');
    let heading_text = if without_closing.len() < trimmed.len()
        && (without_closing.is_empty() || without_closing.ends_with([' ', '\t']))
    {
        without_closing.trim()
    } else {
        trimmed
    };
    if heading_text.is_empty() {
        return None;
    }
    Some((hashes, heading_text.to_string()))
}

fn slice_overlap_tail(text: &str, overlap: usize) -> &str {
    if overlap == 0 || text.is_empty() {
        return "";
    }
    let raw_start = text.len().saturating_sub(overlap);
    let mut start = text.ceil_char_boundary(raw_start);
    if start > 0 && start < text.len() {
        // Prefer starting on a whitespace boundary so overlap doesn't start mid-word.
        if let Some(ws_rel) = text[start..].find(char::is_whitespace) {
            let after_ws = start + ws_rel;
            let trimmed = text[after_ws..].trim_start();
            if !trimmed.is_empty() {
                start = text.len() - trimmed.len();
            }
        }
    }
    text[start..].trim()
}

fn split_oversized_paragraph(text: &str, max_bytes: usize, overlap: usize) -> Vec<String> {
    let max_bytes = max_bytes.max(1);
    let overlap = overlap.min(max_bytes / 2);
    let mut out = Vec::new();
    let mut start = 0usize;

    while start < text.len() {
        let target_end = start.saturating_add(max_bytes).min(text.len());
        let mut end = text.floor_char_boundary(target_end);
        if end <= start {
            // Single multi-byte UTF-8 character is wider than `max_bytes`; advance by one char.
            end = text.ceil_char_boundary((start + 1).min(text.len()));
        }

        if end < text.len() {
            let slice = &text[start..end];
            if let Some(ws_rel) = slice.rfind(char::is_whitespace)
                && ws_rel >= max_bytes / 2
            {
                end = start + ws_rel;
            }
        }

        let piece = text[start..end].trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
        if end >= text.len() {
            break;
        }

        let next_raw = end.saturating_sub(overlap);
        let mut next_start = text.ceil_char_boundary(next_raw);
        if next_start <= start {
            next_start = end;
        }
        while next_start < end && text[next_start..].starts_with(char::is_whitespace) {
            let ch_len = text[next_start..].chars().next().map_or(1, char::len_utf8);
            next_start += ch_len;
        }
        if next_start <= start {
            next_start = end;
        }
        start = next_start;
    }

    out
}

fn split_section_body(body: &str, chunk_chars: usize, chunk_overlap: usize) -> Vec<String> {
    let max_bytes = chunk_chars.max(1);
    let overlap = chunk_overlap.min(max_bytes / 2);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.len() <= max_bytes {
        return vec![trimmed.to_string()];
    }

    let paragraphs: Vec<&str> = trimmed
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();

    let mut chunks = Vec::new();
    let mut current = String::new();

    for para in paragraphs {
        if para.len() > max_bytes {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            chunks.extend(split_oversized_paragraph(para, max_bytes, overlap));
            continue;
        }

        if current.is_empty() {
            current.push_str(para);
        } else if current.len() + 2 + para.len() <= max_bytes {
            current.push_str("\n\n");
            current.push_str(para);
        } else {
            let prev = std::mem::take(&mut current);
            let tail = slice_overlap_tail(&prev, overlap);
            let tail_owned = tail.to_string();
            chunks.push(prev);

            if !tail_owned.is_empty() && tail_owned.len() + 2 + para.len() <= max_bytes {
                current = format!("{tail_owned}\n\n{para}");
            } else {
                current = para.to_string();
            }
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

fn chunk_markdown(raw: &str, chunk_chars: usize, chunk_overlap: usize) -> Vec<Chunk> {
    let normalized = raw.replace("\r\n", "\n");
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_heading = String::new();
    let mut current_lines: Vec<&str> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut chunks = Vec::new();

    let flush_section = |heading: &str, lines: &mut Vec<&str>, out: &mut Vec<Chunk>| {
        if lines.is_empty() {
            return;
        }
        let body = lines.join("\n");
        lines.clear();
        for piece in split_section_body(&body, chunk_chars, chunk_overlap) {
            out.push(Chunk {
                heading: heading.to_string(),
                content: piece,
            });
        }
    };

    for line in normalized.lines() {
        if let Some((fch, flen)) = fence {
            current_lines.push(line);
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            continue;
        }

        if let Some(opened) = parse_opening_fence(line) {
            fence = Some(opened);
            current_lines.push(line);
            continue;
        }

        if let Some((level, title)) = parse_atx_heading(line) {
            flush_section(&current_heading, &mut current_lines, &mut chunks);
            while heading_stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
                heading_stack.pop();
            }
            heading_stack.push((level, title));
            current_heading = heading_stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            continue;
        }

        current_lines.push(line);
    }

    flush_section(&current_heading, &mut current_lines, &mut chunks);

    // Fallback: if the document contained only headings with no body lines, index it verbatim.
    if chunks.is_empty() && !normalized.trim().is_empty() {
        for piece in split_section_body(&normalized, chunk_chars, chunk_overlap) {
            chunks.push(Chunk {
                heading: current_heading.clone(),
                content: piece,
            });
        }
    }

    chunks
}

// ---------------------------------------------------------------------------
// Formatting & Execution Helpers
// ---------------------------------------------------------------------------

fn format_scope_label(scope: &str, workspace_key: &str) -> String {
    if scope.is_empty() {
        "global".to_string()
    } else if scope == workspace_key {
        "workspace".to_string()
    } else {
        format_tilde_path(Path::new(scope))
    }
}

fn scope_to_db_value(scope: Option<KnowledgeScope>, workspace_key: &str) -> (String, &'static str) {
    match scope.unwrap_or(KnowledgeScope::Global) {
        KnowledgeScope::Global => (String::new(), "global"),
        KnowledgeScope::Workspace => (workspace_key.to_string(), "workspace"),
    }
}

fn is_http_url(target: &str) -> bool {
    let lower = target.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn normalize_locator_path(path: &Path, root: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(root) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if !s.is_empty() {
            return s;
        }
    }
    format_tilde_path(path).replace('\\', "/")
}

fn format_query_results(hits: &[QueryHit]) -> String {
    if hits.is_empty() {
        return "No matching knowledge chunks found.".to_string();
    }

    let mut out = format!("Found {} matching knowledge chunk(s):\n", hits.len());
    for (idx, hit) in hits.iter().enumerate() {
        let header = if hit.heading.is_empty() || hit.heading == hit.title {
            format!("[{} | {}]", hit.collection, hit.title)
        } else if let Some(sub) = hit
            .heading
            .strip_prefix(&hit.title)
            .and_then(|rest| rest.strip_prefix(" > "))
        {
            format!("[{} | {} > {}]", hit.collection, hit.title, sub)
        } else {
            format!("[{} | {} > {}]", hit.collection, hit.title, hit.heading)
        };
        let _ = writeln!(
            out,
            "\n{}. {} (bm25: {:.2} | {})\n{}",
            idx + 1,
            header,
            hit.score,
            hit.locator,
            hit.content
        );
    }
    out.trim_end().to_string()
}

fn format_collection_summary(collections: &[CollectionSummary], workspace_key: &str) -> String {
    if collections.is_empty() {
        return "No indexed knowledge sources found.".to_string();
    }

    let total_sources: i64 = collections.iter().map(|c| c.source_count).sum();
    let total_chunks: i64 = collections.iter().map(|c| c.chunk_count).sum();
    let total_source_word = if total_sources == 1 {
        "source"
    } else {
        "sources"
    };
    let total_chunk_word = if total_chunks == 1 { "chunk" } else { "chunks" };

    let mut out = format!(
        "Knowledge collections ({total_sources} {total_source_word}, {total_chunks} {total_chunk_word}):\n"
    );
    for c in collections {
        let scope_label = format_scope_label(&c.scope, workspace_key);
        let source_word = if c.source_count == 1 {
            "source"
        } else {
            "sources"
        };
        let chunk_word = if c.chunk_count == 1 {
            "chunk"
        } else {
            "chunks"
        };
        let _ = writeln!(
            out,
            "- [{} | {}] {} {}, {} {}",
            c.collection, scope_label, c.source_count, source_word, c.chunk_count, chunk_word
        );
    }
    out.push_str("\nPass `collection` with `action: \"list\"` to view individual sources, or use `action: \"query\"` to search.");
    out
}

fn format_source_list(sources: &[SourceSummary], workspace_key: &str) -> String {
    if sources.is_empty() {
        return "No indexed knowledge sources found.".to_string();
    }

    let mut out = format!("Indexed knowledge sources ({}):\n", sources.len());
    for s in sources {
        let scope_label = format_scope_label(&s.scope, workspace_key);
        let chunk_word = if s.chunk_count == 1 {
            "chunk"
        } else {
            "chunks"
        };
        let _ = writeln!(
            out,
            "- {} | [{} | {}] \"{}\" ({} {}, {}) — {}",
            s.id,
            s.collection,
            scope_label,
            s.title,
            s.chunk_count,
            chunk_word,
            s.updated_at,
            s.locator
        );
    }
    out.trim_end().to_string()
}

async fn run_ingest(args: KnowledgeArgs, ctx: &ToolContext) -> Result<String> {
    let collection = args
        .collection
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("'collection' is required for knowledge:ingest."))?
        .to_string();

    let target = args
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "'target' (local file, directory, or HTTP(S) URL) is required for knowledge:ingest."
            )
        })?
        .to_string();

    let explicit_title = args
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let workspace_key = ctx.config.workspace_key();
    let (scope_val, scope_label) = scope_to_db_value(args.scope, &workspace_key);
    let chunk_chars = ctx.config.knowledge.chunk_chars;
    let chunk_overlap = ctx.config.knowledge.chunk_overlap;

    if is_http_url(&target) {
        let (final_url, page_title, _kind, body) =
            capture_url_for_pin(&ctx.config, &target, Some(CaptureMode::Article), None).await?;
        let title = explicit_title.unwrap_or(page_title);
        let id = deterministic_source_id(&collection, &scope_val, &final_url);
        let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
        let outcome = upsert_source(
            &mut conn,
            &id,
            &collection,
            &scope_val,
            &title,
            &final_url,
            &body,
            chunk_chars,
            chunk_overlap,
        )?;
        return Ok(match outcome {
            UpsertOutcome::Unchanged => format!(
                "Knowledge source '{id}' in '{collection}' (scope: {scope_label}) is unchanged (skipped re-indexing; locator: {final_url})."
            ),
            UpsertOutcome::Indexed(n) => format!(
                "Ingested URL into '{collection}' (scope: {scope_label}, id: {id}, {n} chunk(s), title: \"{title}\", locator: {final_url})."
            ),
        });
    }

    let resolved = ctx.resolve_readable_path(&target)?;
    if resolved.is_file() {
        let body = match read_text_file_inspected(&resolved, MAX_FILE_BYTES) {
            FileOutcome::Content(s) if !s.trim().is_empty() => s,
            FileOutcome::Content(_) => bail!("File '{target}' is empty."),
            FileOutcome::Skipped(reason) => bail!("Skipped '{target}': {reason}"),
            FileOutcome::Error(err) => bail!("Failed to read '{target}': {err}"),
        };
        let locator = normalize_locator_path(&resolved, &ctx.root);
        let title = explicit_title
            .or_else(|| extract_first_markdown_heading(&body))
            .unwrap_or_else(|| {
                resolved
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(String::from)
                    .unwrap_or_else(|| locator.clone())
            });
        let id = deterministic_source_id(&collection, &scope_val, &locator);
        let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
        let outcome = upsert_source(
            &mut conn,
            &id,
            &collection,
            &scope_val,
            &title,
            &locator,
            &body,
            chunk_chars,
            chunk_overlap,
        )?;
        return Ok(match outcome {
            UpsertOutcome::Unchanged => format!(
                "Knowledge source '{id}' in '{collection}' (scope: {scope_label}) is unchanged (skipped re-indexing; locator: {locator})."
            ),
            UpsertOutcome::Indexed(n) => format!(
                "Ingested file into '{collection}' (scope: {scope_label}, id: {id}, {n} chunk(s), title: \"{title}\", locator: {locator})."
            ),
        });
    }

    if resolved.is_dir() {
        let (base_root, scan_root) = ctx.resolve_scan_roots(&target, "knowledge:ingest")?;
        let mut files = ctx.walk_workspace_files(&base_root, &scan_root, &[], &[])?;
        let capped = files.len() > MAX_DIR_FILES;
        if capped {
            files.truncate(MAX_DIR_FILES);
        }

        let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
        let mut indexed = 0usize;
        let mut unchanged = 0usize;
        let mut skipped = 0usize;
        let mut total_chunks = 0usize;

        for (abs_path, rel_path) in files {
            let body = match read_text_file_inspected(&abs_path, MAX_FILE_BYTES) {
                FileOutcome::Content(s) if !s.trim().is_empty() => s,
                _ => {
                    skipped += 1;
                    continue;
                }
            };
            let locator = rel_path.replace('\\', "/");
            let title = extract_first_markdown_heading(&body).unwrap_or_else(|| locator.clone());
            let id = deterministic_source_id(&collection, &scope_val, &locator);
            match upsert_source(
                &mut conn,
                &id,
                &collection,
                &scope_val,
                &title,
                &locator,
                &body,
                chunk_chars,
                chunk_overlap,
            )? {
                UpsertOutcome::Indexed(n) => {
                    indexed += 1;
                    total_chunks += n;
                }
                UpsertOutcome::Unchanged => {
                    unchanged += 1;
                }
            }
        }

        let cap_note = if capped {
            format!(" (capped at {MAX_DIR_FILES} files)")
        } else {
            String::new()
        };
        return Ok(format!(
            "Ingested directory '{target}' into '{collection}' (scope: {scope_label}){cap_note}: {indexed} indexed ({total_chunks} chunk(s)), {unchanged} unchanged, {skipped} skipped."
        ));
    }

    bail!("Target path '{target}' is neither a regular file nor a directory.")
}

impl ToolMeta for Tool {
    const NAME: &'static str = "knowledge";
    const DESCRIPTION: &'static str = "Search, store, ingest, list, or remove local knowledge chunks in a dedicated SQLite FTS5 BM25 database (`knowledge.db`, configurable via `knowledge.db_path`). For lookups, call `query` directly — do NOT call `list` before or alongside `query`. Use `list` only for explicit inventory, curation, or finding IDs to `remove` (without `collection`, it returns a compact collection summary; pass `collection` to list individual sources). Supports collections, global or workspace scoping, direct note storage (`add`), and Markdown-aware indexing of local files, directories, or HTTP(S) URLs (`ingest`).";
    const SUBACTIONS: &'static [&'static str] = &["query", "add", "ingest", "list", "remove"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str =
        "<query|add|ingest|list|remove> [args...] [collection=...] [scope=global|workspace]";
    const SHORT_SUMMARY: &'static str = "Search, add, ingest, list, or remove local knowledge chunks via SQLite FTS5 BM25 (use `query` directly for lookups).";
    type Args = KnowledgeArgs;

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
                "query" => &["query", "collection"],
                "add" => &["collection", "content", "title"],
                "ingest" => &["collection", "target", "title"],
                "list" => &["collection"],
                "remove" => &["id"],
                _ => &["collection"],
            }
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let workspace_key = ctx.config.workspace_key();

        match args.action {
            KnowledgeAction::Query => {
                let raw_query = args
                    .query
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("'query' is required for knowledge:query."))?;
                let Some(fts_expr) = sanitize_fts_query(raw_query) else {
                    bail!("Query '{raw_query}' contains no searchable alphanumeric tokens.");
                };
                let collection = args
                    .collection
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_QUERY_LIMIT)
                    .clamp(1, MAX_QUERY_LIMIT);

                let conn = open_knowledge_db(&ctx.config.knowledge)?;
                let hits = query_chunks(
                    &conn,
                    &fts_expr,
                    collection,
                    args.scope,
                    &workspace_key,
                    limit,
                )?;
                Ok(format_query_results(&hits))
            }

            KnowledgeAction::Add => {
                let collection = args
                    .collection
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("'collection' is required for knowledge:add.")
                    })?;
                let content = args
                    .content
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("'content' is required for knowledge:add."))?;
                let title = args
                    .title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| derive_note_title(content));

                let mut slug = slugify(&title);
                if slug.is_empty() {
                    slug = sha256_hex(content.as_bytes())[..12].to_string();
                }
                let locator = format!("note:{slug}");
                let (scope_val, scope_label) = scope_to_db_value(args.scope, &workspace_key);
                let id = deterministic_source_id(collection, &scope_val, &locator);

                let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
                let outcome = upsert_source(
                    &mut conn,
                    &id,
                    collection,
                    &scope_val,
                    &title,
                    &locator,
                    content,
                    ctx.config.knowledge.chunk_chars,
                    ctx.config.knowledge.chunk_overlap,
                )?;
                Ok(match outcome {
                    UpsertOutcome::Unchanged => format!(
                        "Knowledge note '{id}' in '{collection}' (scope: {scope_label}) is unchanged (skipped re-indexing; locator: {locator})."
                    ),
                    UpsertOutcome::Indexed(n) => format!(
                        "Stored knowledge note '{id}' in '{collection}' (scope: {scope_label}, {n} chunk(s), title: \"{title}\", locator: {locator})."
                    ),
                })
            }

            KnowledgeAction::Ingest => run_ingest(args, ctx).await,

            KnowledgeAction::List => {
                let collection = args
                    .collection
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let conn = open_knowledge_db(&ctx.config.knowledge)?;
                if let Some(collection) = collection {
                    let sources =
                        list_sources(&conn, Some(collection), args.scope, &workspace_key)?;
                    Ok(format_source_list(&sources, &workspace_key))
                } else {
                    let collections = list_collections(&conn, args.scope, &workspace_key)?;
                    Ok(format_collection_summary(&collections, &workspace_key))
                }
            }

            KnowledgeAction::Remove => {
                let id = args.id.as_deref().map(str::trim).filter(|s| !s.is_empty());
                let collection = args
                    .collection
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let conn = open_knowledge_db(&ctx.config.knowledge)?;
                if let Some(id) = id {
                    let deleted = delete_by_id(&conn, id, args.scope, &workspace_key)?;
                    if deleted == 0 {
                        bail!("No knowledge source found with id '{id}'.");
                    }
                    Ok(format!("Removed knowledge source '{id}'."))
                } else if let Some(collection) = collection {
                    let deleted =
                        delete_by_collection(&conn, collection, args.scope, &workspace_key)?;
                    let scope_label = match args.scope {
                        None => "global + workspace",
                        Some(KnowledgeScope::Global) => "global",
                        Some(KnowledgeScope::Workspace) => "workspace",
                    };
                    if deleted == 0 {
                        Ok(format!(
                            "No knowledge sources found in collection '{collection}' (scope: {scope_label})."
                        ))
                    } else {
                        Ok(format!(
                            "Removed {deleted} knowledge source(s) from collection '{collection}' (scope: {scope_label})."
                        ))
                    }
                } else {
                    bail!("Either 'id' or 'collection' is required for knowledge:remove.");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::SessionToolState;

    fn test_ctx(tmp: &tempfile::TempDir) -> ToolContext {
        let root = dunce::canonicalize(tmp.path()).unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = root.join("sessions").to_string_lossy().into_owned();
        cfg.knowledge.db_path = root.join("knowledge.db").to_string_lossy().into_owned();
        cfg.workspace = Some(root.to_string_lossy().into_owned());
        ToolContext {
            root,
            max_output_size: 32_768,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn sha256_matches_standard_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn chunk_markdown_tracks_heading_breadcrumbs_and_ignores_fenced_code_blocks() {
        let md = "\
# Architecture

Intro paragraph.

## Storage

SQLite stores all state.

```bash
# Not a heading inside backtick fence
## Also not a heading
echo hello
```

### FTS5 Index

BM25 ranks chunks.

~~~markdown
# Not a heading inside tilde fence
~~~

## Networking

SSRF checks run before requests.
";

        let chunks = chunk_markdown(md, 1500, 200);
        assert_eq!(chunks.len(), 4);

        assert_eq!(chunks[0].heading, "Architecture");
        assert_eq!(chunks[0].content, "Intro paragraph.");

        assert_eq!(chunks[1].heading, "Architecture > Storage");
        assert!(chunks[1].content.contains("SQLite stores all state."));
        assert!(
            chunks[1]
                .content
                .contains("# Not a heading inside backtick fence")
        );

        assert_eq!(chunks[2].heading, "Architecture > Storage > FTS5 Index");
        assert!(chunks[2].content.contains("BM25 ranks chunks."));
        assert!(
            chunks[2]
                .content
                .contains("# Not a heading inside tilde fence")
        );

        assert_eq!(chunks[3].heading, "Architecture > Networking");
        assert_eq!(chunks[3].content, "SSRF checks run before requests.");
    }

    #[test]
    fn chunk_markdown_splits_oversized_sections_with_overlap_and_utf8_safety() {
        // Oversized multi-paragraph section
        let p1 = "Alpha paragraph describing the first subsystem in clear detail.";
        let p2 = "Beta paragraph describing the second subsystem in clear detail.";
        let p3 = "Gamma paragraph describing the third subsystem in clear detail.";
        let md = format!("# Guide\n\n{p1}\n\n{p2}\n\n{p3}");

        let chunks = chunk_markdown(&md, 95, 25);
        assert!(
            chunks.len() >= 3,
            "expected at least 3 chunks, got {}: {chunks:?}",
            chunks.len()
        );
        for c in &chunks {
            assert_eq!(c.heading, "Guide");
            assert!(
                c.content.len() <= 95,
                "chunk exceeded max length: {} > 95 ({:?})",
                c.content.len(),
                c.content
            );
        }
        // Second chunk should carry overlap text from the end of p1 alongside p2.
        assert!(chunks[1].content.contains("Beta paragraph"));
        assert!(chunks[1].content.contains("detail."));

        // Oversized single paragraph with multi-byte UTF-8 characters (Japanese + emoji)
        let multibyte = "日本語のテスト文字列🚀".repeat(20);
        let utf8_chunks = chunk_markdown(&format!("# UTF8\n\n{multibyte}"), 60, 15);
        assert!(utf8_chunks.len() > 2);
        for c in &utf8_chunks {
            assert_eq!(c.heading, "UTF8");
            assert!(!c.content.is_empty());
        }
    }

    #[test]
    fn sanitize_fts_query_handles_punctuation_operators_and_unicode() {
        assert_eq!(
            sanitize_fts_query("sqlite fts5: bm25(heading) -NOT foo_bar!"),
            Some(
                "\"sqlite\" OR \"fts5\" OR \"bm25\" OR \"heading\" OR \"NOT\" OR \"foo_bar\""
                    .into()
            )
        );
        assert_eq!(
            sanitize_fts_query("rust RUST rust"),
            Some("\"rust\"".into())
        );
        assert_eq!(
            sanitize_fts_query("C++ / async-trait? \"quotes\" *wildcard*"),
            Some("\"C\" OR \"async\" OR \"trait\" OR \"quotes\" OR \"wildcard\"".into())
        );
        assert_eq!(
            sanitize_fts_query("日本語 _id_42"),
            Some("\"日本語\" OR \"_id_42\"".into())
        );
        assert_eq!(sanitize_fts_query("   --- !!! ??? \"\"\"   "), None);
    }

    #[tokio::test]
    async fn sqlite_fts5_upsert_query_list_delete_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        // 1. Add a global note
        let add_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some(
                    "# Lifetimes\n\nBorrow checker validates references.\n\n## Elision\n\nCompiler infers common lifetime patterns.".into(),
                ),
                title: Some("Rust Lifetimes".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(add_res.contains("Stored knowledge note"));
        assert!(add_res.contains("2 chunk(s)"));

        // 2. Re-adding identical content skips re-indexing
        let dup_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some(
                    "# Lifetimes\n\nBorrow checker validates references.\n\n## Elision\n\nCompiler infers common lifetime patterns.".into(),
                ),
                title: Some("Rust Lifetimes".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(dup_res.contains("unchanged"));

        // 3. Add a workspace-scoped note in another collection
        let ws_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("ops".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: Some(
                    "# Deployment\n\nRun systemd daemon-reload before restarting services.".into(),
                ),
                title: Some("Deploy Checklist".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(ws_res.contains("scope: workspace"));

        // 4. Query across both scopes (scope = None) with punctuation-heavy input
        let q_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("elision: lifetime??? (NOT broken)".into()),
                collection: None,
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q_res.contains("[rust | Rust Lifetimes > Lifetimes > Elision]"));
        assert!(q_res.contains("bm25:"));
        assert!(q_res.contains("note:rust-lifetimes"));

        // 5. Scope filtering: global-only should NOT see workspace note
        let q_global = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("systemd deployment".into()),
                collection: None,
                scope: Some(KnowledgeScope::Global),
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q_global.contains("No matching knowledge chunks found."));

        // Workspace-only SHOULD find it
        let q_ws = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("systemd deployment".into()),
                collection: Some("ops".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q_ws.contains("[ops | Deploy Checklist > Deployment]"));

        // 6. List with no collection (and whitespace-only collection) returns compact collection summary
        // Add a second source to `rust` (global) and a workspace-scoped `rust` source to exercise
        // GROUP BY aggregation, plural "N sources", and same-name cross-scope grouping.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("# Ownership\n\nEach value has a single owner.".into()),
                title: Some("Rust Ownership".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: Some("# Crate Layout\n\nWorkspace-specific module notes.".into()),
                title: Some("Workspace Rust".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();

        for blank_col in [None, Some("   ".into())] {
            let list_summary = Tool::execute(
                KnowledgeArgs {
                    action: KnowledgeAction::List,
                    query: None,
                    collection: blank_col,
                    scope: None,
                    content: None,
                    title: None,
                    target: None,
                    id: None,
                    limit: None,
                },
                &ctx,
            )
            .await
            .unwrap();
            assert!(list_summary.contains("Knowledge collections (4 sources, 5 chunks):"));
            assert!(list_summary.contains("- [ops | workspace] 1 source, 1 chunk"));
            assert!(list_summary.contains("- [rust | global] 2 sources, 3 chunks"));
            assert!(list_summary.contains("- [rust | workspace] 1 source, 1 chunk"));
            assert!(!list_summary.contains("Rust Lifetimes"));
            assert!(!list_summary.contains("note:rust-lifetimes"));
            assert!(list_summary.contains("Pass `collection`"));
        }

        // 6b. Summary respects scope filter
        let global_summary = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                query: None,
                collection: None,
                scope: Some(KnowledgeScope::Global),
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(global_summary.contains("Knowledge collections (2 sources, 3 chunks):"));
        assert!(global_summary.contains("- [rust | global] 2 sources, 3 chunks"));
        assert!(!global_summary.contains("[ops | workspace]"));
        assert!(!global_summary.contains("[rust | workspace]"));

        // 6c. List with collection returns individual sources in that collection
        let list_rust = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                query: None,
                collection: Some("rust".into()),
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(list_rust.contains("Indexed knowledge sources (3):"));
        assert!(list_rust.contains("Rust Lifetimes"));
        assert!(list_rust.contains("Rust Ownership"));
        assert!(list_rust.contains("Workspace Rust"));
        assert!(list_rust.contains("2 chunks"));
        assert!(list_rust.contains("note:rust-lifetimes"));
        assert!(!list_rust.contains("Deploy Checklist"));

        // 7. Delete global note by deterministic ID and verify FTS5 cascade + integrity
        let rust_id = deterministic_source_id("rust", "", "note:rust-lifetimes");
        let rm_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                query: None,
                collection: None,
                scope: None,
                content: None,
                title: None,
                target: None,
                id: Some(rust_id),
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(rm_res.contains("Removed knowledge source"));

        let after_rm = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("elision lifetime".into()),
                collection: None,
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(after_rm.contains("No matching knowledge chunks found."));

        // Clean up the extra `rust` sources before verifying empty state
        let rm_rust = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                query: None,
                collection: Some("rust".into()),
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(rm_rust.contains("Removed 2 knowledge source(s)"));

        // 8. Delete remaining collection respecting scope
        let rm_col = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                query: None,
                collection: Some("ops".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(rm_col.contains("Removed 1 knowledge source(s)"));

        // Verify empty collection summary message after deleting all sources
        let empty_summary = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                query: None,
                collection: None,
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(empty_summary, "No indexed knowledge sources found.");

        // Verify FTS5 index integrity after deletes
        let conn = open_knowledge_db(&ctx.config.knowledge).unwrap();
        conn.execute(
            "INSERT INTO knowledge_fts(knowledge_fts) VALUES('integrity-check')",
            [],
        )
        .unwrap();
    }

    #[tokio::test]
    async fn knowledge_uses_separate_db_and_does_not_touch_archon_db() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        let custom_db = ctx.root.join("nested").join("kb").join("custom.db");
        ctx.config.knowledge.db_path = custom_db.to_string_lossy().into_owned();

        // Pre-create archon.db in history_dir to verify knowledge never adds tables to it.
        let archon_conn = crate::db::open_archon_db(&ctx.config.app.history_dir).unwrap();
        drop(archon_conn);

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("arch".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("# Decoupling\n\nKnowledge lives in its own SQLite file.".into()),
                title: Some("Separate DB".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();

        assert!(
            custom_db.is_file(),
            "expected knowledge DB to be created at {}",
            custom_db.display()
        );

        let q = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("decoupling sqlite".into()),
                collection: Some("arch".into()),
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q.contains("[arch | Separate DB > Decoupling]"));

        // Confirm archon.db has no knowledge_* tables.
        let archon_conn = crate::db::open_archon_db(&ctx.config.app.history_dir).unwrap();
        let count: i64 = archon_conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'knowledge_%'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 0, "archon.db should not contain knowledge_* tables");
    }

    #[tokio::test]
    async fn ingest_local_file_and_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);
        let docs_dir = ctx.root.join("docs");
        std::fs::create_dir_all(&docs_dir).unwrap();
        std::fs::write(
            docs_dir.join("setup.md"),
            "# Setup Guide\n\nInstall Rust via rustup.\n",
        )
        .unwrap();
        std::fs::write(
            docs_dir.join("faq.md"),
            "# FAQ\n\nArchon uses SQLite FTS5 for zero-daemon local search.\n",
        )
        .unwrap();

        // Ingest single file
        let file_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                query: None,
                collection: Some("docs".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: None,
                title: None,
                target: Some("docs/setup.md".into()),
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(file_res.contains("Ingested file into 'docs'"));
        assert!(file_res.contains("Setup Guide"));

        // Ingest directory (setup.md should be unchanged, faq.md newly indexed)
        let dir_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                query: None,
                collection: Some("docs".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: None,
                title: None,
                target: Some("docs".into()),
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(dir_res.contains("1 indexed"));
        assert!(dir_res.contains("1 unchanged"));

        let q = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("zero daemon sqlite".into()),
                collection: Some("docs".into()),
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q.contains("[docs | FAQ]"));
        assert!(q.contains("docs/faq.md"));
    }

    #[tokio::test]
    async fn bm25_weights_heading_matches_above_body_only_matches() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("guide".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some(
                    "# Overview\n\nThis section mentions quasar once in the body.".into(),
                ),
                title: Some("Body Match".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("guide".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("# Quasar\n\nDetailed documentation about radio sources.".into()),
                title: Some("Heading Match".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx,
        )
        .await
        .unwrap();

        let q = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("quasar".into()),
                collection: Some("guide".into()),
                scope: None,
                content: None,
                title: None,
                target: None,
                id: None,
                limit: Some(2),
            },
            &ctx,
        )
        .await
        .unwrap();

        let heading_pos = q
            .find("Heading Match")
            .expect("Heading Match should appear");
        let body_pos = q.find("Body Match").expect("Body Match should appear");
        assert!(
            heading_pos < body_pos,
            "expected heading match to rank before body-only match:\n{q}"
        );
    }

    #[test]
    fn positional_keys_support_manual_hash_invocation() {
        let (call, _) =
            crate::tools::parse_manual_tool_call("knowledge query \"fts5 bm25\" docs").unwrap();
        assert_eq!(call.function.name, "knowledge");
        assert_eq!(call.function.arguments["action"], "query");
        assert_eq!(call.function.arguments["query"], "fts5 bm25");
        assert_eq!(call.function.arguments["collection"], "docs");

        let (call, _) =
            crate::tools::parse_manual_tool_call("knowledge add notes \"hello world\" \"My Note\"")
                .unwrap();
        assert_eq!(call.function.arguments["action"], "add");
        assert_eq!(call.function.arguments["collection"], "notes");
        assert_eq!(call.function.arguments["content"], "hello world");
        assert_eq!(call.function.arguments["title"], "My Note");

        let (call, _) =
            crate::tools::parse_manual_tool_call("knowledge ingest docs README.md").unwrap();
        assert_eq!(call.function.arguments["action"], "ingest");
        assert_eq!(call.function.arguments["collection"], "docs");
        assert_eq!(call.function.arguments["target"], "README.md");

        let (call, _) = crate::tools::parse_manual_tool_call("knowledge").unwrap();
        assert_eq!(call.function.arguments["action"], "list");
    }

    #[tokio::test]
    async fn load_collection_catalog_is_readonly_and_merges_scopes() {
        let tmp = tempfile::tempdir().unwrap();
        let nested_db = tmp.path().join("nonexistent_dir").join("knowledge.db");
        let settings = KnowledgeSettings {
            db_path: nested_db.to_string_lossy().into_owned(),
            ..KnowledgeSettings::default()
        };

        // Missing DB must return empty without creating directories or files.
        assert!(load_collection_catalog(&settings, "/ws/a").is_empty());
        assert!(!nested_db.exists());
        assert!(!nested_db.parent().unwrap().exists());

        // An uninitialized SQLite file without the schema must gracefully return empty.
        let empty_db = tmp.path().join("empty.db");
        drop(Connection::open(&empty_db).unwrap());
        let empty_settings = KnowledgeSettings {
            db_path: empty_db.to_string_lossy().into_owned(),
            ..KnowledgeSettings::default()
        };
        assert!(load_collection_catalog(&empty_settings, "/ws/a").is_empty());

        // Populate a real WAL-mode knowledge.db via the tool across scopes and workspaces.
        let mut ctx_a = test_ctx(&tmp);
        let ws_a = ctx_a.config.workspace_key();
        let db_path = ctx_a.config.knowledge.db_path.clone();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("image-gen".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("Krea2 Turbo defaults.".into()),
                title: Some("Krea2".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_a,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("coder".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("Global Rust tip.".into()),
                title: Some("Global Tip".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_a,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("coder".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: Some("Workspace-specific tip.".into()),
                title: Some("Workspace Tip".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_a,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("archon-implementation".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: Some("KV cache invariant.".into()),
                title: Some("KV Cache".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_a,
        )
        .await
        .unwrap();

        // Add a workspace-scoped collection belonging to a different workspace.
        let mut ctx_b = test_ctx(&tmp);
        ctx_b.config.knowledge.db_path = db_path;
        ctx_b.config.workspace = Some("/other/workspace".into());
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("other-proj".into()),
                scope: Some(KnowledgeScope::Workspace),
                content: Some("Private to workspace B.".into()),
                title: Some("Other".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_b,
        )
        .await
        .unwrap();

        let catalog = load_collection_catalog(&ctx_a.config.knowledge, &ws_a);
        assert_eq!(
            catalog,
            vec![
                KnowledgeCollectionEntry {
                    name: "archon-implementation".into(),
                    has_global: false,
                    has_workspace: true,
                },
                KnowledgeCollectionEntry {
                    name: "coder".into(),
                    has_global: true,
                    has_workspace: true,
                },
                KnowledgeCollectionEntry {
                    name: "image-gen".into(),
                    has_global: true,
                    has_workspace: false,
                },
            ]
        );
        assert_eq!(catalog[0].scope_label(), "workspace");
        assert_eq!(catalog[1].scope_label(), "global, workspace");
        assert_eq!(catalog[2].scope_label(), "global");

        // Adding another source to an existing collection produces an identical catalog.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("image-gen".into()),
                scope: Some(KnowledgeScope::Global),
                content: Some("Second note on LoRA strengths.".into()),
                title: Some("LoRA".into()),
                target: None,
                id: None,
                limit: None,
            },
            &ctx_a,
        )
        .await
        .unwrap();
        let catalog_after = load_collection_catalog(&ctx_a.config.knowledge, &ws_a);
        assert_eq!(catalog_after, catalog);

        // `reload_knowledge_collections` respects `prompt_collections = false`.
        ctx_a.config.knowledge.prompt_collections = true;
        ctx_a.config.reload_knowledge_collections();
        assert_eq!(ctx_a.config.knowledge_collections, catalog);

        ctx_a.config.knowledge.prompt_collections = false;
        ctx_a.config.reload_knowledge_collections();
        assert!(ctx_a.config.knowledge_collections.is_empty());
    }
}
