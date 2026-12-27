//! Minimal, zero-daemon local knowledge tool backed by a dedicated SQLite FTS5 BM25 database (`knowledge.db`).

use super::{
    AsyncTool, ToolContext, ToolMeta,
    browser::{CaptureMode, capture_url_for_pin},
    executor::utils::fs::{FileOutcome, read_text_file_inspected},
};
use crate::config::{KnowledgeSettings, format_tilde_path};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, params, params_from_iter, types::Value as SqlValue,
};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt::Write as _,
    path::Path,
};

const DEFAULT_QUERY_LIMIT: usize = 6;
const MAX_QUERY_LIMIT: usize = 20;
/// Maximum number of chunks returned from any single knowledge source in an
/// explicit `knowledge:query` call so one large document cannot crowd out other
/// matching sources.
const MAX_QUERY_CHUNKS_PER_SOURCE: usize = 2;
/// Maximum number of already-inlined source pointers returned when an explicit
/// `knowledge:query` matches only sources already inlined earlier in the session.
const MAX_INLINED_FALLBACK_POINTERS: usize = 4;
const MAX_FILE_BYTES: u64 = 1_048_576; // 1 MiB
const MAX_DIR_FILES: usize = 200;
const MAX_AUTO_TITLE_CHARS: usize = 80;
/// Default combined byte budget for pinned playbooks inlined in briefs/prompts.
pub const DEFAULT_MAX_PINNED_BRIEF_BYTES: usize = 32_768;
/// Default maximum number of source titles shown in a working-knowledge brief.
pub const DEFAULT_MAX_TOOL_BRIEF_SOURCES: usize = 50;
/// Default maximum number of unpinned source titles shown in `<archon_knowledge>`.
pub const DEFAULT_MAX_ARCHON_BRIEF_SOURCES: usize = 30;
/// Maximum number of pinned playbook sources whose bodies are inlined in a brief.
const MAX_TOOL_BRIEF_PINNED_SOURCES: usize = 8;
/// Minimum remaining byte budget required to attempt rendering another pinned
/// playbook body or outline fallback.
const MIN_PINNED_ENTRY_BUDGET_BYTES: usize = 40;
/// Maximum bytes spent on a single outline fallback when a pinned playbook
/// exceeds the available brief budget.
const MAX_OUTLINE_FALLBACK_BYTES: usize = 2048;
/// Floor (in bytes) when scaling the pinned brief budget against small model
/// `max_tool_output_size` limits.
const MIN_PINNED_BRIEF_BYTES_FLOOR: usize = 1024;
/// Maximum number of FTS5 hits attached to a failing tool output.
const MAX_ERROR_HINT_HITS: usize = 2;
/// Candidate pool fetched from FTS5 before applying the error precision gate.
const MAX_ERROR_HINT_CANDIDATES: usize = 6;
/// Maximum number of distinctive error tokens forwarded to FTS5.
const MAX_ERROR_HINT_TOKENS: usize = 16;
/// Maximum byte budget per chunk snippet attached to a failing tool output.
const MAX_ERROR_HINT_CHARS: usize = 500;
/// Maximum number of FTS5 hits attached by argument-aware `lookup_on_use`.
const MAX_USE_HINT_HITS: usize = 2;
/// Candidate pool fetched from FTS5 before precision + session-dedup filtering.
const MAX_USE_HINT_CANDIDATES: usize = 8;
/// Maximum number of distinctive argument tokens forwarded to FTS5.
const MAX_USE_HINT_TOKENS: usize = 12;
/// Maximum byte budget per chunk snippet attached by `lookup_on_use`.
const MAX_USE_HINT_CHARS: usize = 450;
/// Maximum cumulative bytes of JSON string values inspected for `lookup_on_use`.
const MAX_ARG_SCAN_BYTES: usize = 4096;
/// Individual JSON string values longer than this are skipped by `lookup_on_use`
/// (e.g. large file bodies in `create_file`/`edit_file`).
const MAX_ARG_STRING_BYTES: usize = 2048;

/// Conversational English filler words stripped from user/model `knowledge:query`
/// FTS5 `OR` expressions when more distinctive terms are present (falling back
/// to the full token list if every token in the query is a stop word).
const QUERY_STOP_WORDS: &[&str] = &[
    "a", "about", "an", "are", "as", "at", "be", "been", "by", "can", "could", "did", "do", "does",
    "for", "from", "has", "have", "how", "in", "into", "is", "it", "its", "my", "of", "on",
    "should", "that", "the", "their", "there", "these", "they", "this", "those", "to", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "with", "would", "you", "your",
];

/// High-frequency English and generic CLI/error words stripped from automated
/// error-triggered FTS5 queries so `OR` lookups don't produce noisy matches.
const ERROR_QUERY_STOP_WORDS: &[&str] = &[
    "about",
    "after",
    "again",
    "all",
    "already",
    "also",
    "and",
    "any",
    "are",
    "bad",
    "been",
    "before",
    "being",
    "between",
    "but",
    "call",
    "called",
    "can",
    "cannot",
    "cant",
    "check",
    "code",
    "command",
    "could",
    "did",
    "does",
    "done",
    "due",
    "end",
    "err",
    "error",
    "errors",
    "exit",
    "expected",
    "fail",
    "failed",
    "failing",
    "failure",
    "file",
    "files",
    "for",
    "found",
    "from",
    "get",
    "got",
    "has",
    "have",
    "help",
    "here",
    "into",
    "invalid",
    "its",
    "line",
    "lines",
    "message",
    "missing",
    "more",
    "must",
    "new",
    "none",
    "not",
    "note",
    "now",
    "off",
    "one",
    "only",
    "out",
    "output",
    "path",
    "please",
    "process",
    "returned",
    "run",
    "running",
    "see",
    "set",
    "should",
    "some",
    "status",
    "stderr",
    "stdout",
    "still",
    "such",
    "target",
    "terminated",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "tool",
    "try",
    "unable",
    "unexpected",
    "unknown",
    "use",
    "used",
    "using",
    "value",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "without",
    "would",
    "you",
    "your",
];

pub struct Tool;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeAction {
    /// Full-text search indexed knowledge via SQLite FTS5 BM25 ranking. Use directly for lookups — do not call `list` before or alongside `query`.
    Query,
    /// Read a knowledge source verbatim by `id` (or `collection` + `title`), optionally filtered to a Markdown `section` heading or 1-based line range (`start_line`/`end_line`).
    Get,
    /// Store a note, lesson, or document directly into a collection (set `pinned: true` for tool playbooks).
    Add,
    /// Partially update an existing knowledge source in place by `id` (toggling `pinned`, renaming `title`, changing `kind` or `collection`, or replacing `content` with automatic re-indexing). Only provided fields are modified.
    Update,
    /// Index a local file, directory, or HTTP(S) URL into a collection.
    Ingest,
    /// Only for explicit inventory, curation, or finding IDs to `update` or `remove` (not for lookups). Without `collection`, returns a compact per-collection summary; pass `collection` to list its individual sources.
    #[default]
    List,
    /// Remove a source by ID, or remove all sources in a collection.
    Remove,
}

/// Classification of a knowledge source used to prioritize concise lessons and
/// pinned playbooks above bulk ingested documentation in working-knowledge
/// briefs and error hints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeKind {
    /// General curated note (default for `add`).
    #[default]
    Note,
    /// Distilled troubleshooting lesson or gotcha (Symptom -> Cause -> Fix).
    Lesson,
    /// Ingested reference document, file, or web page (default for `ingest`).
    Doc,
}

impl KnowledgeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Lesson => "lesson",
            Self::Doc => "doc",
        }
    }

    #[must_use]
    pub fn from_db(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "lesson" => Self::Lesson,
            "doc" => Self::Doc,
            _ => Self::Note,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct KnowledgeArgs {
    /// Operation to perform: `query`, `get`, `add`, `update`, `ingest`, `list`, or `remove`. Use `query` directly for lookups, `get` to read a specific source verbatim, and `update` to modify an existing source by `id` in place; reserve `list` for explicit inventory, curation, or finding IDs to `update` or `remove`.
    pub action: KnowledgeAction,
    /// Search query string (required for `query`).
    #[serde(default)]
    pub query: Option<String>,
    /// Collection name (required for `add` and `ingest`; optional filter for `query`, `get`, and `remove`; optional new collection for `update`; for `list`, omit for a compact collection summary or specify to list individual sources in that collection).
    #[serde(default)]
    pub collection: Option<String>,
    /// Source kind (only `note`, `lesson`, or `doc`): `note` (default for `add`; combine with `pinned: true` for tool playbooks), `lesson` (prioritized gotcha/fix), or `doc` (default for `ingest`). Also accepted as an optional filter for `query` and `list`, or as an updated kind for `update`.
    #[serde(default)]
    pub kind: Option<KnowledgeKind>,
    /// Pin this source so it surfaces as a tool working-knowledge playbook/brief and receives a ranking boost in error hints. Leave `false` (default for `add`/`ingest`) unless the user explicitly asks to pin it or it is truly essential always-loaded guidance (for `update`, set `true` or `false` to pin/unpin).
    #[serde(default)]
    pub pinned: Option<bool>,
    /// Entry body text (required for `add`; optional replacement body for `update`).
    #[serde(default)]
    pub content: Option<String>,
    /// Optional title for `add` or `ingest` (defaults to heading, page title, filename, or first line), exact title lookup for `get`, or updated title for `update`.
    #[serde(default)]
    pub title: Option<String>,
    /// Local file path, directory path, or HTTP(S) URL to index (required for `ingest`).
    #[serde(default, alias = "path", alias = "url", alias = "source")]
    pub target: Option<String>,
    /// Source ID to read (`get`), update (`update`), or delete (`remove`).
    #[serde(default)]
    pub id: Option<String>,
    /// Optional Markdown heading filter for `get` (e.g. `"Prompting"` or `"## Prompting"`). Returns that section through the next equal-or-higher heading.
    #[serde(default)]
    pub section: Option<String>,
    /// Optional 1-based inclusive starting line number for `get` pagination.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-based inclusive ending line number for `get` pagination.
    #[serde(default)]
    pub end_line: Option<usize>,
    /// Maximum number of chunks to return for `query` (default: 6, max: 20).
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Chunk {
    heading: String,
    content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpsertOutcome {
    Indexed {
        chunks: usize,
        kind: KnowledgeKind,
        pinned: bool,
    },
    MetadataUpdated {
        kind: KnowledgeKind,
        pinned: bool,
    },
    Unchanged,
}

#[derive(Debug, Clone)]
struct QueryHit {
    source_id: String,
    collection: String,
    title: String,
    heading: String,
    locator: String,
    content: String,
    score: f64,
    kind: KnowledgeKind,
    pinned: bool,
}

/// Session-snapshotted pinned playbook source for KV-cache-stable
/// `<tool_playbooks>` system-prompt injection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedPlaybookDoc {
    pub id: String,
    pub collection: String,
    pub title: String,
    pub kind: KnowledgeKind,
    pub body: String,
}

/// Compact title-index entry for a source in Archon's general working-knowledge
/// snapshot (`<archon_knowledge>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchonBriefTitle {
    pub id: String,
    pub collection: String,
    pub title: String,
    pub kind: KnowledgeKind,
    pub pinned: bool,
}

/// Session-snapshotted general working knowledge for Archon itself for
/// KV-cache-stable `<archon_knowledge>` system-prompt injection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchonKnowledgeSnapshot {
    pub collections: Vec<String>,
    pub pinned: Vec<PinnedPlaybookDoc>,
    pub titles: Vec<ArchonBriefTitle>,
    pub total_titles: usize,
}

/// Coverage metadata for `<archon_knowledge>` prompt rendering.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArchonPromptCoverage {
    /// All pinned source IDs rendered in `<archon_knowledge>` (full or outline),
    /// used to avoid rendering the same source again in `<tool_playbooks>`.
    pub rendered_source_ids: Vec<String>,
    /// Pinned source IDs whose full bodies were inlined verbatim (for
    /// `session.injected_knowledge_sources` deduplication).
    pub inlined_source_ids: Vec<String>,
    /// Combined pinned-body/outline bytes spent while rendering `<archon_knowledge>`.
    pub used_bytes: usize,
}

/// Rendered working-knowledge brief for a tool plus the source IDs whose
/// bodies were inlined (so subsequent per-session lookups skip duplicating them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolBriefOutput {
    pub text: String,
    pub inlined_source_ids: Vec<String>,
    /// Total pinned-body/outline bytes spent while rendering this brief.
    pub inlined_bytes: usize,
}

/// Result of surfacing read-only working-knowledge briefs for a batch of newly
/// loaded or enabled tools.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedToolBriefs {
    /// Formatted briefs joined with `\n\n` (empty when no briefs were produced).
    pub text: String,
    /// Pinned source IDs whose full bodies were inlined in `text` (for
    /// session-wide dedup across `load_tools`, `/tools +`, `brief_on_use`,
    /// `lookup_on_use`, and `knowledge:query`).
    pub inlined_source_ids: Vec<String>,
    /// Tool names for which a working-knowledge brief was actually surfaced
    /// (for `briefed_knowledge_tools` so `brief_on_use` does not duplicate it).
    pub briefed_tools: Vec<String>,
}

/// Rendered argument-matched working-knowledge hints for a tool invocation
/// plus the source IDs injected (for per-session deduplication).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolUseHints {
    pub text: String,
    pub source_ids: Vec<String>,
}

#[derive(Debug, Clone)]
struct SourceSummary {
    id: String,
    collection: String,
    title: String,
    locator: String,
    updated_at: String,
    chunk_count: i64,
    kind: KnowledgeKind,
    pinned: bool,
}

#[derive(Debug, Clone)]
pub struct CollectionSummary {
    pub collection: String,
    pub source_count: i64,
    pub chunk_count: i64,
}

/// Compact entry representing an indexed knowledge collection for system-prompt
/// catalog injection. Intentionally omits source/chunk counts so routine writes
/// to an existing collection never alter the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnowledgeCollectionEntry {
    pub name: String,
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

pub(crate) fn sha256_hex(data: &[u8]) -> String {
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
             updated_at TEXT NOT NULL,
             kind TEXT NOT NULL DEFAULT 'note',
             pinned INTEGER NOT NULL DEFAULT 0,
             raw_content TEXT NOT NULL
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
    kind: Option<KnowledgeKind>,
    default_kind: KnowledgeKind,
    pinned: Option<bool>,
    chunk_chars: usize,
    chunk_overlap: usize,
) -> Result<UpsertOutcome> {
    let content_hash = sha256_hex(content.as_bytes());

    let existing: Option<(String, String, i64, String)> = conn
        .query_row(
            "SELECT content_hash, kind, pinned, title
             FROM knowledge_sources
             WHERE id = ?1",
            params![id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()?;

    let effective_kind = kind.unwrap_or_else(|| {
        existing
            .as_ref()
            .map_or(default_kind, |(_, k, _, _)| KnowledgeKind::from_db(k))
    });
    let effective_pinned =
        pinned.unwrap_or_else(|| existing.as_ref().is_some_and(|(_, _, p, _)| *p != 0));
    let kind_str = effective_kind.as_str();
    let pinned_int = i64::from(effective_pinned);

    if let Some((existing_hash, existing_kind, existing_pinned, existing_title)) = existing
        && existing_hash == content_hash
    {
        if existing_kind == kind_str && existing_pinned == pinned_int && existing_title == title {
            return Ok(UpsertOutcome::Unchanged);
        }
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE knowledge_sources
             SET title = ?1, kind = ?2, pinned = ?3, updated_at = ?4
             WHERE id = ?5",
            params![title, kind_str, pinned_int, now, id],
        )?;
        return Ok(UpsertOutcome::MetadataUpdated {
            kind: effective_kind,
            pinned: effective_pinned,
        });
    }

    let chunks = chunk_markdown(content, chunk_chars, chunk_overlap);
    let now = Utc::now().to_rfc3339();
    let tx = conn.transaction()?;

    tx.execute(
        "DELETE FROM knowledge_chunks WHERE source_id = ?1",
        params![id],
    )?;

    tx.execute(
        "INSERT INTO knowledge_sources (id, collection, scope, title, locator, content_hash, updated_at, kind, pinned, raw_content)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(id) DO UPDATE SET
             collection = excluded.collection,
             scope = excluded.scope,
             title = excluded.title,
             locator = excluded.locator,
             content_hash = excluded.content_hash,
             updated_at = excluded.updated_at,
             kind = excluded.kind,
             pinned = excluded.pinned,
             raw_content = excluded.raw_content",
        params![
            id,
            collection,
            scope,
            title,
            locator,
            content_hash,
            now,
            kind_str,
            pinned_int,
            content
        ],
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
    Ok(UpsertOutcome::Indexed {
        chunks: chunks.len(),
        kind: effective_kind,
        pinned: effective_pinned,
    })
}

// ---------------------------------------------------------------------------
// FTS5 Query Sanitization & Search
// ---------------------------------------------------------------------------

/// Sanitizes a user search string into a safe FTS5 `MATCH` expression by
/// extracting alphanumeric/underscore tokens, stripping conversational stop
/// words when more specific tokens remain, quoting each token, and joining
/// them with `OR` so arbitrary punctuation or operators never cause FTS5
/// syntax errors.
pub(crate) fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut all_quoted = Vec::new();
    let mut filtered_quoted = Vec::new();
    let mut seen = HashSet::new();
    let mut current = String::new();

    let mut push_token = |tok: &mut String| {
        if tok.is_empty() {
            return;
        }
        let key = tok.to_lowercase();
        if seen.insert(key.clone()) {
            let quoted = format!("\"{tok}\"");
            if !QUERY_STOP_WORDS.contains(&key.as_str()) {
                filtered_quoted.push(quoted.clone());
            }
            all_quoted.push(quoted);
        }
        tok.clear();
    };

    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else {
            push_token(&mut current);
        }
    }
    push_token(&mut current);

    let chosen = if filtered_quoted.is_empty() {
        all_quoted
    } else {
        filtered_quoted
    };

    if chosen.is_empty() {
        None
    } else {
        Some(chosen.join(" OR "))
    }
}

enum SourceIdFilter<'a> {
    Exclude(&'a HashSet<String>),
    Only(&'a HashSet<String>),
}

#[allow(clippy::too_many_arguments)]
fn query_chunks(
    conn: &Connection,
    fts_expr: &str,
    collection: Option<&str>,
    kind: Option<KnowledgeKind>,
    source_filter: SourceIdFilter<'_>,
    max_per_source: usize,
    limit: usize,
) -> Result<Vec<QueryHit>> {
    if limit == 0 || max_per_source == 0 {
        return Ok(Vec::new());
    }
    let collection_filter = collection.unwrap_or("");
    let kind_filter = kind.map_or("", KnowledgeKind::as_str);

    let (source_op, raw_ids) = match source_filter {
        SourceIdFilter::Exclude(ids) => ("NOT IN", ids),
        SourceIdFilter::Only(ids) => {
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            ("IN", ids)
        }
    };

    let mut filter_ids: Vec<&str> = raw_ids.iter().map(String::as_str).collect();
    filter_ids.sort_unstable();
    filter_ids.truncate(MAX_SQL_EXCLUDE_SOURCE_IDS);

    let source_clause = if filter_ids.is_empty() {
        String::new()
    } else {
        let placeholders = (0..filter_ids.len())
            .map(|i| format!("?{}", 4 + i))
            .collect::<Vec<_>>()
            .join(", ");
        format!("\n              AND s.id {source_op} ({placeholders})")
    };
    let max_per_source_idx = 4 + filter_ids.len();
    let limit_idx = max_per_source_idx + 1;

    let sql = format!(
        "WITH matched AS (
             SELECT
                 s.id AS source_id,
                 s.collection,
                 s.title,
                 c.heading,
                 s.locator,
                 c.content,
                 bm25(knowledge_fts, 2.0, 1.0) AS score,
                 s.kind,
                 s.pinned,
                 (bm25(knowledge_fts, 2.0, 1.0)
                  - CASE WHEN s.kind = 'lesson' THEN 0.75 ELSE 0.0 END) AS rank_score,
                 c.id AS chunk_id
             FROM knowledge_fts
             JOIN knowledge_chunks c ON c.id = knowledge_fts.rowid
             JOIN knowledge_sources s ON s.id = c.source_id
             WHERE knowledge_fts MATCH ?1
               AND (?2 = '' OR s.collection = ?2)
               AND (?3 = '' OR s.kind = ?3){source_clause}
         ),
         ranked AS (
             SELECT
                 source_id,
                 collection,
                 title,
                 heading,
                 locator,
                 content,
                 score,
                 kind,
                 pinned,
                 rank_score,
                 chunk_id,
                 ROW_NUMBER() OVER (
                     PARTITION BY source_id
                     ORDER BY rank_score ASC, chunk_id ASC
                 ) AS source_rank
             FROM matched
         )
         SELECT
             source_id,
             collection,
             title,
             heading,
             locator,
             content,
             score,
             kind,
             pinned
         FROM ranked
         WHERE source_rank <= ?{max_per_source_idx}
         ORDER BY rank_score ASC, chunk_id ASC
         LIMIT ?{limit_idx}"
    );

    let mut bound: Vec<SqlValue> = Vec::with_capacity(5 + filter_ids.len());
    bound.push(SqlValue::from(fts_expr.to_string()));
    bound.push(SqlValue::from(collection_filter.to_string()));
    bound.push(SqlValue::from(kind_filter.to_string()));
    for id in filter_ids {
        bound.push(SqlValue::from(id.to_string()));
    }
    bound.push(SqlValue::from(max_per_source as i64));
    bound.push(SqlValue::from(limit as i64));

    let mut stmt = conn.prepare(&sql)?;
    let hits = stmt
        .query_map(params_from_iter(bound), |row| {
            let kind_raw: String = row.get(7)?;
            let pinned_int: i64 = row.get(8)?;
            Ok(QueryHit {
                source_id: row.get(0)?,
                collection: row.get(1)?,
                title: row.get(2)?,
                heading: row.get(3)?,
                locator: row.get(4)?,
                content: row.get(5)?,
                score: row.get(6)?,
                kind: KnowledgeKind::from_db(&kind_raw),
                pinned: pinned_int != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(hits)
}

/// Formats a compact pointer-list fallback for `knowledge(action: "query")` when
/// every matching chunk belongs to a source already inlined in full earlier in
/// this session.
fn format_inlined_only_query_pointers(hits: &[QueryHit]) -> String {
    let mut out = String::from(
        "No new knowledge chunks found. Matching source(s) already inlined earlier in this session:\n",
    );
    for hit in hits {
        let header = format_hit_header(hit);
        let meta_tag = format_source_meta_tag(hit.kind, hit.pinned);
        let _ = writeln!(
            out,
            "- {} (id: {}{meta_tag}) — refer to the earlier brief/playbook or call `knowledge(action: \"get\", id: \"{}\")` to re-read.",
            header, hit.source_id, hit.source_id
        );
    }
    out.trim_end().to_string()
}

fn list_sources(
    conn: &Connection,
    collection: Option<&str>,
    kind: Option<KnowledgeKind>,
) -> Result<Vec<SourceSummary>> {
    let collection_filter = collection.unwrap_or("");
    let kind_filter = kind.map_or("", KnowledgeKind::as_str);

    let mut stmt = conn.prepare(
        "SELECT
             s.id,
             s.collection,
             s.title,
             s.locator,
             s.updated_at,
             COUNT(c.id) AS chunk_count,
             s.kind,
             s.pinned
         FROM knowledge_sources s
         LEFT JOIN knowledge_chunks c ON c.source_id = s.id
         WHERE (?1 = '' OR s.collection = ?1)
           AND (?2 = '' OR s.kind = ?2)
         GROUP BY s.id
         ORDER BY s.pinned DESC, (s.kind = 'lesson') DESC, s.updated_at DESC, s.collection ASC, s.title ASC",
    )?;

    let rows = stmt
        .query_map(params![collection_filter, kind_filter], |row| {
            let kind_raw: String = row.get(6)?;
            let pinned_int: i64 = row.get(7)?;
            Ok(SourceSummary {
                id: row.get(0)?,
                collection: row.get(1)?,
                title: row.get(2)?,
                locator: row.get(3)?,
                updated_at: row.get(4)?,
                chunk_count: row.get(5)?,
                kind: KnowledgeKind::from_db(&kind_raw),
                pinned: pinned_int != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(rows)
}

fn list_collections(conn: &Connection) -> Result<Vec<CollectionSummary>> {
    let mut stmt = conn.prepare(
        "SELECT
             s.collection,
             COUNT(DISTINCT s.id) AS source_count,
             COUNT(c.id) AS chunk_count
         FROM knowledge_sources s
         LEFT JOIN knowledge_chunks c ON c.source_id = s.id
         GROUP BY s.collection
         ORDER BY s.collection ASC",
    )?;

    let rows = stmt
        .query_map([], |row| {
            Ok(CollectionSummary {
                collection: row.get(0)?,
                source_count: row.get(1)?,
                chunk_count: row.get(2)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(rows)
}

fn open_readonly_knowledge_db(settings: &KnowledgeSettings) -> Option<Connection> {
    let db_path = settings.resolved_db_path();
    if !db_path.is_file() {
        return None;
    }
    match Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    ) {
        Ok(conn) => {
            let _ = conn.execute_batch("PRAGMA busy_timeout = 1000;");
            Some(conn)
        }
        Err(err) => {
            tracing::debug!(
                "Skipping read-only knowledge database open at {}: {err}",
                db_path.display()
            );
            None
        }
    }
}

#[must_use]
pub fn load_collection_summaries(settings: &KnowledgeSettings) -> Vec<CollectionSummary> {
    let Some(conn) = open_readonly_knowledge_db(settings) else {
        return Vec::new();
    };
    list_collections(&conn).unwrap_or_default()
}

#[must_use]
pub fn load_collection_catalog(settings: &KnowledgeSettings) -> Vec<KnowledgeCollectionEntry> {
    let Some(conn) = open_readonly_knowledge_db(settings) else {
        return Vec::new();
    };

    match load_collection_catalog_from_conn(&conn) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(
                "Skipping knowledge collection catalog read from {}: {err}",
                settings.resolved_db_path().display()
            );
            Vec::new()
        }
    }
}

fn load_collection_catalog_from_conn(conn: &Connection) -> Result<Vec<KnowledgeCollectionEntry>> {
    let mut stmt = conn.prepare(
        "SELECT DISTINCT collection
         FROM knowledge_sources
         ORDER BY collection ASC",
    )?;

    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut names = BTreeSet::new();
    for row in rows {
        let collection = row?;
        let trimmed = collection.trim();
        if !trimmed.is_empty() {
            names.insert(trimmed.to_string());
        }
    }

    Ok(names
        .into_iter()
        .map(|name| KnowledgeCollectionEntry { name })
        .collect())
}

// ---------------------------------------------------------------------------
// Per-Tool Working Knowledge Helpers (Read-Only)
// ---------------------------------------------------------------------------

/// Prefix marker used when error-triggered working knowledge hints are
/// appended to a failing tool output.
const TOOL_ERROR_HINT_HEADER_PREFIX: &str = "[Working knowledge match for `";
/// Maximum total bytes inspected by `extract_error_signal_tokens` (first half
/// from head + second half from tail) so huge stderr logs stay bounded.
const MAX_ERROR_SCAN_BYTES: usize = 64 * 1024;

/// If `text` (trimmed) ends with a non-zero command exit marker
/// (`[Exit code: N]` for `N != 0`, or `[Process terminated by signal]`),
/// returns that trailing marker line.
#[must_use]
pub(crate) fn extract_trailing_failure_marker(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let last_line = trimmed.rsplit('\n').next().unwrap_or("").trim();
    if last_line == "[Process terminated by signal]" {
        return Some(last_line);
    }
    if let Some(code_str) = last_line
        .strip_prefix("[Exit code: ")
        .and_then(|rest| rest.strip_suffix(']'))
        && let Ok(code) = code_str.trim().parse::<i32>()
        && code != 0
    {
        return Some(last_line);
    }
    None
}

/// Returns `true` when a tool execution failed — either via an explicit tool
/// error (`is_error == true`) or via a command tool returning `Ok(...)` with a
/// non-zero exit marker (`[Exit code: N]`, `[Process terminated by signal]`, or
/// a failed `cargo test` summary). Ignores trailing engine/tool annotation
/// suffixes (user approval feedback, appended working-knowledge hints, and
/// truncation notices) so downstream failure tracking sees the underlying
/// command outcome.
#[must_use]
pub fn output_indicates_failure(output: &str, is_error: bool) -> bool {
    if is_error {
        return true;
    }
    // Strip trailing annotations in reverse append order:
    // runner user feedback -> working-knowledge error hint -> truncation notice.
    let mut body = output;
    for marker in [
        "\n\n[User attached a message]: ",
        &format!("\n\n{TOOL_ERROR_HINT_HEADER_PREFIX}"),
        "\n\n[TRUNCATED: Output exceeded the ",
    ] {
        if let Some(idx) = body.rfind(marker) {
            body = &body[..idx];
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with("cargo test: FAILED") {
        return true;
    }
    extract_trailing_failure_marker(trimmed).is_some()
}

fn is_diagnostic_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    [
        "error",
        "failed",
        "panicked",
        "panic",
        "fatal",
        "exception",
        "aborted",
        "denied",
        "refused",
        "timed out",
        "timeout",
        "rejected",
        "cannot",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

/// Extracts distinctive lowercase tokens from an error message for automated
/// FTS5 error-hint retrieval, discarding short fragments, pure numbers, and
/// common English/CLI stop words.
///
/// Tokens from diagnostic lines and high-specificity technical identifiers
/// (`e0308`, `draw_text`, `krea2`, etc.) are prioritized ahead of general
/// preamble tokens so long compiler/command logs do not drown out the actual
/// error before hitting `MAX_ERROR_HINT_TOKENS`.
pub(crate) fn extract_error_signal_tokens(error_text: &str) -> Vec<String> {
    let slices: [&str; 2] = if error_text.len() > MAX_ERROR_SCAN_BYTES {
        let half = MAX_ERROR_SCAN_BYTES / 2;
        let head_end = error_text.floor_char_boundary(half);
        let tail_start = error_text.ceil_char_boundary(error_text.len().saturating_sub(half));
        [&error_text[..head_end], &error_text[tail_start..]]
    } else {
        [error_text, ""]
    };

    let mut diag_strong = Vec::new();
    let mut diag_strong_seen = HashSet::new();
    let mut diag_other = Vec::new();
    let mut diag_other_seen = HashSet::new();
    let mut post_diag_strong = Vec::new();
    let mut post_diag_strong_seen = HashSet::new();
    let mut preamble_strong = Vec::new();
    let mut preamble_strong_seen = HashSet::new();
    let mut general = Vec::new();
    let mut general_seen = HashSet::new();

    let mut saw_diag = false;

    for slice in slices {
        for line in slice.lines() {
            let diag = is_diagnostic_line(line);
            if diag {
                saw_diag = true;
            }
            let mut current = String::new();
            let mut flush = |buf: &mut String| {
                if buf.is_empty() {
                    return;
                }
                let lower = buf.to_lowercase();
                buf.clear();
                if lower.chars().count() < 3
                    || lower.chars().all(|c| c.is_ascii_digit())
                    || ERROR_QUERY_STOP_WORDS.contains(&lower.as_str())
                {
                    return;
                }
                let strong = is_strong_technical_token(&lower);
                if diag && strong {
                    if diag_strong.len() < MAX_ERROR_HINT_TOKENS
                        && diag_strong_seen.insert(lower.clone())
                    {
                        diag_strong.push(lower);
                    }
                } else if diag {
                    if diag_other.len() < MAX_ERROR_HINT_TOKENS
                        && diag_other_seen.insert(lower.clone())
                    {
                        diag_other.push(lower);
                    }
                } else if strong && saw_diag {
                    if post_diag_strong.len() < MAX_ERROR_HINT_TOKENS
                        && post_diag_strong_seen.insert(lower.clone())
                    {
                        post_diag_strong.push(lower);
                    }
                } else if strong {
                    if preamble_strong.len() < MAX_ERROR_HINT_TOKENS
                        && preamble_strong_seen.insert(lower.clone())
                    {
                        preamble_strong.push(lower);
                    }
                } else if general.len() < MAX_ERROR_HINT_TOKENS
                    && general_seen.insert(lower.clone())
                {
                    general.push(lower);
                }
            };

            for ch in line.chars() {
                if ch.is_alphanumeric() || ch == '_' {
                    current.push(ch);
                } else {
                    flush(&mut current);
                }
            }
            flush(&mut current);
        }
    }

    let mut out = Vec::with_capacity(MAX_ERROR_HINT_TOKENS);
    let mut emitted = HashSet::new();
    for tok in diag_strong
        .into_iter()
        .chain(diag_other)
        .chain(post_diag_strong)
        .chain(preamble_strong)
        .chain(general)
    {
        if out.len() >= MAX_ERROR_HINT_TOKENS {
            break;
        }
        if emitted.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

/// Returns `true` for high-specificity technical tokens (snake_case identifiers
/// or alphanumeric codes such as `e0308`, `krea2`, `fts5`, `http403`).
fn is_strong_technical_token(token: &str) -> bool {
    if token.contains('_') {
        return true;
    }
    let has_alpha = token.chars().any(char::is_alphabetic);
    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    has_alpha && has_digit
}

fn tokenize_lowercase_set(text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            set.insert(current.to_lowercase());
            current.clear();
        }
    }
    if !current.is_empty() {
        set.insert(current.to_lowercase());
    }
    set
}

fn token_matches_hit_vocab(query_tok: &str, hit_vocab: &HashSet<String>) -> bool {
    if hit_vocab.contains(query_tok) {
        return true;
    }
    if query_tok.chars().count() < 4 {
        return false;
    }
    hit_vocab.iter().any(|h| {
        h.chars().count() >= 4 && (h.starts_with(query_tok) || query_tok.starts_with(h.as_str()))
    })
}

/// Precision gate applied to candidate FTS5 hits returned for an automated
/// error lookup: prevents weak single-word `OR` noise from being attached to
/// unrelated errors.
fn hit_passes_error_precision(hit: &QueryHit, query_tokens: &[String]) -> bool {
    if query_tokens.is_empty() {
        return false;
    }
    let combined = format!("{} {} {}", hit.title, hit.heading, hit.content);
    let vocab = tokenize_lowercase_set(&combined);

    let mut matched = 0usize;
    let mut matched_strong = false;
    for tok in query_tokens {
        if token_matches_hit_vocab(tok, &vocab) {
            matched += 1;
            if is_strong_technical_token(tok) {
                matched_strong = true;
            }
        }
    }

    if query_tokens.len() <= 1 {
        matched >= 1
    } else {
        matched >= 2 || (matched >= 1 && matched_strong)
    }
}

fn truncate_snippet_bytes(text: &str, max_bytes: usize) -> String {
    let trimmed = text.trim();
    if trimmed.len() <= max_bytes {
        return trimmed.to_string();
    }
    let cut = trimmed.floor_char_boundary(max_bytes);
    format!("{}...", trimmed[..cut].trim_end())
}

fn format_source_meta_tag(kind: KnowledgeKind, pinned: bool) -> String {
    match (pinned, kind) {
        (true, KnowledgeKind::Lesson) => " | pinned, lesson".to_string(),
        (true, KnowledgeKind::Doc) => " | pinned, doc".to_string(),
        (true, KnowledgeKind::Note) => " | pinned".to_string(),
        (false, KnowledgeKind::Lesson) => " | lesson".to_string(),
        (false, KnowledgeKind::Doc) => " | doc".to_string(),
        (false, KnowledgeKind::Note) => String::new(),
    }
}

/// Maximum number of excluded source IDs bound directly into a SQL `NOT IN`
/// predicate so SQLite parameter limits are never approached.
const MAX_SQL_EXCLUDE_SOURCE_IDS: usize = 500;

fn query_chunks_in_collections(
    conn: &Connection,
    fts_expr: &str,
    collections: &[String],
    exclude_source_ids: &HashSet<String>,
    limit: usize,
) -> Result<Vec<QueryHit>> {
    if collections.is_empty() {
        return Ok(Vec::new());
    }
    let placeholders = (0..collections.len())
        .map(|i| format!("?{}", i + 2))
        .collect::<Vec<_>>()
        .join(", ");
    let next_idx = collections.len() + 2;

    let mut excluded: Vec<&str> = exclude_source_ids.iter().map(String::as_str).collect();
    excluded.sort_unstable();
    excluded.truncate(MAX_SQL_EXCLUDE_SOURCE_IDS);

    let exclude_clause = if excluded.is_empty() {
        String::new()
    } else {
        let ex_placeholders = (0..excluded.len())
            .map(|i| format!("?{}", next_idx + i))
            .collect::<Vec<_>>()
            .join(", ");
        format!("\n               AND s.id NOT IN ({ex_placeholders})")
    };
    let limit_idx = next_idx + excluded.len();

    let sql = format!(
        "SELECT
             s.id,
             s.collection,
             s.title,
             c.heading,
             s.locator,
             c.content,
             bm25(knowledge_fts, 2.0, 1.0) AS score,
             s.kind,
             s.pinned
         FROM knowledge_fts
         JOIN knowledge_chunks c ON c.id = knowledge_fts.rowid
         JOIN knowledge_sources s ON s.id = c.source_id
         WHERE knowledge_fts MATCH ?1
           AND s.collection IN ({placeholders}){exclude_clause}
         ORDER BY
             (score
              - CASE WHEN s.pinned != 0 THEN 1.5 ELSE 0.0 END
              - CASE WHEN s.kind = 'lesson' THEN 0.75 ELSE 0.0 END) ASC,
             c.id ASC
         LIMIT ?{limit_idx}"
    );

    let mut bound: Vec<SqlValue> = Vec::with_capacity(collections.len() + excluded.len() + 2);
    bound.push(SqlValue::from(fts_expr.to_string()));
    for col in collections {
        bound.push(SqlValue::from(col.clone()));
    }
    for id in excluded {
        bound.push(SqlValue::from(id.to_string()));
    }
    bound.push(SqlValue::from(limit as i64));

    let mut stmt = conn.prepare(&sql)?;
    let hits = stmt
        .query_map(params_from_iter(bound), |row| {
            let kind_raw: String = row.get(7)?;
            let pinned_int: i64 = row.get(8)?;
            Ok(QueryHit {
                source_id: row.get(0)?,
                collection: row.get(1)?,
                title: row.get(2)?,
                heading: row.get(3)?,
                locator: row.get(4)?,
                content: row.get(5)?,
                score: row.get(6)?,
                kind: KnowledgeKind::from_db(&kind_raw),
                pinned: pinned_int != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok(hits)
}

struct BriefSourceRow {
    id: String,
    collection: String,
    title: String,
    kind: KnowledgeKind,
    pinned: bool,
}

fn load_tool_brief_sources(
    conn: &Connection,
    collections: &[String],
    limit: usize,
) -> Result<(usize, Vec<BriefSourceRow>)> {
    if collections.is_empty() {
        return Ok((0, Vec::new()));
    }
    let placeholders = (0..collections.len())
        .map(|i| format!("?{}", i + 1))
        .collect::<Vec<_>>()
        .join(", ");
    let limit_idx = collections.len() + 1;

    let mut base_params: Vec<SqlValue> = Vec::with_capacity(collections.len() + 1);
    for col in collections {
        base_params.push(SqlValue::from(col.clone()));
    }

    let count_sql = format!(
        "SELECT COUNT(*)
         FROM knowledge_sources
         WHERE collection IN ({placeholders})"
    );
    let total: i64 = conn.query_row(
        &count_sql,
        params_from_iter(base_params.iter().cloned()),
        |r| r.get(0),
    )?;
    let total = usize::try_from(total).unwrap_or(0);
    if total == 0 {
        return Ok((0, Vec::new()));
    }

    let list_sql = format!(
        "SELECT id, collection, title, kind, pinned
         FROM knowledge_sources
         WHERE collection IN ({placeholders})
         ORDER BY pinned DESC, (kind = 'lesson') DESC, updated_at DESC, collection ASC, title ASC
         LIMIT ?{limit_idx}"
    );
    base_params.push(SqlValue::from(limit as i64));

    let mut stmt = conn.prepare(&list_sql)?;
    let rows = stmt
        .query_map(params_from_iter(base_params), |row| {
            let kind_raw: String = row.get(3)?;
            let pinned_int: i64 = row.get(4)?;
            Ok(BriefSourceRow {
                id: row.get(0)?,
                collection: row.get(1)?,
                title: row.get(2)?,
                kind: KnowledgeKind::from_db(&kind_raw),
                pinned: pinned_int != 0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    Ok((total, rows))
}

/// Loads the canonical verbatim Markdown body of a source from
/// `knowledge_sources.raw_content`.
fn load_source_body(conn: &Connection, source_id: &str) -> Result<Option<String>> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT raw_content FROM knowledge_sources WHERE id = ?1",
            params![source_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(raw.and_then(|body| {
        let normalized = body.replace("\r\n", "\n");
        (!normalized.trim().is_empty()).then_some(normalized)
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RenderedPinnedBody {
    /// Complete verbatim Markdown body fit inside the remaining budget.
    Full(String),
    /// Body exceeded the remaining budget; degraded to a Markdown outline + intro
    /// (or truncated prefix if headingless) with a `knowledge(action: "get")` pointer.
    Outline(String),
}

impl RenderedPinnedBody {
    fn as_str(&self) -> &str {
        match self {
            Self::Full(s) | Self::Outline(s) => s,
        }
    }

    fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

/// Extracts ATX Markdown headings (level, title) and an optional intro snippet
/// before the first heading, ignoring headings inside fenced code blocks.
fn extract_markdown_outline_and_intro(body: &str) -> (String, Vec<(usize, String)>) {
    let mut fence: Option<(char, usize)> = None;
    let mut headings = Vec::new();
    let mut intro_lines = Vec::new();
    let mut seen_heading = false;

    for line in body.lines() {
        if let Some((fch, flen)) = fence {
            if is_closing_fence(line, fch, flen) {
                fence = None;
            }
            if !seen_heading && intro_lines.len() < 8 {
                intro_lines.push(line.trim_end());
            }
            continue;
        }
        if let Some(opened) = parse_opening_fence(line) {
            fence = Some(opened);
            if !seen_heading && intro_lines.len() < 8 {
                intro_lines.push(line.trim_end());
            }
            continue;
        }
        if let Some((level, title)) = parse_atx_heading(line) {
            seen_heading = true;
            headings.push((level, title));
            continue;
        }
        if !seen_heading {
            let trimmed = line.trim_end();
            if !trimmed.is_empty() || !intro_lines.is_empty() {
                intro_lines.push(trimmed);
            }
        }
    }

    let intro = intro_lines.join("\n").trim().to_string();
    (intro, headings)
}

/// Formats a string as a JSON-quoted argument value for inline tool-call hints.
fn format_json_str(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| format!("\"{value}\""))
}

/// Renders a pinned playbook verbatim if it fits in `budget_bytes`, otherwise
/// degrades gracefully to a Markdown heading outline + intro pointing at
/// `knowledge(action: "get", collection: ..., title: ...)`.
fn render_pinned_body_or_outline(
    collection: &str,
    title: &str,
    body: &str,
    budget_bytes: usize,
) -> Option<RenderedPinnedBody> {
    let trimmed = body.trim();
    if trimmed.is_empty() || budget_bytes == 0 {
        return None;
    }
    if trimmed.len() <= budget_bytes {
        return Some(RenderedPinnedBody::Full(trimmed.to_string()));
    }

    let total_bytes = trimmed.len();
    let outline_cap = budget_bytes.min(MAX_OUTLINE_FALLBACK_BYTES);
    let (intro, headings) = extract_markdown_outline_and_intro(trimmed);
    let col_arg = format_json_str(collection);
    let title_arg = format_json_str(title);

    if !headings.is_empty() {
        let pointer = format!(
            "[Playbook is {total_bytes} bytes (exceeds {budget_bytes}-byte brief budget). Read sections with `knowledge(action: \"get\", collection: {col_arg}, title: {title_arg}, section: \"...\")`.]"
        );
        if pointer.len() >= outline_cap {
            return Some(RenderedPinnedBody::Outline(pointer));
        }

        let content_cap = outline_cap.saturating_sub(pointer.len() + 2);
        let mut out = String::new();
        if !intro.is_empty() && content_cap >= 80 {
            let intro_cap = (content_cap / 3).clamp(60, 320);
            let intro_snip = truncate_snippet_bytes(&intro, intro_cap);
            out.push_str(&intro_snip);
            out.push('\n');
        }
        out.push_str("Outline:");
        let mut shown = 0usize;
        for (level, title) in &headings {
            let entry = format!("\n- {} {title}", "#".repeat((*level).clamp(1, 6)));
            if out.len() + entry.len() > content_cap {
                break;
            }
            out.push_str(&entry);
            shown += 1;
        }
        let omitted = headings.len().saturating_sub(shown);
        if omitted > 0 {
            let _ = write!(out, "\n- ... and {omitted} more section(s)");
        }
        out.push('\n');
        out.push_str(&pointer);
        return Some(RenderedPinnedBody::Outline(out));
    }

    let pointer = format!(
        "[Truncated from {total_bytes} bytes. Read in full with `knowledge(action: \"get\", collection: {col_arg}, title: {title_arg})`.]"
    );
    if pointer.len() + 40 >= outline_cap {
        return Some(RenderedPinnedBody::Outline(pointer));
    }
    let prefix_cap = outline_cap.saturating_sub(pointer.len() + 1);
    let snippet = truncate_snippet_bytes(trimmed, prefix_cap);
    Some(RenderedPinnedBody::Outline(format!("{snippet}\n{pointer}")))
}

fn append_indented_excerpt(out: &mut String, excerpt: &str) {
    let mut prev_blank = true;
    for raw_line in excerpt.trim_end().lines() {
        let line = raw_line.trim_end();
        if line.trim().is_empty() {
            if !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
        } else {
            let _ = writeln!(out, "  {line}");
            prev_blank = false;
        }
    }
}

/// Computes the effective byte budget for pinned playbooks given the configured
/// ceiling (`configured_cap`) and an optional active model `max_tool_output_size`.
#[must_use]
pub fn effective_pinned_brief_budget(
    configured_cap: usize,
    max_tool_output_size: Option<usize>,
) -> usize {
    if configured_cap == 0 {
        return 0;
    }
    match max_tool_output_size {
        Some(max_out) => {
            let half = max_out / 2;
            let scaled = if max_out < MIN_PINNED_BRIEF_BYTES_FLOOR {
                half
            } else {
                half.max(MIN_PINNED_BRIEF_BYTES_FLOOR.min(max_out))
            };
            configured_cap.min(scaled)
        }
        None => configured_cap,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MeasuredPinnedBody {
    bytes: usize,
    is_full: bool,
}

enum PinnedBudgetAttempt<T> {
    /// Source ID was already seen earlier in this budget/prompt pass.
    AlreadySeen,
    /// Doc count or byte budget is exhausted; stop iterating further pinned docs.
    Exhausted,
    /// Document body was empty after trimming (or missing); skip without debiting.
    Empty,
    /// Document fit (verbatim or outline) and budget was debited.
    Accepted(T),
}

/// Shared pinned-playbook budget and deduplication tracker used by per-tool
/// briefs, `<archon_knowledge>`, `<tool_playbooks>`, and their coverage mirrors.
struct PinnedBriefBudget<'a> {
    max_bytes: usize,
    used_bytes: usize,
    rendered_count: usize,
    seen_source_ids: HashSet<&'a str>,
}

impl<'a> PinnedBriefBudget<'a> {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            rendered_count: 0,
            seen_source_ids: HashSet::new(),
        }
    }

    fn with_excluded(max_bytes: usize, already_rendered: &'a HashSet<String>) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            rendered_count: 0,
            seen_source_ids: already_rendered.iter().map(String::as_str).collect(),
        }
    }

    fn remaining_bytes(&self) -> Option<usize> {
        if self.rendered_count >= MAX_TOOL_BRIEF_PINNED_SOURCES || self.used_bytes >= self.max_bytes
        {
            return None;
        }
        let remaining = self.max_bytes - self.used_bytes;
        (remaining >= MIN_PINNED_ENTRY_BUDGET_BYTES).then_some(remaining)
    }

    fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    fn rendered_count(&self) -> usize {
        self.rendered_count
    }

    fn commit(&mut self, id: &'a str, bytes: usize) {
        self.seen_source_ids.insert(id);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.rendered_count += 1;
    }

    fn try_render_doc(
        &mut self,
        doc: &'a PinnedPlaybookDoc,
    ) -> PinnedBudgetAttempt<RenderedPinnedBody> {
        if self.seen_source_ids.contains(doc.id.as_str()) {
            return PinnedBudgetAttempt::AlreadySeen;
        }
        let Some(remaining) = self.remaining_bytes() else {
            return PinnedBudgetAttempt::Exhausted;
        };
        let Some(rendered) =
            render_pinned_body_or_outline(&doc.collection, &doc.title, &doc.body, remaining)
        else {
            return PinnedBudgetAttempt::Empty;
        };
        self.commit(doc.id.as_str(), rendered.as_str().len());
        PinnedBudgetAttempt::Accepted(rendered)
    }

    /// Computes budget consumption and full-vs-outline status for `doc` without
    /// allocating a full copy when the trimmed body fits verbatim.
    fn try_measure_doc(
        &mut self,
        doc: &'a PinnedPlaybookDoc,
    ) -> PinnedBudgetAttempt<MeasuredPinnedBody> {
        if self.seen_source_ids.contains(doc.id.as_str()) {
            return PinnedBudgetAttempt::AlreadySeen;
        }
        let Some(remaining) = self.remaining_bytes() else {
            return PinnedBudgetAttempt::Exhausted;
        };
        let trimmed_len = doc.body.trim().len();
        if trimmed_len == 0 {
            return PinnedBudgetAttempt::Empty;
        }
        let measured = if trimmed_len <= remaining {
            MeasuredPinnedBody {
                bytes: trimmed_len,
                is_full: true,
            }
        } else {
            let Some(rendered) =
                render_pinned_body_or_outline(&doc.collection, &doc.title, &doc.body, remaining)
            else {
                return PinnedBudgetAttempt::Empty;
            };
            MeasuredPinnedBody {
                bytes: rendered.as_str().len(),
                is_full: rendered.is_full(),
            }
        };
        self.commit(doc.id.as_str(), measured.bytes);
        PinnedBudgetAttempt::Accepted(measured)
    }

    /// Lazy variant for callers that only load the source body from SQLite when
    /// budget remains.
    fn try_render_lazy<F>(
        &mut self,
        id: &'a str,
        collection: &str,
        title: &str,
        load_body: F,
    ) -> PinnedBudgetAttempt<RenderedPinnedBody>
    where
        F: FnOnce() -> Option<String>,
    {
        if self.seen_source_ids.contains(id) {
            return PinnedBudgetAttempt::AlreadySeen;
        }
        let Some(remaining) = self.remaining_bytes() else {
            return PinnedBudgetAttempt::Exhausted;
        };
        let Some(body) = load_body() else {
            return PinnedBudgetAttempt::Empty;
        };
        let Some(rendered) = render_pinned_body_or_outline(collection, title, &body, remaining)
        else {
            return PinnedBudgetAttempt::Empty;
        };
        self.commit(id, rendered.as_str().len());
        PinnedBudgetAttempt::Accepted(rendered)
    }
}

/// Header prefix emitted at the start of every per-tool working-knowledge brief.
const TOOL_BRIEF_HEADER_PREFIX: &str = "Working knowledge for `";

/// Splits a trailing working-knowledge brief section (produced by
/// [`format_tool_brief_inner`] / [`surface_briefs_for_loaded_tools`]) from the
/// leading command/tool summary so UIs can fold the brief independently.
///
/// Only splits at a `\n\n` paragraph boundary whose line starts with
/// `Working knowledge for \``. Returns `(text, None)` when no brief tail is
/// present.
#[must_use]
pub fn split_trailing_working_knowledge(text: &str) -> (&str, Option<&str>) {
    let mut search_from = 0;
    while let Some(rel_idx) = text[search_from..].find("\n\nWorking knowledge for `") {
        let split_at = search_from + rel_idx;
        let tail = &text[split_at + 2..];
        if tail.starts_with(TOOL_BRIEF_HEADER_PREFIX) {
            return (&text[..split_at], Some(tail));
        }
        search_from = split_at + 2;
    }
    (text, None)
}

fn format_tool_brief_inner(
    settings: &KnowledgeSettings,
    tool_name: &str,
    inline_pinned: bool,
    max_pinned_bytes: usize,
    already_inlined: &HashSet<String>,
) -> Option<ToolBriefOutput> {
    let collections = settings.resolved_tool_collections(tool_name);
    if collections.is_empty() {
        return None;
    }
    let conn = open_readonly_knowledge_db(settings)?;
    let max_sources = settings.max_tool_brief_sources.max(1);
    let (total, rows) = match load_tool_brief_sources(&conn, &collections, max_sources) {
        Ok(res) => res,
        Err(err) => {
            tracing::debug!("Skipping tool brief for '{tool_name}': {err}");
            return None;
        }
    };
    if rows.is_empty() {
        return None;
    }

    let col_desc = if collections.len() == 1 {
        format!("collection `{}`", collections[0])
    } else {
        let joined = collections
            .iter()
            .map(|c| format!("`{c}`"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("collections {joined}")
    };

    let mut out = format!("{TOOL_BRIEF_HEADER_PREFIX}{tool_name}` ({col_desc}):\n");
    let mut budget = PinnedBriefBudget::new(max_pinned_bytes);
    let mut inlined_source_ids = Vec::new();

    let single_collection = collections.len() == 1;
    for row in &rows {
        let meta_tag = format_source_meta_tag(row.kind, row.pinned);
        if single_collection {
            // Strip the leading " | " separator; omit brackets entirely when no tag.
            let tag = meta_tag.trim_start_matches(" | ");
            if tag.is_empty() {
                let _ = writeln!(out, "- \"{}\"", row.title);
            } else {
                let _ = writeln!(out, "- [{tag}] \"{}\"", row.title);
            }
        } else {
            let _ = writeln!(out, "- [{}{meta_tag}] \"{}\"", row.collection, row.title);
        }
        if inline_pinned && row.pinned {
            if already_inlined.contains(&row.id) {
                let _ = writeln!(
                    out,
                    "  [Already inlined earlier in this session — call `knowledge(action: \"get\", collection: {}, title: {})` to re-read.]",
                    format_json_str(&row.collection),
                    format_json_str(&row.title),
                );
            } else if let PinnedBudgetAttempt::Accepted(rendered) =
                budget.try_render_lazy(row.id.as_str(), &row.collection, &row.title, || {
                    load_source_body(&conn, &row.id).ok().flatten()
                })
            {
                append_indented_excerpt(&mut out, rendered.as_str());
                if rendered.is_full() {
                    inlined_source_ids.push(row.id.clone());
                }
            }
        }
    }
    let omitted = total.saturating_sub(rows.len());
    if omitted > 0 {
        let _ = writeln!(out, "... and {omitted} more");
    }
    if collections.len() == 1 {
        let col_arg = format_json_str(&collections[0]);
        let _ = write!(
            out,
            "Query with `knowledge(action: \"query\", collection: {col_arg}, query: \"...\")` or read a full entry with `knowledge(action: \"get\", collection: {col_arg}, title: \"...\")`."
        );
    } else {
        out.push_str(
            "Query with `knowledge(action: \"query\", collection: \"...\", query: \"...\")` or read a full entry with `knowledge(action: \"get\", collection: \"...\", title: \"...\")`.",
        );
    }
    Some(ToolBriefOutput {
        text: out,
        inlined_source_ids,
        inlined_bytes: budget.used_bytes(),
    })
}

#[must_use]
pub fn load_tool_playbooks_snapshot(
    settings: &KnowledgeSettings,
) -> BTreeMap<String, Vec<PinnedPlaybookDoc>> {
    let mut out = BTreeMap::new();
    if !settings.tool_knowledge {
        return out;
    }
    let Some(conn) = open_readonly_knowledge_db(settings) else {
        return out;
    };

    let pinned_collections: HashSet<String> = match conn
        .prepare("SELECT DISTINCT collection FROM knowledge_sources WHERE pinned != 0")
        .and_then(|mut stmt| {
            stmt.query_map([], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<HashSet<String>>>()
        }) {
        Ok(cols) if !cols.is_empty() => cols,
        _ => return out,
    };

    for &tool_name in crate::tools::ALL_TOOL_NAMES {
        let Some(cfg) = settings.tool_config(tool_name) else {
            continue;
        };
        if !cfg.inline_pinned || (!cfg.brief_on_load && !cfg.brief_on_use) {
            continue;
        }
        let collections = cfg.resolved_collections(tool_name);
        if collections.is_empty() || !collections.iter().any(|c| pinned_collections.contains(c)) {
            continue;
        }
        let Ok((_, rows)) =
            load_tool_brief_sources(&conn, &collections, MAX_TOOL_BRIEF_PINNED_SOURCES)
        else {
            continue;
        };
        let mut docs = Vec::new();
        for row in rows
            .into_iter()
            .filter(|r| r.pinned)
            .take(MAX_TOOL_BRIEF_PINNED_SOURCES)
        {
            if let Ok(Some(body)) = load_source_body(&conn, &row.id) {
                let trimmed = body.trim();
                if !trimmed.is_empty() {
                    docs.push(PinnedPlaybookDoc {
                        id: row.id,
                        collection: row.collection,
                        title: row.title,
                        kind: row.kind,
                        body: trimmed.to_string(),
                    });
                }
            }
        }
        if !docs.is_empty() {
            out.insert(tool_name.to_string(), docs);
        }
    }
    out
}

/// Loads a read-only, KV-cache-stable snapshot of Archon's own general working
/// knowledge (`[knowledge.archon]`), including pinned playbooks and an optional
/// capped index of non-pinned source titles.
#[must_use]
pub fn load_archon_knowledge_snapshot(
    settings: &KnowledgeSettings,
) -> Option<ArchonKnowledgeSnapshot> {
    let cfg = settings.archon_config()?;
    if !cfg.inline_pinned && !cfg.include_title_index {
        return None;
    }
    let collections = cfg.resolved_collections();
    if collections.is_empty() {
        return None;
    }
    let conn = open_readonly_knowledge_db(settings)?;

    let placeholders = (0..collections.len())
        .map(|i| format!("?{}", i + 1))
        .collect::<Vec<_>>()
        .join(", ");
    let base_params: Vec<SqlValue> = collections
        .iter()
        .map(|c| SqlValue::from(c.clone()))
        .collect();

    let mut pinned = Vec::new();
    if cfg.inline_pinned {
        let limit_idx = collections.len() + 1;
        let pinned_sql = format!(
            "SELECT id, collection, title, kind
             FROM knowledge_sources
             WHERE collection IN ({placeholders}) AND pinned != 0
             ORDER BY (kind = 'lesson') DESC, updated_at DESC, collection ASC, title ASC
             LIMIT ?{limit_idx}"
        );
        let mut params = base_params.clone();
        params.push(SqlValue::from(MAX_TOOL_BRIEF_PINNED_SOURCES as i64));
        if let Ok(mut stmt) = conn.prepare(&pinned_sql)
            && let Ok(rows) = stmt.query_map(params_from_iter(params), |row| {
                let kind_raw: String = row.get(3)?;
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    KnowledgeKind::from_db(&kind_raw),
                ))
            })
        {
            for (id, collection, title, kind) in rows.flatten() {
                if let Ok(Some(body)) = load_source_body(&conn, &id) {
                    let trimmed = body.trim();
                    if !trimmed.is_empty() {
                        pinned.push(PinnedPlaybookDoc {
                            id,
                            collection,
                            title,
                            kind,
                            body: trimmed.to_string(),
                        });
                    }
                }
            }
        }
    }

    let mut titles = Vec::new();
    let mut total_titles = 0usize;
    if cfg.include_title_index {
        let max_titles = cfg.max_brief_sources.max(1);
        let pinned_filter = if cfg.inline_pinned {
            " AND pinned = 0"
        } else {
            ""
        };
        let count_sql = format!(
            "SELECT COUNT(*)
             FROM knowledge_sources
             WHERE collection IN ({placeholders}){pinned_filter}"
        );
        total_titles = conn
            .query_row(
                &count_sql,
                params_from_iter(base_params.iter().cloned()),
                |r| r.get::<_, i64>(0),
            )
            .ok()
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0);

        if total_titles > 0 {
            let limit_idx = collections.len() + 1;
            let list_sql = format!(
                "SELECT id, collection, title, kind, pinned
                 FROM knowledge_sources
                 WHERE collection IN ({placeholders}){pinned_filter}
                 ORDER BY pinned DESC, (kind = 'lesson') DESC, updated_at DESC, collection ASC, title ASC
                 LIMIT ?{limit_idx}"
            );
            let mut params = base_params;
            params.push(SqlValue::from(max_titles as i64));
            if let Ok(mut stmt) = conn.prepare(&list_sql)
                && let Ok(rows) = stmt.query_map(params_from_iter(params), |row| {
                    let kind_raw: String = row.get(3)?;
                    let pinned_int: i64 = row.get(4)?;
                    Ok(ArchonBriefTitle {
                        id: row.get(0)?,
                        collection: row.get(1)?,
                        title: row.get(2)?,
                        kind: KnowledgeKind::from_db(&kind_raw),
                        pinned: pinned_int != 0,
                    })
                })
            {
                titles.extend(rows.flatten());
            }
        }
    }

    if pinned.is_empty() && titles.is_empty() {
        return None;
    }

    Some(ArchonKnowledgeSnapshot {
        collections,
        pinned,
        titles,
        total_titles,
    })
}

/// Walks snapshotted Archon pinned playbooks under `max_pinned_bytes`, either
/// measuring coverage without allocating full bodies (`out: None`) or rendering
/// each accepted playbook into `out: Some(&mut String)`.
fn collect_archon_pinned_coverage(
    pinned: &[PinnedPlaybookDoc],
    max_pinned_bytes: usize,
    mut out: Option<&mut String>,
) -> ArchonPromptCoverage {
    let mut cov = ArchonPromptCoverage::default();
    if max_pinned_bytes == 0 || pinned.is_empty() {
        return cov;
    }

    let mut budget = PinnedBriefBudget::new(max_pinned_bytes);
    for doc in pinned {
        let is_full = if let Some(buf) = out.as_deref_mut() {
            match budget.try_render_doc(doc) {
                PinnedBudgetAttempt::AlreadySeen | PinnedBudgetAttempt::Empty => continue,
                PinnedBudgetAttempt::Exhausted => break,
                PinnedBudgetAttempt::Accepted(rendered) => {
                    let meta_tag = format_source_meta_tag(doc.kind, true);
                    let _ = writeln!(
                        buf,
                        "\n### [{}{meta_tag}] \"{}\"",
                        doc.collection, doc.title
                    );
                    append_indented_excerpt(buf, rendered.as_str());
                    rendered.is_full()
                }
            }
        } else {
            match budget.try_measure_doc(doc) {
                PinnedBudgetAttempt::AlreadySeen | PinnedBudgetAttempt::Empty => continue,
                PinnedBudgetAttempt::Exhausted => break,
                PinnedBudgetAttempt::Accepted(measured) => measured.is_full,
            }
        };
        cov.rendered_source_ids.push(doc.id.clone());
        if is_full {
            cov.inlined_source_ids.push(doc.id.clone());
        }
    }
    cov.used_bytes = budget.used_bytes();
    cov
}

/// Computes which pinned source IDs from `snapshot` are rendered / fully inlined
/// in `<archon_knowledge>` within `max_pinned_bytes`, without building the XML
/// string.
#[must_use]
pub fn prompt_archon_knowledge_coverage(
    settings: &KnowledgeSettings,
    snapshot: Option<&ArchonKnowledgeSnapshot>,
    max_pinned_bytes: usize,
) -> ArchonPromptCoverage {
    let Some(cfg) = settings.archon_config() else {
        return ArchonPromptCoverage::default();
    };
    let Some(snap) = snapshot else {
        return ArchonPromptCoverage::default();
    };
    if !cfg.inline_pinned {
        return ArchonPromptCoverage::default();
    }
    collect_archon_pinned_coverage(&snap.pinned, max_pinned_bytes, None)
}

/// Renders an `<archon_knowledge>` system-prompt block for Archon's own general
/// working knowledge (pinned playbooks + optional title index), returning both
/// the rendered XML block and its coverage metadata.
#[must_use]
pub fn format_archon_knowledge_for_prompt(
    settings: &KnowledgeSettings,
    snapshot: Option<&ArchonKnowledgeSnapshot>,
    max_pinned_bytes: usize,
) -> Option<(String, ArchonPromptCoverage)> {
    let cfg = settings.archon_config()?;
    let snap = snapshot?;
    if (!cfg.inline_pinned || snap.pinned.is_empty())
        && (!cfg.include_title_index || snap.titles.is_empty())
    {
        return None;
    }

    let write_col = cfg.resolved_write_collection();
    let query_hint = if snap.collections.len() == 1 {
        format!(
            "`knowledge(action: \"query\", collection: {}, query: \"...\")`",
            format_json_str(&snap.collections[0])
        )
    } else {
        "`knowledge(action: \"query\", collection: \"...\", query: \"...\")`".to_string()
    };

    let mut out = format!(
        "<archon_knowledge>\nGeneral working knowledge for Archon itself (collection `{write_col}`; use `knowledge(action: \"get\", collection: \"...\", title: \"...\")` to read full entries or {query_hint} to search):\n"
    );

    let cov = if cfg.inline_pinned {
        collect_archon_pinned_coverage(&snap.pinned, max_pinned_bytes, Some(&mut out))
    } else {
        ArchonPromptCoverage::default()
    };
    let rendered_pinned = cov.rendered_source_ids.len();

    let mut rendered_titles = 0usize;
    if cfg.include_title_index && !snap.titles.is_empty() {
        let max_titles = cfg.max_brief_sources.max(1);
        let single_collection = snap.collections.len() == 1;
        if rendered_pinned > 0 {
            out.push_str("\nAdditional indexed entries:\n");
        } else {
            out.push_str("\nIndexed entries:\n");
        }
        for row in snap.titles.iter().take(max_titles) {
            let meta_tag = format_source_meta_tag(row.kind, row.pinned);
            if single_collection {
                let tag = meta_tag.trim_start_matches(" | ");
                if tag.is_empty() {
                    let _ = writeln!(out, "- \"{}\"", row.title);
                } else {
                    let _ = writeln!(out, "- [{tag}] \"{}\"", row.title);
                }
            } else {
                let _ = writeln!(out, "- [{}{meta_tag}] \"{}\"", row.collection, row.title);
            }
            rendered_titles += 1;
        }
        let omitted = snap.total_titles.saturating_sub(rendered_titles);
        if omitted > 0 {
            let _ = writeln!(out, "... and {omitted} more");
        }
    }

    if rendered_pinned == 0 && rendered_titles == 0 {
        return None;
    }

    out.push_str("</archon_knowledge>");
    Some((out, cov))
}

struct ToolPlaybookPromptCoverage {
    covered_tools: Vec<String>,
    inlined_source_ids: Vec<String>,
    rendered_count: usize,
}

/// Walks snapshotted per-tool pinned playbooks for `core_tools` under
/// `max_pinned_bytes`, either measuring coverage without allocating full bodies
/// (`out: None`) or rendering each accepted playbook into `out: Some(&mut String)`.
fn collect_tool_playbooks_coverage(
    settings: &KnowledgeSettings,
    playbooks: &BTreeMap<String, Vec<PinnedPlaybookDoc>>,
    core_tools: &[String],
    max_pinned_bytes: usize,
    already_rendered: &HashSet<String>,
    mut out: Option<&mut String>,
) -> ToolPlaybookPromptCoverage {
    let mut cov = ToolPlaybookPromptCoverage {
        covered_tools: Vec::new(),
        inlined_source_ids: Vec::new(),
        rendered_count: 0,
    };
    if !settings.tool_knowledge
        || playbooks.is_empty()
        || core_tools.is_empty()
        || max_pinned_bytes == 0
    {
        return cov;
    }

    let mut budget = PinnedBriefBudget::with_excluded(max_pinned_bytes, already_rendered);

    for tool_name in core_tools {
        let Some(cfg) = settings.tool_config(tool_name) else {
            continue;
        };
        if !cfg.inline_pinned || (!cfg.brief_on_load && !cfg.brief_on_use) {
            continue;
        }
        let Some(docs) = playbooks.get(tool_name).or_else(|| {
            playbooks
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(tool_name))
                .map(|(_, v)| v)
        }) else {
            continue;
        };

        let mut tool_emitted = false;
        for doc in docs {
            let is_full = if let Some(buf) = out.as_deref_mut() {
                match budget.try_render_doc(doc) {
                    PinnedBudgetAttempt::AlreadySeen => {
                        tool_emitted = true;
                        continue;
                    }
                    PinnedBudgetAttempt::Empty => continue,
                    PinnedBudgetAttempt::Exhausted => break,
                    PinnedBudgetAttempt::Accepted(rendered) => {
                        let meta_tag = format_source_meta_tag(doc.kind, true);
                        let _ = writeln!(
                            buf,
                            "\n### `{tool_name}` — [{}{meta_tag}] \"{}\"",
                            doc.collection, doc.title
                        );
                        append_indented_excerpt(buf, rendered.as_str());
                        rendered.is_full()
                    }
                }
            } else {
                match budget.try_measure_doc(doc) {
                    PinnedBudgetAttempt::AlreadySeen => {
                        tool_emitted = true;
                        continue;
                    }
                    PinnedBudgetAttempt::Empty => continue,
                    PinnedBudgetAttempt::Exhausted => break,
                    PinnedBudgetAttempt::Accepted(measured) => measured.is_full,
                }
            };
            tool_emitted = true;
            if is_full {
                cov.inlined_source_ids.push(doc.id.clone());
            }
        }
        if tool_emitted {
            cov.covered_tools.push(tool_name.clone());
        }
    }

    cov.rendered_count = budget.rendered_count();
    cov
}

/// Computes which core/skill tools are covered by `<tool_playbooks>` and which
/// pinned source IDs have their full bodies inlined within `max_pinned_bytes`,
/// without allocating or formatting the `<tool_playbooks>` XML string.
#[must_use]
pub fn prompt_tool_playbook_coverage(
    settings: &KnowledgeSettings,
    playbooks: &BTreeMap<String, Vec<PinnedPlaybookDoc>>,
    core_tools: &[String],
    max_pinned_bytes: usize,
) -> (Vec<String>, Vec<String>) {
    prompt_tool_playbook_coverage_excluding(
        settings,
        playbooks,
        core_tools,
        max_pinned_bytes,
        &HashSet::new(),
    )
}

/// Variant of [`prompt_tool_playbook_coverage`] that skips source IDs already
/// rendered earlier in the system prompt (e.g. via `<archon_knowledge>`).
#[must_use]
pub fn prompt_tool_playbook_coverage_excluding(
    settings: &KnowledgeSettings,
    playbooks: &BTreeMap<String, Vec<PinnedPlaybookDoc>>,
    core_tools: &[String],
    max_pinned_bytes: usize,
    already_rendered: &HashSet<String>,
) -> (Vec<String>, Vec<String>) {
    let cov = collect_tool_playbooks_coverage(
        settings,
        playbooks,
        core_tools,
        max_pinned_bytes,
        already_rendered,
        None,
    );
    (cov.covered_tools, cov.inlined_source_ids)
}

/// Renders a `<tool_playbooks>` system-prompt block for the active core/skill
/// tools whose pinned playbooks were snapshotted onto `Config`.
#[must_use]
pub fn format_tool_playbooks_for_prompt(
    settings: &KnowledgeSettings,
    playbooks: &BTreeMap<String, Vec<PinnedPlaybookDoc>>,
    core_tools: &[String],
    max_pinned_bytes: usize,
) -> Option<String> {
    format_tool_playbooks_for_prompt_excluding(
        settings,
        playbooks,
        core_tools,
        max_pinned_bytes,
        &HashSet::new(),
    )
}

/// Variant of [`format_tool_playbooks_for_prompt`] that skips source IDs
/// already rendered earlier in the system prompt (e.g. via `<archon_knowledge>`).
#[must_use]
pub fn format_tool_playbooks_for_prompt_excluding(
    settings: &KnowledgeSettings,
    playbooks: &BTreeMap<String, Vec<PinnedPlaybookDoc>>,
    core_tools: &[String],
    max_pinned_bytes: usize,
    already_rendered: &HashSet<String>,
) -> Option<String> {
    if !settings.tool_knowledge
        || playbooks.is_empty()
        || core_tools.is_empty()
        || max_pinned_bytes == 0
    {
        return None;
    }

    let mut out = String::from(
        "<tool_playbooks>\nPinned working-knowledge playbooks for active tools (read before invoking; use `knowledge(action: \"get\", collection: \"...\", title: \"...\")` to read full sections or `knowledge(action: \"query\", ...)` for additional lessons):\n",
    );
    let cov = collect_tool_playbooks_coverage(
        settings,
        playbooks,
        core_tools,
        max_pinned_bytes,
        already_rendered,
        Some(&mut out),
    );
    if cov.rendered_count == 0 {
        return None;
    }
    out.push_str("</tool_playbooks>");
    Some(out)
}

/// Formats a read-only working-knowledge brief for `tool_name` when it is newly
/// activated via `load_tools`, bounded by `max_pinned_bytes` and skipping full
/// re-inlining for any pinned source IDs in `already_inlined`.
#[must_use]
pub fn format_tool_load_brief_with_budget_and_excluded(
    settings: &KnowledgeSettings,
    tool_name: &str,
    max_pinned_bytes: usize,
    already_inlined: &HashSet<String>,
) -> Option<ToolBriefOutput> {
    let cfg = settings.tool_config(tool_name)?;
    if !cfg.brief_on_load {
        return None;
    }
    format_tool_brief_inner(
        settings,
        tool_name,
        cfg.inline_pinned,
        max_pinned_bytes,
        already_inlined,
    )
}

#[cfg(test)]
#[must_use]
pub fn format_tool_load_brief_with_budget(
    settings: &KnowledgeSettings,
    tool_name: &str,
    max_pinned_bytes: usize,
) -> Option<ToolBriefOutput> {
    format_tool_load_brief_with_budget_and_excluded(
        settings,
        tool_name,
        max_pinned_bytes,
        &HashSet::new(),
    )
}

#[cfg(test)]
#[must_use]
pub fn format_tool_load_brief_with_ids(
    settings: &KnowledgeSettings,
    tool_name: &str,
) -> Option<ToolBriefOutput> {
    format_tool_load_brief_with_budget(settings, tool_name, settings.max_pinned_brief_bytes)
}

#[cfg(test)]
#[must_use]
pub fn format_tool_load_brief(settings: &KnowledgeSettings, tool_name: &str) -> Option<String> {
    format_tool_load_brief_with_ids(settings, tool_name).map(|b| b.text)
}

#[must_use]
pub fn surface_briefs_for_loaded_tools(
    settings: &KnowledgeSettings,
    tool_names: &[String],
    max_tool_output_size: Option<usize>,
    max_output_bytes: usize,
    already_inlined: &HashSet<String>,
) -> LoadedToolBriefs {
    if !settings.tool_knowledge || tool_names.is_empty() || max_output_bytes == 0 {
        return LoadedToolBriefs::default();
    }

    let mut remaining_output = max_output_bytes;
    let mut remaining_pinned =
        effective_pinned_brief_budget(settings.max_pinned_brief_bytes, max_tool_output_size);
    let mut seen_inlined = already_inlined.clone();
    let mut inlined_source_ids = Vec::new();
    let mut briefed_tools = Vec::new();
    let mut briefs = Vec::new();

    for tool_name in tool_names {
        let output_pinned_cap = remaining_output.saturating_sub(256);
        let tool_pinned_budget = remaining_pinned.min(output_pinned_cap);
        if let Some(brief) = format_tool_load_brief_with_budget_and_excluded(
            settings,
            tool_name,
            tool_pinned_budget,
            &seen_inlined,
        ) {
            let needed = brief.text.len().saturating_add(2);
            if needed <= remaining_output {
                remaining_output = remaining_output.saturating_sub(needed);
                remaining_pinned = remaining_pinned.saturating_sub(brief.inlined_bytes);
                for id in brief.inlined_source_ids {
                    if seen_inlined.insert(id.clone()) {
                        inlined_source_ids.push(id);
                    }
                }
                briefed_tools.push(tool_name.clone());
                briefs.push(brief.text);
            } else if tool_pinned_budget > 0
                && let Some(titles_brief) = format_tool_load_brief_with_budget_and_excluded(
                    settings,
                    tool_name,
                    0,
                    &seen_inlined,
                )
                && titles_brief.text.len().saturating_add(2) <= remaining_output
            {
                remaining_output =
                    remaining_output.saturating_sub(titles_brief.text.len().saturating_add(2));
                remaining_pinned = 0;
                briefed_tools.push(tool_name.clone());
                briefs.push(titles_brief.text);
            }
        }
    }

    LoadedToolBriefs {
        text: briefs.join("\n\n"),
        inlined_source_ids,
        briefed_tools,
    }
}

#[must_use]
pub fn format_tool_use_brief_with_budget_and_excluded(
    settings: &KnowledgeSettings,
    tool_name: &str,
    max_pinned_bytes: usize,
    already_inlined: &HashSet<String>,
) -> Option<ToolBriefOutput> {
    let cfg = settings.tool_config(tool_name)?;
    if !cfg.brief_on_use {
        return None;
    }
    format_tool_brief_inner(
        settings,
        tool_name,
        cfg.inline_pinned,
        max_pinned_bytes,
        already_inlined,
    )
}

#[cfg(test)]
#[must_use]
pub fn format_tool_use_brief_with_budget(
    settings: &KnowledgeSettings,
    tool_name: &str,
    max_pinned_bytes: usize,
) -> Option<ToolBriefOutput> {
    format_tool_use_brief_with_budget_and_excluded(
        settings,
        tool_name,
        max_pinned_bytes,
        &HashSet::new(),
    )
}

#[cfg(test)]
#[must_use]
pub fn format_tool_use_brief(
    settings: &KnowledgeSettings,
    tool_name: &str,
) -> Option<ToolBriefOutput> {
    format_tool_use_brief_with_budget(settings, tool_name, settings.max_pinned_brief_bytes)
}

#[cfg(test)]
#[must_use]
pub fn format_tool_error_hints(
    settings: &KnowledgeSettings,
    tool_name: &str,
    error_text: &str,
) -> Option<String> {
    format_tool_error_hints_with_extra_collections(settings, tool_name, error_text, &[])
}

#[must_use]
pub fn format_tool_error_hints_with_extra_collections(
    settings: &KnowledgeSettings,
    tool_name: &str,
    error_text: &str,
    extra_collections: &[String],
) -> Option<String> {
    if !settings.tool_knowledge {
        return None;
    }
    let trimmed_tool = tool_name.trim();
    if trimmed_tool.is_empty()
        || trimmed_tool.eq_ignore_ascii_case(Tool::NAME)
        || trimmed_tool.eq_ignore_ascii_case(crate::tools::LOAD_TOOLS_NAME)
    {
        return None;
    }

    let raw_entry = settings.tools.get(trimmed_tool).or_else(|| {
        settings
            .tools
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(trimmed_tool))
            .map(|(_, v)| v)
    });
    if let Some(entry) = raw_entry
        && (!entry.enabled || !entry.lookup_on_error)
    {
        return None;
    }

    let mut collections = settings.resolved_tool_collections(trimmed_tool);
    for col in extra_collections {
        let trimmed = col.trim();
        if !trimmed.is_empty() && !collections.iter().any(|existing| existing == trimmed) {
            collections.push(trimmed.to_string());
        }
    }
    for col in settings.resolved_archon_error_collections() {
        if !collections.iter().any(|existing| existing == &col) {
            collections.push(col);
        }
    }
    if collections.is_empty() {
        return None;
    }

    let tokens = extract_error_signal_tokens(error_text);
    if tokens.is_empty() {
        return None;
    }
    let fts_expr = tokens
        .iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ");

    let conn = open_readonly_knowledge_db(settings)?;
    let no_exclusions = HashSet::new();
    let candidates = match query_chunks_in_collections(
        &conn,
        &fts_expr,
        &collections,
        &no_exclusions,
        MAX_ERROR_HINT_CANDIDATES,
    ) {
        Ok(hits) => hits,
        Err(err) => {
            tracing::debug!("Skipping tool error lookup for '{tool_name}': {err}");
            return None;
        }
    };

    let matched: Vec<QueryHit> = candidates
        .into_iter()
        .filter(|hit| hit_passes_error_precision(hit, &tokens))
        .take(MAX_ERROR_HINT_HITS)
        .collect();
    if matched.is_empty() {
        return None;
    }

    let mut out = format!("{TOOL_ERROR_HINT_HEADER_PREFIX}{tool_name}`]");
    for (idx, hit) in matched.iter().enumerate() {
        let header = format_hit_header(hit);
        let snippet = truncate_snippet_bytes(&hit.content, MAX_ERROR_HINT_CHARS);
        let _ = write!(out, "\n{}. {}\n{}", idx + 1, header, snippet);
    }
    Some(out)
}

/// Formats a compact one-line reminder to save a reusable lesson after
/// `tool_name` recovers from an earlier failure in the same session.
///
/// Whether unconfigured built-in tools nudge on recovery is controlled by
/// `ToolMeta::NUDGE_ON_RECOVERY_BY_DEFAULT` (via `KnowledgeSettings::tool_config`),
/// and can always be overridden per tool under `[knowledge.tools.<name>]`.
#[must_use]
pub fn format_tool_recovery_nudge(settings: &KnowledgeSettings, tool_name: &str) -> Option<String> {
    let cfg = settings.tool_config(tool_name)?;
    if !cfg.nudge_on_recovery {
        return None;
    }
    let write_col = settings.resolved_tool_write_collection(tool_name)?;
    Some(format!(
        "[Working knowledge: `{tool_name}` recovered after an earlier error. If the fix is reusable, record a concise lesson via `knowledge(action: \"add\", collection: \"{write_col}\", kind: \"lesson\", ...)`]"
    ))
}

/// Formats a compact one-line general learning reminder once per session after
/// `tool_name` has been used successfully (beyond error recovery).
#[must_use]
pub fn format_tool_use_nudge(settings: &KnowledgeSettings, tool_name: &str) -> Option<String> {
    let cfg = settings.tool_config(tool_name)?;
    if !cfg.nudge_on_use {
        return None;
    }
    let write_col = settings.resolved_tool_write_collection(tool_name)?;
    Some(format!(
        "[Working knowledge: if using `{tool_name}` uncovered a reusable preference, recipe, workflow pattern, or gotcha, record a concise entry via `knowledge(action: \"add\", collection: \"{write_col}\", ...)` — or `get` and update a pinned playbook first (skip routine calls).]"
    ))
}

/// Extracts bounded, distinctive search tokens from a tool call's JSON
/// arguments for `lookup_on_use`, prioritizing short parameter values (e.g.
/// `action`, `model`, `workflow`, `crate_name`) and technical tokens while
/// skipping large prose/file blobs.
fn extract_argument_signal_tokens(arguments: &serde_json::Value) -> Vec<String> {
    fn collect_strings<'a>(
        val: &'a serde_json::Value,
        depth: usize,
        short_strs: &mut Vec<&'a str>,
        long_strs: &mut Vec<&'a str>,
        scanned_bytes: &mut usize,
    ) {
        if depth > 4 || *scanned_bytes >= MAX_ARG_SCAN_BYTES {
            return;
        }
        match val {
            serde_json::Value::String(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() || trimmed.len() > MAX_ARG_STRING_BYTES {
                    return;
                }
                let take_len = trimmed.len().min(MAX_ARG_SCAN_BYTES - *scanned_bytes);
                let cut = trimmed.floor_char_boundary(take_len);
                let slice = &trimmed[..cut];
                if slice.is_empty() {
                    return;
                }
                *scanned_bytes += slice.len();
                if trimmed.len() <= 120 {
                    short_strs.push(slice);
                } else {
                    long_strs.push(slice);
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr.iter().take(16) {
                    collect_strings(item, depth + 1, short_strs, long_strs, scanned_bytes);
                }
            }
            serde_json::Value::Object(map) => {
                for v in map.values() {
                    collect_strings(v, depth + 1, short_strs, long_strs, scanned_bytes);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }

    let mut short_strs = Vec::new();
    let mut long_strs = Vec::new();
    let mut scanned = 0usize;
    collect_strings(arguments, 0, &mut short_strs, &mut long_strs, &mut scanned);

    let mut strong = Vec::new();
    let mut short_other = Vec::new();
    let mut general = Vec::new();
    let mut seen_strong = HashSet::new();
    let mut seen_short = HashSet::new();
    let mut seen_general = HashSet::new();

    let mut push_tokens = |text: &str, is_short: bool| {
        let mut current = String::new();
        let mut flush = |buf: &mut String| {
            if buf.is_empty() {
                return;
            }
            let lower = buf.to_lowercase();
            buf.clear();
            if lower.chars().count() < 3
                || lower.chars().all(|c| c.is_ascii_digit())
                || ERROR_QUERY_STOP_WORDS.contains(&lower.as_str())
            {
                return;
            }
            if is_strong_technical_token(&lower) {
                if strong.len() < MAX_USE_HINT_TOKENS && seen_strong.insert(lower.clone()) {
                    strong.push(lower);
                }
            } else if is_short {
                if short_other.len() < MAX_USE_HINT_TOKENS && seen_short.insert(lower.clone()) {
                    short_other.push(lower);
                }
            } else if general.len() < MAX_USE_HINT_TOKENS && seen_general.insert(lower.clone()) {
                general.push(lower);
            }
        };
        for ch in text.chars() {
            if ch.is_alphanumeric() || ch == '_' {
                current.push(ch);
            } else {
                flush(&mut current);
            }
        }
        flush(&mut current);
    };

    for s in short_strs {
        push_tokens(s, true);
    }
    for s in long_strs {
        push_tokens(s, false);
    }

    let mut out = Vec::with_capacity(MAX_USE_HINT_TOKENS);
    let mut emitted = HashSet::new();
    for tok in strong.into_iter().chain(short_other).chain(general) {
        if out.len() >= MAX_USE_HINT_TOKENS {
            break;
        }
        if emitted.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

/// Runs a high-precision, read-only FTS5 lookup against `tool_name`'s bound
/// collections using distinctive tokens from `arguments`, skipping any source
/// IDs already injected earlier in the session.
#[cfg(test)]
#[must_use]
pub fn format_tool_use_hints(
    settings: &KnowledgeSettings,
    tool_name: &str,
    arguments: &serde_json::Value,
    exclude_source_ids: &HashSet<String>,
) -> Option<ToolUseHints> {
    format_tool_use_hints_excluding_chunks(
        settings,
        tool_name,
        arguments,
        exclude_source_ids,
        &HashSet::new(),
    )
}

/// Formats argument-matched working-knowledge hints from `tool_name`'s mapped
/// collections using distinctive tokens from `arguments`, skipping both
/// full-source IDs already inlined in the session (`exclude_source_ids`) and
/// individual `(source_id, hit_header)` chunks already surfaced verbatim by
/// earlier `knowledge(action: "query")` calls (`exclude_chunk_keys`).
#[must_use]
pub fn format_tool_use_hints_excluding_chunks(
    settings: &KnowledgeSettings,
    tool_name: &str,
    arguments: &serde_json::Value,
    exclude_source_ids: &HashSet<String>,
    exclude_chunk_keys: &HashSet<(String, String)>,
) -> Option<ToolUseHints> {
    let cfg = settings.tool_config(tool_name)?;
    if !cfg.lookup_on_use {
        return None;
    }
    let collections = settings.resolved_tool_collections(tool_name);
    if collections.is_empty() {
        return None;
    }

    let tokens = extract_argument_signal_tokens(arguments);
    if tokens.is_empty() {
        return None;
    }
    let fts_expr = tokens
        .iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ");

    let conn = open_readonly_knowledge_db(settings)?;
    let candidates = match query_chunks_in_collections(
        &conn,
        &fts_expr,
        &collections,
        exclude_source_ids,
        MAX_USE_HINT_CANDIDATES,
    ) {
        Ok(hits) => hits,
        Err(err) => {
            tracing::debug!("Skipping tool argument lookup for '{tool_name}': {err}");
            return None;
        }
    };

    let mut seen_sources = HashSet::new();
    let matched: Vec<QueryHit> = candidates
        .into_iter()
        .filter(|hit| {
            !exclude_source_ids.contains(&hit.source_id)
                && !exclude_chunk_keys.contains(&(hit.source_id.clone(), format_hit_header(hit)))
                && hit_passes_error_precision(hit, &tokens)
                && seen_sources.insert(hit.source_id.clone())
        })
        .take(MAX_USE_HINT_HITS)
        .collect();
    if matched.is_empty() {
        return None;
    }

    let mut out = format!("[Working knowledge for `{tool_name}` (matched arguments)]");
    let mut source_ids = Vec::with_capacity(matched.len());
    for (idx, hit) in matched.iter().enumerate() {
        let header = format_hit_header(hit);
        let snippet = truncate_snippet_bytes(&hit.content, MAX_USE_HINT_CHARS);
        let _ = write!(out, "\n{}. {}\n{}", idx + 1, header, snippet);
        source_ids.push(hit.source_id.clone());
    }
    Some(ToolUseHints {
        text: out,
        source_ids,
    })
}

fn delete_by_id(conn: &Connection, id: &str) -> Result<usize> {
    let affected = conn.execute("DELETE FROM knowledge_sources WHERE id = ?1", params![id])?;
    Ok(affected)
}

fn delete_by_collection(conn: &Connection, collection: &str) -> Result<usize> {
    let affected = conn.execute(
        "DELETE FROM knowledge_sources WHERE collection = ?1",
        params![collection],
    )?;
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

fn format_hit_header(hit: &QueryHit) -> String {
    if hit.heading.is_empty() || hit.heading == hit.title {
        format!("[{} | {}]", hit.collection, hit.title)
    } else if let Some(sub) = hit
        .heading
        .strip_prefix(&hit.title)
        .and_then(|rest| rest.strip_prefix(" > "))
    {
        format!("[{} | {} > {}]", hit.collection, hit.title, sub)
    } else {
        format!("[{} | {} > {}]", hit.collection, hit.title, hit.heading)
    }
}

fn format_query_results(hits: &[QueryHit]) -> String {
    if hits.is_empty() {
        return "No matching knowledge chunks found.".to_string();
    }

    let mut out = format!("Found {} matching knowledge chunk(s):\n", hits.len());
    for (idx, hit) in hits.iter().enumerate() {
        let header = format_hit_header(hit);
        let meta_tag = format_source_meta_tag(hit.kind, hit.pinned);
        let _ = writeln!(
            out,
            "\n{}. {} (id: {} | bm25: {:.2} | {}{meta_tag})\n{}",
            idx + 1,
            header,
            hit.source_id,
            hit.score,
            hit.locator,
            hit.content
        );
    }
    out.trim_end().to_string()
}

fn format_collection_summary(collections: &[CollectionSummary]) -> String {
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
            "- [{}] {} {}, {} {}",
            c.collection, c.source_count, source_word, c.chunk_count, chunk_word
        );
    }
    out.push_str("\nPass `collection` with `action: \"list\"` to view individual sources, or use `action: \"query\"` to search.");
    out
}

fn format_source_list(sources: &[SourceSummary]) -> String {
    if sources.is_empty() {
        return "No indexed knowledge sources found.".to_string();
    }

    let mut out = format!("Indexed knowledge sources ({}):\n", sources.len());
    for s in sources {
        let meta_tag = format_source_meta_tag(s.kind, s.pinned);
        let chunk_word = if s.chunk_count == 1 {
            "chunk"
        } else {
            "chunks"
        };
        let _ = writeln!(
            out,
            "- {} | [{}{meta_tag}] \"{}\" ({} {}, {}) — {}",
            s.id,
            s.collection,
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

    let chunk_chars = ctx.config.knowledge.chunk_chars;
    let chunk_overlap = ctx.config.knowledge.chunk_overlap;

    if is_http_url(&target) {
        let (final_url, page_title, _kind, body) =
            capture_url_for_pin(&ctx.config, &target, Some(CaptureMode::Article), None).await?;
        let title = explicit_title.unwrap_or(page_title);
        let id = deterministic_source_id(&collection, "", &final_url);
        let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
        let outcome = upsert_source(
            &mut conn,
            &id,
            &collection,
            "",
            &title,
            &final_url,
            &body,
            args.kind,
            KnowledgeKind::Doc,
            args.pinned,
            chunk_chars,
            chunk_overlap,
        )?;
        return Ok(match outcome {
            UpsertOutcome::Unchanged => format!(
                "Knowledge source '{id}' in '{collection}' is unchanged (skipped re-indexing; locator: {final_url})."
            ),
            UpsertOutcome::MetadataUpdated { kind, pinned } => format!(
                "Updated metadata for knowledge source '{id}' in '{collection}' (kind: {}, pinned: {pinned}, locator: {final_url}).",
                kind.as_str()
            ),
            UpsertOutcome::Indexed {
                chunks: n,
                kind,
                pinned,
            } => format!(
                "Ingested URL into '{collection}' (kind: {}, pinned: {pinned}, id: {id}, {n} chunk(s), title: \"{title}\", locator: {final_url}).",
                kind.as_str()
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
        let id = deterministic_source_id(&collection, "", &locator);
        let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
        let outcome = upsert_source(
            &mut conn,
            &id,
            &collection,
            "",
            &title,
            &locator,
            &body,
            args.kind,
            KnowledgeKind::Doc,
            args.pinned,
            chunk_chars,
            chunk_overlap,
        )?;
        return Ok(match outcome {
            UpsertOutcome::Unchanged => format!(
                "Knowledge source '{id}' in '{collection}' is unchanged (skipped re-indexing; locator: {locator})."
            ),
            UpsertOutcome::MetadataUpdated { kind, pinned } => format!(
                "Updated metadata for knowledge source '{id}' in '{collection}' (kind: {}, pinned: {pinned}, locator: {locator}).",
                kind.as_str()
            ),
            UpsertOutcome::Indexed {
                chunks: n,
                kind,
                pinned,
            } => format!(
                "Ingested file into '{collection}' (kind: {}, pinned: {pinned}, id: {id}, {n} chunk(s), title: \"{title}\", locator: {locator}).",
                kind.as_str()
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
            let id = deterministic_source_id(&collection, "", &locator);
            match upsert_source(
                &mut conn,
                &id,
                &collection,
                "",
                &title,
                &locator,
                &body,
                args.kind,
                KnowledgeKind::Doc,
                args.pinned,
                chunk_chars,
                chunk_overlap,
            )? {
                UpsertOutcome::Indexed { chunks: n, .. } => {
                    indexed += 1;
                    total_chunks += n;
                }
                UpsertOutcome::MetadataUpdated { .. } => {
                    indexed += 1;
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
            "Ingested directory '{target}' into '{collection}'{cap_note}: {indexed} indexed ({total_chunks} chunk(s)), {unchanged} unchanged, {skipped} skipped."
        ));
    }

    bail!("Target path '{target}' is neither a regular file nor a directory.")
}

#[derive(Debug, Clone)]
struct SourceRecord {
    id: String,
    collection: String,
    title: String,
    locator: String,
    kind: KnowledgeKind,
    pinned: bool,
}

fn find_source_for_get(
    conn: &Connection,
    id: Option<&str>,
    collection: Option<&str>,
    title: Option<&str>,
) -> Result<Option<SourceRecord>> {
    let cols = "id, collection, title, locator, kind, pinned";

    let map_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<SourceRecord> {
        let kind_raw: String = row.get(4)?;
        let pinned_int: i64 = row.get(5)?;
        Ok(SourceRecord {
            id: row.get(0)?,
            collection: row.get(1)?,
            title: row.get(2)?,
            locator: row.get(3)?,
            kind: KnowledgeKind::from_db(&kind_raw),
            pinned: pinned_int != 0,
        })
    };

    if let Some(id) = id {
        let sql = format!("SELECT {cols} FROM knowledge_sources WHERE id = ?1 LIMIT 1");
        return Ok(conn.query_row(&sql, params![id], map_row).optional()?);
    }

    let mut clauses = Vec::new();
    let mut bind_params: Vec<SqlValue> = Vec::new();
    if let Some(col) = collection {
        bind_params.push(SqlValue::from(col.to_string()));
        clauses.push(format!("collection = ?{}", bind_params.len()));
    }
    if let Some(t) = title {
        bind_params.push(SqlValue::from(t.to_string()));
        clauses.push(format!("LOWER(title) = LOWER(?{})", bind_params.len()));
    }

    let sql = format!(
        "SELECT {cols}
         FROM knowledge_sources
         WHERE {}
         ORDER BY updated_at DESC
         LIMIT 1",
        clauses.join(" AND ")
    );
    Ok(conn
        .query_row(&sql, params_from_iter(bind_params), map_row)
        .optional()?)
}

/// Extracts a single Markdown section matching `section_query` (case-insensitive
/// exact match on heading text or breadcrumb first, then substring match),
/// spanning from the matched heading line through the line before the next
/// heading of equal or higher level.
fn extract_markdown_section<'a>(
    lines: &'a [&'a str],
    section_query: &str,
) -> Result<(String, &'a [&'a str])> {
    let needle = section_query
        .trim()
        .trim_start_matches('#')
        .trim()
        .to_ascii_lowercase();
    if needle.is_empty() {
        bail!("'section' filter cannot be empty.");
    }

    let mut fence: Option<(char, usize)> = None;
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut occurrences: Vec<(usize, usize, String, String)> = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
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
        if let Some((level, title)) = parse_atx_heading(line) {
            while heading_stack.last().is_some_and(|(lvl, _)| *lvl >= level) {
                heading_stack.pop();
            }
            heading_stack.push((level, title.clone()));
            let breadcrumb = heading_stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            occurrences.push((idx, level, title, breadcrumb));
        }
    }

    let matched_pos = occurrences
        .iter()
        .position(|(_, _, title, bc)| {
            title.eq_ignore_ascii_case(&needle) || bc.eq_ignore_ascii_case(&needle)
        })
        .or_else(|| {
            occurrences.iter().position(|(_, _, title, bc)| {
                title.to_ascii_lowercase().contains(&needle)
                    || bc.to_ascii_lowercase().contains(&needle)
            })
        });

    let Some(pos) = matched_pos else {
        if occurrences.is_empty() {
            bail!(
                "Section '{section_query}' not found (this knowledge source has no Markdown headings)."
            );
        }
        let available = occurrences
            .iter()
            .take(20)
            .map(|(_, lvl, title, _)| format!("{} {title}", "#".repeat(*lvl)))
            .collect::<Vec<_>>()
            .join(", ");
        bail!("Section '{section_query}' not found. Available headings: {available}.");
    };

    let (start_idx, matched_level, ref matched_title, _) = occurrences[pos];
    let end_idx = occurrences[pos + 1..]
        .iter()
        .find(|(_, lvl, _, _)| *lvl <= matched_level)
        .map_or(lines.len(), |(idx, _, _, _)| *idx);

    Ok((matched_title.clone(), &lines[start_idx..end_idx]))
}

fn run_get(args: KnowledgeArgs, ctx: &ToolContext) -> Result<String> {
    let id = args.id.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let collection = args
        .collection
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let title = args
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if id.is_none() && title.is_none() {
        bail!("Either 'id' or 'title' (with optional 'collection') is required for knowledge:get.");
    }

    let conn = open_knowledge_db(&ctx.config.knowledge)?;
    let Some(src) = find_source_for_get(&conn, id, collection, title)? else {
        if let Some(id) = id {
            bail!("No knowledge source found with id '{id}'.");
        }
        let t = title.unwrap_or_default();
        if let Some(col) = collection {
            bail!("No knowledge source found in collection '{col}' with title \"{t}\".");
        }
        bail!("No knowledge source found with title \"{t}\".");
    };

    let body = load_source_body(&conn, &src.id)?
        .ok_or_else(|| anyhow::anyhow!("Knowledge source '{}' has no stored content.", src.id))?;
    let all_lines: Vec<&str> = body.lines().collect();

    let (matched_section, target_lines): (Option<String>, &[&str]) = if let Some(sec) = args
        .section
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (sec_title, slice) = extract_markdown_section(&all_lines, sec)?;
        (Some(sec_title), slice)
    } else {
        (None, &all_lines)
    };

    let total_lines = target_lines.len();
    let req_start = args.start_line.unwrap_or(1).max(1);
    if total_lines > 0 && req_start > total_lines {
        bail!(
            "start_line ({req_start}) exceeds available line count ({total_lines}) for source '{}'.",
            src.id
        );
    }
    let req_end = args.end_line.unwrap_or(total_lines).min(total_lines);
    if total_lines > 0 && req_end < req_start {
        bail!("Invalid line range: end_line ({req_end}) < start_line ({req_start}).");
    }

    let meta_tag = format_source_meta_tag(src.kind, src.pinned);
    let section_note = matched_section
        .as_deref()
        .map(|s| format!(" | section: \"{s}\""))
        .unwrap_or_default();
    let header = format!(
        "[{}{meta_tag}] \"{}\" (id: {} | locator: {}{section_note})\n\n",
        src.collection, src.title, src.id, src.locator
    );

    let footer_reserve = 220usize;
    let body_budget = ctx
        .max_output_size
        .saturating_sub(header.len() + footer_reserve)
        .max(128);

    let mut content_out = String::new();
    let mut emitted_end = req_start.saturating_sub(1);
    let mut budget_truncated = false;

    if total_lines > 0 {
        for (offset, line) in target_lines[req_start - 1..req_end].iter().enumerate() {
            let line_no = req_start + offset;
            let sep_len = usize::from(!content_out.is_empty());
            if !content_out.is_empty() && content_out.len() + sep_len + line.len() > body_budget {
                budget_truncated = true;
                break;
            }
            if !content_out.is_empty() {
                content_out.push('\n');
            }
            if content_out.is_empty() && line.len() > body_budget {
                let cut = line.floor_char_boundary(body_budget.saturating_sub(3).max(1));
                content_out.push_str(&line[..cut]);
                content_out.push_str("...");
                emitted_end = line_no;
                budget_truncated = true;
                break;
            }
            content_out.push_str(line);
            emitted_end = line_no;
        }
    }

    let mut out = header;
    out.push_str(&content_out);

    let has_more_lines = emitted_end < total_lines;
    let is_partial = has_more_lines || budget_truncated || req_start > 1;
    if is_partial && total_lines > 0 {
        let section_arg = matched_section
            .as_deref()
            .map(|s| format!(", section: \"{s}\""))
            .unwrap_or_default();
        if has_more_lines {
            let next_start = emitted_end + 1;
            let _ = write!(
                out,
                "\n\n[Showing lines {req_start}..{emitted_end} of {total_lines}. Call `knowledge(action: \"get\", id: \"{}\"{section_arg}, start_line: {next_start})` to read more.]",
                src.id
            );
        } else if budget_truncated {
            let _ = write!(
                out,
                "\n\n[Showing lines {req_start}..{emitted_end} of {total_lines}; line {emitted_end} was truncated to fit max_output_size.]"
            );
        } else {
            let _ = write!(
                out,
                "\n\n[Showing lines {req_start}..{emitted_end} of {total_lines}.]"
            );
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct UpdatedSourceInfo {
    id: String,
    previous_id: Option<String>,
    collection: String,
    title: String,
    locator: String,
    kind: KnowledgeKind,
    pinned: bool,
}

enum UpdateOutcome {
    Reindexed {
        info: UpdatedSourceInfo,
        chunks: usize,
    },
    MetadataUpdated {
        info: UpdatedSourceInfo,
    },
    Unchanged {
        info: UpdatedSourceInfo,
    },
}

struct SourcePatch<'a> {
    collection: Option<&'a str>,
    title: Option<&'a str>,
    kind: Option<KnowledgeKind>,
    pinned: Option<bool>,
    content: Option<&'a str>,
}

struct ExistingSourceRow {
    collection: String,
    title: String,
    locator: String,
    content_hash: String,
    kind: KnowledgeKind,
    pinned: bool,
    raw_content: String,
}

fn update_source(
    conn: &mut Connection,
    id: &str,
    patch: SourcePatch<'_>,
    chunk_chars: usize,
    chunk_overlap: usize,
) -> Result<Option<UpdateOutcome>> {
    let tx = conn.transaction()?;

    let existing: Option<ExistingSourceRow> = tx
        .query_row(
            "SELECT collection, title, locator, content_hash, kind, pinned, raw_content
             FROM knowledge_sources
             WHERE id = ?1",
            params![id],
            |row| {
                let kind_raw: String = row.get(4)?;
                let pinned_int: i64 = row.get(5)?;
                Ok(ExistingSourceRow {
                    collection: row.get(0)?,
                    title: row.get(1)?,
                    locator: row.get(2)?,
                    content_hash: row.get(3)?,
                    kind: KnowledgeKind::from_db(&kind_raw),
                    pinned: pinned_int != 0,
                    raw_content: row.get(6)?,
                })
            },
        )
        .optional()?;

    let Some(existing) = existing else {
        return Ok(None);
    };

    let eff_collection = patch.collection.unwrap_or(&existing.collection).to_string();
    let eff_title = patch.title.unwrap_or(&existing.title).to_string();
    let eff_kind = patch.kind.unwrap_or(existing.kind);
    let eff_pinned = patch.pinned.unwrap_or(existing.pinned);

    let content_update = patch.content.and_then(|c| {
        let h = sha256_hex(c.as_bytes());
        (h != existing.content_hash).then_some((c, h))
    });
    let location_changed = eff_collection != existing.collection;
    let metadata_changed = location_changed
        || eff_title != existing.title
        || eff_kind != existing.kind
        || eff_pinned != existing.pinned;

    let target_id = if location_changed {
        deterministic_source_id(&eff_collection, "", &existing.locator)
    } else {
        id.to_string()
    };
    let id_changed = target_id != id;

    let info = UpdatedSourceInfo {
        id: target_id,
        previous_id: id_changed.then(|| id.to_string()),
        collection: eff_collection,
        title: eff_title,
        locator: existing.locator,
        kind: eff_kind,
        pinned: eff_pinned,
    };

    if content_update.is_none() && !metadata_changed {
        return Ok(Some(UpdateOutcome::Unchanged { info }));
    }

    if id_changed {
        let conflict: Option<String> = tx
            .query_row(
                "SELECT title FROM knowledge_sources WHERE id = ?1",
                params![&info.id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(existing_dest_title) = conflict {
            bail!(
                "Cannot move knowledge source '{id}' to collection '{}': destination id '{}' (locator: {}) already exists (title: \"{existing_dest_title}\").",
                info.collection,
                info.id,
                info.locator
            );
        }
    }

    let now = Utc::now().to_rfc3339();
    let kind_str = info.kind.as_str();
    let pinned_int = i64::from(info.pinned);

    if let Some((content, content_hash)) = content_update {
        let chunks = chunk_markdown(content, chunk_chars, chunk_overlap);

        if id_changed {
            tx.execute(
                "INSERT INTO knowledge_sources
                     (id, collection, scope, title, locator, content_hash, updated_at, kind, pinned, raw_content)
                 VALUES (?1, ?2, '', ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    &info.id,
                    &info.collection,
                    &info.title,
                    &info.locator,
                    &content_hash,
                    &now,
                    kind_str,
                    pinned_int,
                    content
                ],
            )?;
            {
                let mut stmt = tx.prepare(
                    "INSERT INTO knowledge_chunks (source_id, chunk_index, heading, content)
                     VALUES (?1, ?2, ?3, ?4)",
                )?;
                for (idx, chunk) in chunks.iter().enumerate() {
                    stmt.execute(params![&info.id, idx as i64, chunk.heading, chunk.content])?;
                }
            }
            tx.execute("DELETE FROM knowledge_sources WHERE id = ?1", params![id])?;
        } else {
            tx.execute(
                "DELETE FROM knowledge_chunks WHERE source_id = ?1",
                params![id],
            )?;
            tx.execute(
                "UPDATE knowledge_sources
                 SET collection = ?1,
                     scope = '',
                     title = ?2,
                     content_hash = ?3,
                     updated_at = ?4,
                     kind = ?5,
                     pinned = ?6,
                     raw_content = ?7
                 WHERE id = ?8",
                params![
                    &info.collection,
                    &info.title,
                    &content_hash,
                    &now,
                    kind_str,
                    pinned_int,
                    content,
                    id
                ],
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
        }
        tx.commit()?;
        Ok(Some(UpdateOutcome::Reindexed {
            info,
            chunks: chunks.len(),
        }))
    } else {
        if id_changed {
            tx.execute(
                "INSERT INTO knowledge_sources
                     (id, collection, scope, title, locator, content_hash, updated_at, kind, pinned, raw_content)
                 VALUES (?1, ?2, '', ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    &info.id,
                    &info.collection,
                    &info.title,
                    &info.locator,
                    &existing.content_hash,
                    &now,
                    kind_str,
                    pinned_int,
                    &existing.raw_content
                ],
            )?;
            tx.execute(
                "UPDATE knowledge_chunks SET source_id = ?1 WHERE source_id = ?2",
                params![&info.id, id],
            )?;
            tx.execute("DELETE FROM knowledge_sources WHERE id = ?1", params![id])?;
        } else {
            tx.execute(
                "UPDATE knowledge_sources
                 SET collection = ?1,
                     scope = '',
                     title = ?2,
                     updated_at = ?3,
                     kind = ?4,
                     pinned = ?5
                 WHERE id = ?6",
                params![
                    &info.collection,
                    &info.title,
                    &now,
                    kind_str,
                    pinned_int,
                    id
                ],
            )?;
        }
        tx.commit()?;
        Ok(Some(UpdateOutcome::MetadataUpdated { info }))
    }
}

fn validate_optional_non_empty<'a>(
    value: Option<&'a str>,
    field_name: &str,
) -> Result<Option<&'a str>> {
    match value {
        None => Ok(None),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("'{field_name}' cannot be empty for knowledge:update.");
            }
            Ok(Some(trimmed))
        }
    }
}

fn run_update(args: KnowledgeArgs, ctx: &ToolContext) -> Result<String> {
    let id = args
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("'id' is required for knowledge:update."))?;

    let collection = validate_optional_non_empty(args.collection.as_deref(), "collection")?;
    let title = validate_optional_non_empty(args.title.as_deref(), "title")?;
    let content = validate_optional_non_empty(args.content.as_deref(), "content")?;

    if collection.is_none()
        && title.is_none()
        && args.kind.is_none()
        && args.pinned.is_none()
        && content.is_none()
    {
        bail!(
            "At least one field ('pinned', 'title', 'content', 'collection', or 'kind') is required for knowledge:update."
        );
    }

    let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
    let patch = SourcePatch {
        collection,
        title,
        kind: args.kind,
        pinned: args.pinned,
        content,
    };
    let Some(outcome) = update_source(
        &mut conn,
        id,
        patch,
        ctx.config.knowledge.chunk_chars,
        ctx.config.knowledge.chunk_overlap,
    )?
    else {
        bail!("No knowledge source found with id '{id}'.");
    };

    Ok(match outcome {
        UpdateOutcome::Unchanged { info } => format!(
            "Knowledge source '{}' in '{}' (kind: {}, pinned: {}, title: \"{}\", locator: {}) is unchanged.",
            info.id,
            info.collection,
            info.kind.as_str(),
            info.pinned,
            info.title,
            info.locator
        ),
        UpdateOutcome::MetadataUpdated { info } => {
            let moved_note = info
                .previous_id
                .as_deref()
                .map(|prev| format!(" (moved from '{prev}')"))
                .unwrap_or_default();
            format!(
                "Updated metadata for knowledge source '{}'{moved_note} in '{}' (kind: {}, pinned: {}, title: \"{}\", locator: {}).",
                info.id,
                info.collection,
                info.kind.as_str(),
                info.pinned,
                info.title,
                info.locator
            )
        }
        UpdateOutcome::Reindexed { info, chunks } => {
            let moved_note = info
                .previous_id
                .as_deref()
                .map(|prev| format!(" (moved from '{prev}')"))
                .unwrap_or_default();
            format!(
                "Updated knowledge source '{}'{moved_note} in '{}' (kind: {}, pinned: {}, {chunks} chunk(s), title: \"{}\", locator: {}).",
                info.id,
                info.collection,
                info.kind.as_str(),
                info.pinned,
                info.title,
                info.locator
            )
        }
    })
}

impl ToolMeta for Tool {
    const NAME: &'static str = "knowledge";
    const DESCRIPTION: &'static str = "Search, read, store, update, ingest, list, or remove local knowledge in a dedicated SQLite FTS5 BM25 database (`knowledge.db`, configurable via `knowledge.db_path`). For lookups, call `query` directly — do NOT call `list` before or alongside `query`. Use `get` to read a specific source (or Markdown `section` / line range) verbatim by `id` or `collection` + `title`. Use `update` with `id` to partially modify an existing source in place (toggle `pinned`, rename `title`, change `kind`/`collection`, or replace `content`). Use `list` only for explicit inventory, curation, or finding IDs to `update` or `remove` (without `collection`, it returns a compact collection summary; pass `collection` to list individual sources). Supports collections, direct note/lesson storage (`add`, with `pinned: true` for tool playbooks), and Markdown-aware indexing of local files, directories, or HTTP(S) URLs (`ingest`).";
    const SUBACTIONS: &'static [&'static str] =
        &["query", "get", "add", "update", "ingest", "list", "remove"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "<query|get|add|update|ingest|list|remove> [args...] [collection=...]";
    const SHORT_SUMMARY: &'static str = "Search, read (`get`), add, update, ingest, list, or remove local knowledge via SQLite FTS5 BM25 (use `query` directly for lookups).";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = KnowledgeArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action")
            && Self::SUBACTIONS
                .iter()
                .any(|&sub| sub.eq_ignore_ascii_case(token))
        {
            &["action"]
        } else {
            match map
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
            {
                "query" => &["query", "collection"],
                "get" => &["id", "section"],
                "add" => &["collection", "content", "title"],
                "update" => &["id"],
                "ingest" => &["collection", "target", "title"],
                "list" => &["collection"],
                "remove" => &["id"],
                _ => &["collection"],
            }
        }
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        if let Some(&k) = Self::positional_keys(token, map)
            .iter()
            .find(|&&k| !map.contains_key(k))
        {
            let value = if k == "action" {
                token.to_ascii_lowercase()
            } else {
                token.to_string()
            };
            map.insert(k.into(), serde_json::Value::String(value));
        }
    }
}

/// If a completed `knowledge(action: "get", ...)` call returned the entire
/// verbatim source (no `section` filter, no `start_line`/`end_line`, not
/// paginated, and not truncated), extracts its canonical source ID from the
/// rendered header so `CoreEngine` can record it for session deduplication.
#[must_use]
pub fn extract_full_get_source_id(
    arguments: &serde_json::Value,
    output: &str,
    truncated: bool,
) -> Option<String> {
    if truncated {
        return None;
    }
    if arguments.get("action").and_then(serde_json::Value::as_str) != Some("get") {
        return None;
    }
    if arguments
        .get("section")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return None;
    }
    if arguments.get("start_line").is_some_and(|v| !v.is_null())
        || arguments.get("end_line").is_some_and(|v| !v.is_null())
    {
        return None;
    }
    let body = match output.rfind("\n\n[User attached a message]: ") {
        Some(idx) => &output[..idx],
        None => output,
    };
    if body
        .rsplit_once("\n\n")
        .is_some_and(|(_, tail)| tail.starts_with("[Showing lines "))
    {
        return None;
    }
    let first_line = body.lines().next()?;
    let (_, rest) = first_line.rsplit_once("\" (id: ")?;
    let (id, _) = rest.split_once(" | locator:")?;
    let id = id.trim();
    (!id.is_empty()).then(|| id.to_string())
}

/// If a completed, non-truncated `knowledge(action: "query", ...)` call
/// returned matching chunks, extracts each chunk's `(source_id, hit_header)`
/// pair from the rendered result headers so `CoreEngine` can skip re-injecting
/// those exact chunks via `lookup_on_use` without marking multi-chunk sources
/// as fully inlined in `injected_knowledge_sources`.
#[must_use]
pub fn extract_query_chunk_keys(
    arguments: &serde_json::Value,
    output: &str,
    truncated: bool,
) -> Vec<(String, String)> {
    if truncated {
        return Vec::new();
    }
    if arguments.get("action").and_then(serde_json::Value::as_str) != Some("query") {
        return Vec::new();
    }
    let body = match output.rfind("\n\n[User attached a message]: ") {
        Some(idx) => &output[..idx],
        None => output,
    };

    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    let mut open_fence: Option<(char, usize)> = None;

    for line in body.lines() {
        if let Some((fence_ch, fence_len)) = open_fence {
            if let Some(rest) = strip_up_to_3_spaces(line) {
                let count = rest.chars().take_while(|&c| c == fence_ch).count();
                if count >= fence_len && rest[count * fence_ch.len_utf8()..].trim().is_empty() {
                    open_fence = None;
                }
            }
            continue;
        }
        if let Some(fence) = parse_opening_fence(line) {
            open_fence = Some(fence);
            continue;
        }

        let digit_len = line.bytes().take_while(u8::is_ascii_digit).count();
        if digit_len == 0 {
            continue;
        }
        let Some(after_num) = line[digit_len..].strip_prefix(". ") else {
            continue;
        };
        let Some(without_close_paren) = after_num.strip_suffix(')') else {
            continue;
        };
        let Some((header, meta)) = without_close_paren.rsplit_once(" (id: ") else {
            continue;
        };
        if !(header.starts_with('[') && header.ends_with(']')) {
            continue;
        }
        let Some((id_raw, bm25_rest)) = meta.split_once(" | bm25:") else {
            continue;
        };
        let id = id_raw.trim();
        let Some((score_str, _)) = bm25_rest.trim_start().split_once(" | ") else {
            continue;
        };
        if id.is_empty() || score_str.parse::<f64>().is_err() {
            continue;
        }
        let key = (id.to_string(), header.to_string());
        if seen.insert(key.clone()) {
            keys.push(key);
        }
    }

    keys
}

pub(crate) async fn execute_with_injected_sources(
    args: KnowledgeArgs,
    ctx: &ToolContext,
    injected_sources: Option<&HashSet<String>>,
) -> Result<String> {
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
            let empty_set = HashSet::new();
            let excluded = injected_sources.unwrap_or(&empty_set);

            let conn = open_knowledge_db(&ctx.config.knowledge)?;
            let hits = query_chunks(
                &conn,
                &fts_expr,
                collection,
                args.kind,
                SourceIdFilter::Exclude(excluded),
                MAX_QUERY_CHUNKS_PER_SOURCE,
                limit,
            )?;
            if hits.is_empty() && !excluded.is_empty() {
                let inlined_matches = query_chunks(
                    &conn,
                    &fts_expr,
                    collection,
                    args.kind,
                    SourceIdFilter::Only(excluded),
                    1,
                    MAX_INLINED_FALLBACK_POINTERS,
                )?;
                if !inlined_matches.is_empty() {
                    return Ok(format_inlined_only_query_pointers(&inlined_matches));
                }
            }
            Ok(format_query_results(&hits))
        }

        KnowledgeAction::Get => run_get(args, ctx),

        KnowledgeAction::Add => {
            let collection = args
                .collection
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("'collection' is required for knowledge:add."))?;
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
            let id = deterministic_source_id(collection, "", &locator);

            let mut conn = open_knowledge_db(&ctx.config.knowledge)?;
            let outcome = upsert_source(
                &mut conn,
                &id,
                collection,
                "",
                &title,
                &locator,
                content,
                args.kind,
                KnowledgeKind::Note,
                args.pinned,
                ctx.config.knowledge.chunk_chars,
                ctx.config.knowledge.chunk_overlap,
            )?;
            Ok(match outcome {
                UpsertOutcome::Unchanged => format!(
                    "Knowledge note '{id}' in '{collection}' is unchanged (skipped re-indexing; locator: {locator})."
                ),
                UpsertOutcome::MetadataUpdated { kind, pinned } => format!(
                    "Updated metadata for knowledge note '{id}' in '{collection}' (kind: {}, pinned: {pinned}, title: \"{title}\", locator: {locator}).",
                    kind.as_str()
                ),
                UpsertOutcome::Indexed {
                    chunks: n,
                    kind,
                    pinned,
                } => format!(
                    "Stored knowledge note '{id}' in '{collection}' (kind: {}, pinned: {pinned}, {n} chunk(s), title: \"{title}\", locator: {locator}).",
                    kind.as_str()
                ),
            })
        }

        KnowledgeAction::Update => run_update(args, ctx),

        KnowledgeAction::Ingest => run_ingest(args, ctx).await,

        KnowledgeAction::List => {
            let collection = args
                .collection
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let conn = open_knowledge_db(&ctx.config.knowledge)?;
            if collection.is_some() || args.kind.is_some() {
                let sources = list_sources(&conn, collection, args.kind)?;
                Ok(format_source_list(&sources))
            } else {
                let collections = list_collections(&conn)?;
                Ok(format_collection_summary(&collections))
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
                let deleted = delete_by_id(&conn, id)?;
                if deleted == 0 {
                    bail!("No knowledge source found with id '{id}'.");
                }
                Ok(format!("Removed knowledge source '{id}'."))
            } else if let Some(collection) = collection {
                let deleted = delete_by_collection(&conn, collection)?;
                if deleted == 0 {
                    Ok(format!(
                        "No knowledge sources found in collection '{collection}'."
                    ))
                } else {
                    Ok(format!(
                        "Removed {deleted} knowledge source(s) from collection '{collection}'."
                    ))
                }
            } else {
                bail!("Either 'id' or 'collection' is required for knowledge:remove.");
            }
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        execute_with_injected_sources(args, ctx, None).await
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

        // 1. Add a note
        let add_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                content: Some(
                    "# Lifetimes\n\nBorrow checker validates references.\n\n## Elision\n\nCompiler infers common lifetime patterns.".into(),
                ),
                title: Some("Rust Lifetimes".into()),
                ..Default::default()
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
                content: Some(
                    "# Lifetimes\n\nBorrow checker validates references.\n\n## Elision\n\nCompiler infers common lifetime patterns.".into(),
                ),
                title: Some("Rust Lifetimes".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(dup_res.contains("unchanged"));

        // 3. Add a note in another collection
        let ops_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("ops".into()),
                content: Some(
                    "# Deployment\n\nRun systemd daemon-reload before restarting services.".into(),
                ),
                title: Some("Deploy Checklist".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(ops_res.contains("Stored knowledge note"));

        // 4. Query with punctuation-heavy input
        let q_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("elision: lifetime??? (NOT broken)".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q_res.contains("[rust | Rust Lifetimes > Lifetimes > Elision]"));
        assert!(q_res.contains("bm25:"));
        assert!(q_res.contains("note:rust-lifetimes"));

        // 5. Query filtered by collection
        let q_ops = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("systemd deployment".into()),
                collection: Some("ops".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(q_ops.contains("[ops | Deploy Checklist > Deployment]"));

        // 6. List with no collection (and whitespace-only collection) returns compact collection summary
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust".into()),
                content: Some("# Ownership\n\nEach value has a single owner.".into()),
                title: Some("Rust Ownership".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        for blank_col in [None, Some("   ".into())] {
            let list_summary = Tool::execute(
                KnowledgeArgs {
                    action: KnowledgeAction::List,
                    collection: blank_col,
                    ..Default::default()
                },
                &ctx,
            )
            .await
            .unwrap();
            assert!(list_summary.contains("Knowledge collections (3 sources, 4 chunks):"));
            assert!(list_summary.contains("- [ops] 1 source, 1 chunk"));
            assert!(list_summary.contains("- [rust] 2 sources, 3 chunks"));
            assert!(!list_summary.contains("Rust Lifetimes"));
            assert!(!list_summary.contains("note:rust-lifetimes"));
            assert!(list_summary.contains("Pass `collection`"));
        }

        // 6b. List with collection returns individual sources in that collection
        let list_rust = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                collection: Some("rust".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(list_rust.contains("Indexed knowledge sources (2):"));
        assert!(list_rust.contains("Rust Lifetimes"));
        assert!(list_rust.contains("Rust Ownership"));
        assert!(list_rust.contains("2 chunks"));
        assert!(list_rust.contains("note:rust-lifetimes"));
        assert!(!list_rust.contains("Deploy Checklist"));

        // 7. Delete note by deterministic ID and verify FTS5 cascade + integrity
        let rust_id = deterministic_source_id("rust", "", "note:rust-lifetimes");
        let rm_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                id: Some(rust_id),
                ..Default::default()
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
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(after_rm.contains("No matching knowledge chunks found."));

        // Clean up remaining collections
        let rm_rust = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                collection: Some("rust".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(rm_rust.contains("Removed 1 knowledge source(s)"));

        let rm_col = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Remove,
                collection: Some("ops".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(rm_col.contains("Removed 1 knowledge source(s)"));

        let empty_summary = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(empty_summary, "No indexed knowledge sources found.");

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
                content: Some("# Decoupling\n\nKnowledge lives in its own SQLite file.".into()),
                title: Some("Separate DB".into()),
                ..Default::default()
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
                ..Default::default()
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
                content: None,
                title: None,
                target: Some("docs/setup.md".into()),
                ..Default::default()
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
                content: None,
                title: None,
                target: Some("docs".into()),
                ..Default::default()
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
                ..Default::default()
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
                content: Some(
                    "# Overview\n\nThis section mentions quasar once in the body.".into(),
                ),
                title: Some("Body Match".into()),
                ..Default::default()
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
                content: Some("# Quasar\n\nDetailed documentation about radio sources.".into()),
                title: Some("Heading Match".into()),
                ..Default::default()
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
                limit: Some(2),
                ..Default::default()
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
    fn positional_keys_support_manual_slash_invocation() {
        let (call, _) =
            crate::tools::parse_manual_tool_call("knowledge query \"fts5 bm25\" docs").unwrap();
        assert_eq!(call.function.name, "knowledge");
        assert_eq!(call.function.arguments["action"], "query");
        assert_eq!(call.function.arguments["query"], "fts5 bm25");
        assert_eq!(call.function.arguments["collection"], "docs");

        let (call, _) =
            crate::tools::parse_manual_tool_call("knowledge QUERY \"fts5 bm25\" docs").unwrap();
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

        let (call, _) = crate::tools::parse_manual_tool_call(
            "knowledge update f2d26838243bee79 pinned=false title=\"Updated\"",
        )
        .unwrap();
        assert_eq!(call.function.arguments["action"], "update");
        assert_eq!(call.function.arguments["id"], "f2d26838243bee79");
        assert_eq!(call.function.arguments["pinned"], false);
        assert_eq!(call.function.arguments["title"], "Updated");

        let (call, _) = crate::tools::parse_manual_tool_call("knowledge").unwrap();
        assert_eq!(call.function.arguments["action"], "list");
    }

    #[tokio::test]
    async fn load_collection_catalog_is_readonly_and_includes_legacy_rows() {
        let tmp = tempfile::tempdir().unwrap();
        let nested_db = tmp.path().join("nonexistent_dir").join("knowledge.db");
        let settings = KnowledgeSettings {
            db_path: nested_db.to_string_lossy().into_owned(),
            ..KnowledgeSettings::default()
        };

        // Missing DB must return empty without creating directories or files.
        assert!(load_collection_catalog(&settings).is_empty());
        assert!(!nested_db.exists());
        assert!(!nested_db.parent().unwrap().exists());

        // An uninitialized SQLite file without the schema must gracefully return empty.
        let empty_db = tmp.path().join("empty.db");
        drop(Connection::open(&empty_db).unwrap());
        let empty_settings = KnowledgeSettings {
            db_path: empty_db.to_string_lossy().into_owned(),
            ..KnowledgeSettings::default()
        };
        assert!(load_collection_catalog(&empty_settings).is_empty());

        let mut ctx_a = test_ctx(&tmp);

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("image_gen".into()),
                content: Some("Krea2 Turbo defaults.".into()),
                title: Some("Krea2".into()),
                ..Default::default()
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
                content: Some("Global Rust tip.".into()),
                title: Some("Global Tip".into()),
                ..Default::default()
            },
            &ctx_a,
        )
        .await
        .unwrap();

        // Simulate a legacy workspace-scoped row left in an existing DB: it must
        // remain visible globally without requiring a destructive migration.
        {
            let mut conn = open_knowledge_db(&ctx_a.config.knowledge).unwrap();
            let legacy_id = deterministic_source_id("legacy-proj", "/old/workspace", "note:legacy");
            upsert_source(
                &mut conn,
                &legacy_id,
                "legacy-proj",
                "/old/workspace",
                "Legacy Note",
                "note:legacy",
                "Legacy workspace note stays readable.",
                None,
                KnowledgeKind::Note,
                None,
                ctx_a.config.knowledge.chunk_chars,
                ctx_a.config.knowledge.chunk_overlap,
            )
            .unwrap();
        }

        let catalog = load_collection_catalog(&ctx_a.config.knowledge);
        assert_eq!(
            catalog,
            vec![
                KnowledgeCollectionEntry {
                    name: "coder".into(),
                },
                KnowledgeCollectionEntry {
                    name: "image_gen".into(),
                },
                KnowledgeCollectionEntry {
                    name: "legacy-proj".into(),
                },
            ]
        );

        // Adding another source to an existing collection produces an identical catalog.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("image_gen".into()),
                content: Some("Second note on LoRA strengths.".into()),
                title: Some("LoRA".into()),
                ..Default::default()
            },
            &ctx_a,
        )
        .await
        .unwrap();
        let catalog_after = load_collection_catalog(&ctx_a.config.knowledge);
        assert_eq!(catalog_after, catalog);

        // `reload_knowledge_collections` respects `prompt_collections = false`.
        ctx_a.config.knowledge.prompt_collections = true;
        ctx_a.config.reload_knowledge_collections();
        assert_eq!(ctx_a.config.knowledge_collections, catalog);

        ctx_a.config.knowledge.prompt_collections = false;
        ctx_a.config.reload_knowledge_collections();
        assert!(ctx_a.config.knowledge_collections.is_empty());
    }

    #[test]
    fn output_indicates_failure_detects_errors_and_nonzero_exits() {
        assert!(output_indicates_failure("anything", true));
        assert!(!output_indicates_failure("all good", false));
        assert!(!output_indicates_failure("done\n[Exit code: 0]", false));
        assert!(output_indicates_failure("boom\n[Exit code: 101]", false));
        assert!(output_indicates_failure(
            "killed\n[Process terminated by signal]",
            false
        ));
        assert!(output_indicates_failure(
            "cargo test: FAILED (compilation error)\nerror[E0308]: mismatched types",
            false
        ));
        assert!(!output_indicates_failure(
            "cargo test: PASSED — 12 passed, 0 failed",
            false
        ));
        // Appended working-knowledge hints, truncation notices, and user feedback
        // must not mask an underlying non-zero exit status.
        assert!(output_indicates_failure(
            "error[E0308]: mismatched types\n[Exit code: 101]\n\n[TRUNCATED: Output exceeded the 4096 byte limit — 100 bytes were dropped. Content is incomplete.]\n\n[Working knowledge match for `cargo`]\n1. [coder | E0308]\nCast to f32.\n\n[User attached a message]: please check line 42",
            false
        ));
        assert!(output_indicates_failure(
            "boom\n[Process terminated by signal]\n\n[User attached a message]: retry cleanly",
            false
        ));
        assert!(!output_indicates_failure(
            "Finished dev\n\n[User attached a message]: looks great",
            false
        ));
    }

    #[test]
    fn extract_error_signal_tokens_filters_noise_and_keeps_identifiers() {
        let tokens = extract_error_signal_tokens(
            "Error: failed on line 42: error[E0308]: mismatched types in draw_text (code 101)",
        );
        assert!(tokens.contains(&"e0308".to_string()));
        assert!(tokens.contains(&"mismatched".to_string()));
        assert!(tokens.contains(&"draw_text".to_string()));
        assert!(!tokens.contains(&"error".to_string()));
        assert!(!tokens.contains(&"failed".to_string()));
        assert!(!tokens.contains(&"line".to_string()));
        assert!(!tokens.contains(&"42".to_string()));
        assert!(!tokens.contains(&"101".to_string()));

        // Multi-line compiler preamble (>20 crates) must not crowd out the real
        // diagnostic tokens near the bottom of stderr.
        let mut long_cargo = String::from("[STDERR]\n");
        for i in 0..25 {
            let _ = writeln!(long_cargo, "   Compiling dependencycrate{i} v0.1.{i}");
        }
        long_cargo.push_str(
            "error[E0308]: mismatched types\n   --> src/ui.rs:42:10\n    |\n 42 |     draw_text(\"hi\", 10.0, 20.0, 16u16, WHITE);\n[Exit code: 101]\n",
        );
        let long_tokens = extract_error_signal_tokens(&long_cargo);
        assert!(
            long_tokens.contains(&"e0308".to_string()),
            "expected e0308 to survive long preamble: {long_tokens:?}"
        );
        assert!(
            long_tokens.contains(&"mismatched".to_string()),
            "expected mismatched to survive long preamble: {long_tokens:?}"
        );
        assert!(
            long_tokens.contains(&"draw_text".to_string()),
            "expected draw_text to survive long preamble: {long_tokens:?}"
        );
    }

    #[tokio::test]
    async fn tool_working_knowledge_helpers_are_readonly_precise_and_respect_flags() {
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let missing_db = tmp.path().join("missing_dir").join("knowledge.db");
        let mut settings = KnowledgeSettings {
            db_path: missing_db.to_string_lossy().into_owned(),
            ..KnowledgeSettings::default()
        };
        settings.tools.insert(
            "image_gen".into(),
            ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        // Missing DB must return None without creating directories or files.
        assert!(format_tool_load_brief(&settings, "image_gen").is_none());
        assert!(
            format_tool_error_hints(&settings, "image_gen", "ComfyUI flux krea2 cfg")
                .is_none()
        );
        assert!(!missing_db.exists());
        assert!(!missing_db.parent().unwrap().exists());

        // Populate a real DB with notes across collections and scopes.
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "image_gen".into(),
            ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                ..ToolKnowledgeConfig::default()
            },
        );
        ctx.config.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                collections: vec!["rust-ecosystem".into(), "cargo".into()],
                write_collection: Some("cargo".into()),
                ..ToolKnowledgeConfig::default()
            },
        );

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("image_gen".into()),
                content: Some(
                    "# Krea2 Turbo\n\nComfyUI flux-krea2 requires cfg=1.0 and 4 to 8 steps.".into(),
                ),
                title: Some("Krea2 Turbo Defaults".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                query: None,
                collection: Some("rust-ecosystem".into()),
                content: Some(
                    "macroquad draw_text requires f32 font_size; passing u16 triggers E0308."
                        .into(),
                ),
                title: Some("macroquad draw_text E0308".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 1. Load brief lists titles and respects brief_on_load toggle.
        let brief = format_tool_load_brief(&ctx.config.knowledge, "image_gen").unwrap();
        assert!(brief.contains("Working knowledge for `image_gen` (collection `image_gen`):"));
        assert!(brief.contains("\"Krea2 Turbo Defaults\""));
        assert!(brief.contains("collection: \"image_gen\""));

        let mut no_brief = ctx.config.knowledge.clone();
        no_brief.tools.get_mut("image_gen").unwrap().brief_on_load = false;
        assert!(format_tool_load_brief(&no_brief, "image_gen").is_none());

        // Unconfigured tools get None.
        assert!(format_tool_load_brief(&ctx.config.knowledge, "read_file").is_none());

        // 2. Error hints match strong multi-token or technical-token errors.
        let hint = format_tool_error_hints(
            &ctx.config.knowledge,
                        "image_gen",
            "Error: ComfyUI rejected flux-krea2 workflow due to bad cfg",
        )
        .unwrap();
        assert!(hint.contains("[Working knowledge match for `image_gen`]"));
        assert!(hint.contains("Krea2 Turbo Defaults"));
        assert!(hint.contains("cfg=1.0"));

        // Strong technical identifier (E0308) matches across multi-collection binding for cargo.
        let cargo_hint = format_tool_error_hints(
            &ctx.config.knowledge,
                        "cargo",
            "error[E0308]: mismatched types in rendering widget",
        )
        .unwrap();
        assert!(cargo_hint.contains("macroquad draw_text E0308"));

        // Weak single generic word overlap (only "steps" matches out of unrelated words) is rejected.
        let noise = format_tool_error_hints(
            &ctx.config.knowledge,
                        "image_gen",
            "Error: network socket closed while verifying authentication steps",
        );
        assert!(
            noise.is_none(),
            "expected weak single-word overlap to be filtered out, got: {noise:?}"
        );

        // Unbound collection is never queried for another tool.
        let cross_tool = format_tool_error_hints(
            &ctx.config.knowledge,
                        "cargo",
            "ComfyUI flux-krea2 cfg error",
        );
        assert!(cross_tool.is_none());

        // 3. Recovery nudge targets write_collection and suggests `kind: "lesson"`.
        let nudge = format_tool_recovery_nudge(&ctx.config.knowledge, "cargo").unwrap();
        assert!(nudge.contains("`cargo` recovered"));
        assert!(nudge.contains("collection: \"cargo\""));
        assert!(nudge.contains("kind: \"lesson\""));

        let mut no_nudge = ctx.config.knowledge.clone();
        no_nudge.tools.get_mut("cargo").unwrap().nudge_on_recovery = false;
        assert!(format_tool_recovery_nudge(&no_nudge, "cargo").is_none());
    }

    #[tokio::test]
    async fn kind_and_pinned_prioritize_playbooks_lessons_and_filter() {
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                collections: vec!["rust".into()],
                ..ToolKnowledgeConfig::default()
            },
        );

        // 1. Add a pinned playbook and a lesson first.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("rust".into()),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(true),
                content: Some("Run fmt, clippy, test, build in order.".into()),
                title: Some("Pinned Verification Playbook".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("rust".into()),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                content: Some(
                    "draw_text requires f32 font_size; passing u16 triggers E0308.".into(),
                ),
                title: Some("Lesson: draw_text E0308".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // Re-adding identical content with updated `pinned = true` performs metadata-only update.
        let meta_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("rust".into()),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(true),
                content: Some(
                    "draw_text requires f32 font_size; passing u16 triggers E0308.".into(),
                ),
                title: Some("Lesson: draw_text E0308".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(meta_res.contains("Updated metadata"));

        // Re-adding identical content while omitting `kind`/`pinned` preserves existing metadata as unchanged.
        let preserved_res = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("rust".into()),
                content: Some(
                    "draw_text requires f32 font_size; passing u16 triggers E0308.".into(),
                ),
                title: Some("Lesson: draw_text E0308".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(preserved_res.contains("unchanged"), "{preserved_res}");

        // Unpin back to false explicitly so we test pinned > lesson > doc ordering distinctly.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("rust".into()),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                content: Some(
                    "draw_text requires f32 font_size; passing u16 triggers E0308.".into(),
                ),
                title: Some("Lesson: draw_text E0308".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 2. Ingest 10 newer reference docs into the same collection (fits within DEFAULT_MAX_TOOL_BRIEF_SOURCES = 50).
        let docs_dir = ctx.root.join("refdocs");
        std::fs::create_dir_all(&docs_dir).unwrap();
        for i in 0..10 {
            std::fs::write(
                docs_dir.join(format!("doc_{i:02}.md")),
                format!(
                    "# Reference Doc {i:02}\n\nBackground draw_text E0308 reference doc {i}.\n"
                ),
            )
            .unwrap();
        }
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                collection: Some("rust".into()),
                target: Some("refdocs".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // Pin one doc and re-ingest the entire directory without `pinned` -> must stay pinned & unchanged.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                collection: Some("rust".into()),
                pinned: Some(true),
                target: Some("refdocs/doc_00.md".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let reingest_dir = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                collection: Some("rust".into()),
                target: Some("refdocs".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            reingest_dir.contains("0 indexed") && reingest_dir.contains("10 unchanged"),
            "re-ingesting directory must preserve pinned doc without churning: {reingest_dir}"
        );
        // Unpin doc_00 again so the brief ordering assertions below stay clean.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Ingest,
                collection: Some("rust".into()),
                pinned: Some(false),
                target: Some("refdocs/doc_00.md".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // Load brief must surface pinned playbook first, then lesson, despite 10 newer docs!
        let brief = format_tool_load_brief(&ctx.config.knowledge, "cargo").unwrap();
        let pinned_pos = brief
            .find("[pinned] \"Pinned Verification Playbook\"")
            .expect("pinned playbook should appear in load brief");
        let lesson_pos = brief
            .find("[lesson] \"Lesson: draw_text E0308\"")
            .expect("lesson should appear in load brief");
        assert!(
            pinned_pos < lesson_pos,
            "pinned playbook must sort before unpinned lesson:\n{brief}"
        );
        // All 12 sources (1 pinned + 1 lesson + 10 docs) fit within the default cap, so no truncation.
        assert!(
            !brief.contains("... and"),
            "all sources should be listed:\n{brief}"
        );

        // Lowering `max_tool_brief_sources` truncates the brief while preserving priority order.
        let mut capped_settings = ctx.config.knowledge.clone();
        capped_settings.max_tool_brief_sources = 4;
        let capped_brief = format_tool_load_brief(&capped_settings, "cargo").unwrap();
        assert!(
            capped_brief.contains("[pinned] \"Pinned Verification Playbook\"")
                && capped_brief.contains("[lesson] \"Lesson: draw_text E0308\"")
                && capped_brief.contains("... and 8 more"),
            "capped brief should keep pinned+lesson and report 8 omitted:\n{capped_brief}"
        );

        // `0` clamps to 1 for briefs and does not suppress `<tool_playbooks>` snapshots.
        capped_settings.max_tool_brief_sources = 0;
        let min_brief = format_tool_load_brief(&capped_settings, "cargo").unwrap();
        assert!(
            min_brief.contains("[pinned] \"Pinned Verification Playbook\"")
                && min_brief.contains("... and 11 more"),
            "zero cap should clamp to 1 source:\n{min_brief}"
        );
        let playbooks = load_tool_playbooks_snapshot(&capped_settings);
        assert_eq!(
            playbooks.get("cargo").map(Vec::len),
            Some(1),
            "playbook snapshot must be decoupled from max_tool_brief_sources"
        );

        // Error hint lookup ranks the `lesson` above bulk `doc` entries matching the same tokens.
        let hint = format_tool_error_hints(
            &ctx.config.knowledge,
                        "cargo",
            "error[E0308]: draw_text font_size mismatch",
        )
        .unwrap();
        let first_line_idx = hint
            .find("1. [rust | Lesson: draw_text E0308]")
            .expect("lesson should rank #1 above ingested docs");
        assert!(first_line_idx > 0);

        // `query` and `list` respect optional `kind` filter.
        let lesson_list = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                kind: Some(KnowledgeKind::Lesson),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(lesson_list.contains("Indexed knowledge sources (1):"));
        assert!(lesson_list.contains("Lesson: draw_text E0308"));
        assert!(!lesson_list.contains("Reference Doc 00"));

        let doc_query = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("draw_text E0308".into()),
                collection: Some("rust".into()),
                kind: Some(KnowledgeKind::Doc),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(doc_query.contains("Reference Doc"));
        assert!(!doc_query.contains("Lesson: draw_text E0308"));
    }

    #[tokio::test]
    async fn tool_brain_inline_pinned_brief_arg_hints_and_use_nudge() {
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "image_gen".into(),
            ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                write_collection: Some("image_gen".into()),
                lookup_on_use: true,
                nudge_on_use: true,
                ..ToolKnowledgeConfig::default()
            },
        );

        // Add one pinned living playbook, one non-pinned lesson, and one workflow-specific note.
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("image_gen Playbook".into()),
                content: Some(
                    "Default to cinematic natural lighting and avoid over-saturated HDR bloom."
                        .into(),
                ),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Krea2 Turbo Recipe".into()),
                content: Some(
                    "For krea2_turbo generations, use cfg=1.0, steps=6, and concise subject prompts."
                        .into(),
                ),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 1. `format_tool_use_brief` inlines the pinned playbook excerpt and returns its source ID,
        //    while keeping non-pinned lessons titles-only.
        let brief = format_tool_use_brief(&ctx.config.knowledge, "image_gen").unwrap();
        assert!(
            brief
                .text
                .contains("[pinned] \"image_gen Playbook\"")
        );
        assert!(
            brief
                .text
                .contains("  Default to cinematic natural lighting"),
            "expected pinned body to be inlined, got:\n{}",
            brief.text
        );
        assert!(
            brief
                .text
                .contains("[lesson] \"Krea2 Turbo Recipe\"")
        );
        assert!(
            !brief.text.contains("(id:") && !brief.text.contains("id: \""),
            "working-knowledge brief should not include source IDs:\n{}",
            brief.text
        );
        assert!(
            brief
                .text
                .contains("knowledge(action: \"get\", collection: \"image_gen\", title: \"...\")"),
            "footer hint should reference collection + title:\n{}",
            brief.text
        );
        assert!(
            !brief.text.contains("For krea2_turbo generations"),
            "non-pinned lesson body should not be inlined in brief"
        );
        assert_eq!(brief.inlined_source_ids.len(), 1);

        // 2. Disabling `inline_pinned` suppresses pinned body excerpts and returns no inlined IDs.
        let mut titles_only = ctx.config.knowledge.clone();
        titles_only
            .tools
            .get_mut("image_gen")
            .unwrap()
            .inline_pinned = false;
        let brief_titles = format_tool_use_brief(&titles_only, "image_gen").unwrap();
        assert!(brief_titles.text.contains("image_gen Playbook"));
        assert!(
            !brief_titles
                .text
                .contains("Default to cinematic natural lighting")
        );
        assert!(brief_titles.inlined_source_ids.is_empty());

        // 3. Disabling `brief_on_use` suppresses `format_tool_use_brief`.
        let mut no_use_brief = ctx.config.knowledge.clone();
        no_use_brief
            .tools
            .get_mut("image_gen")
            .unwrap()
            .brief_on_use = false;
        assert!(format_tool_use_brief(&no_use_brief, "image_gen").is_none());

        // 4. `format_tool_use_hints` matches distinctive argument tokens and respects `exclude_source_ids`.
        let mut excluded: HashSet<String> = brief.inlined_source_ids.iter().cloned().collect();
        let args = serde_json::json!({
            "action": "krea2_turbo",
            "prompt": "a moody portrait in neon rain"
        });
        let hints = format_tool_use_hints(
            &ctx.config.knowledge,
                        "image_gen",
            &args,
            &excluded,
        )
        .unwrap();
        assert!(
            hints
                .text
                .contains("[Working knowledge for `image_gen` (matched arguments)]")
        );
        assert!(hints.text.contains("Krea2 Turbo Recipe"));
        assert_eq!(hints.source_ids.len(), 1);

        // Re-running with that source ID excluded deduplicates cleanly.
        excluded.extend(hints.source_ids.iter().cloned());
        assert!(
            format_tool_use_hints(
                &ctx.config.knowledge,
                                "image_gen",
                &args,
                &excluded
            )
            .is_none()
        );

        // Giant argument blobs (> MAX_ARG_STRING_BYTES) are skipped safely.
        let huge_args = serde_json::json!({
            "content": format!("krea2_turbo {}", "x".repeat(MAX_ARG_STRING_BYTES + 100))
        });
        assert!(
            format_tool_use_hints(
                &ctx.config.knowledge,
                                "image_gen",
                &huge_args,
                &HashSet::new()
            )
            .is_none()
        );

        // Disabling `lookup_on_use` suppresses argument hints.
        let mut no_arg_lookup = ctx.config.knowledge.clone();
        no_arg_lookup
            .tools
            .get_mut("image_gen")
            .unwrap()
            .lookup_on_use = false;
        assert!(
            format_tool_use_hints(&no_arg_lookup, "image_gen", &args, &HashSet::new())
                .is_none()
        );

        // 5. `format_tool_use_nudge` formats general-learning nudge and respects `nudge_on_use`.
        let nudge = format_tool_use_nudge(&ctx.config.knowledge, "image_gen").unwrap();
        assert!(nudge.contains("if using `image_gen` uncovered"));
        assert!(nudge.contains("collection: \"image_gen\""));
        assert!(nudge.contains("pinned playbook"));

        let mut no_use_nudge = ctx.config.knowledge.clone();
        no_use_nudge
            .tools
            .get_mut("image_gen")
            .unwrap()
            .nudge_on_use = false;
        assert!(format_tool_use_nudge(&no_use_nudge, "image_gen").is_none());

        // 6. Multi-chunk excluded pinned source (> MAX_USE_HINT_CANDIDATES chunks) must NOT
        //    starve an unseen matching source ranked behind it.
        let mut small_chunk_ctx = ctx.clone();
        small_chunk_ctx.config.knowledge.chunk_chars = 120;
        small_chunk_ctx.config.knowledge.chunk_overlap = 0;
        let big_pinned_body = (0..12)
            .map(|i| {
                format!(
                    "## Section {i}\nDetailed flux_kontext_pro guidance item {i} with padding text to force separate chunks."
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Huge Pinned Kontext Playbook".into()),
                content: Some(big_pinned_body),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(true),
                ..Default::default()
            },
            &small_chunk_ctx,
        )
        .await
        .unwrap();
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Flux Kontext Pro Lesson".into()),
                content: Some(
                    "Use flux_kontext_pro with guidance=2.5 for reference-preserving edits.".into(),
                ),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                ..Default::default()
            },
            &small_chunk_ctx,
        )
        .await
        .unwrap();

        let brief_big =
            format_tool_use_brief(&small_chunk_ctx.config.knowledge, "image_gen").unwrap();
        let excluded_pinned: HashSet<String> = brief_big.inlined_source_ids.into_iter().collect();
        let kontext_args = serde_json::json!({ "action": "flux_kontext_pro" });
        let kontext_hints = format_tool_use_hints(
            &small_chunk_ctx.config.knowledge,
                        "image_gen",
            &kontext_args,
            &excluded_pinned,
        )
        .expect("SQL-level exclusion must prevent multi-chunk pinned source from starving lesson");
        assert!(kontext_hints.text.contains("Flux Kontext Pro Lesson"));
        assert!(!kontext_hints.text.contains("Huge Pinned Kontext Playbook"));
    }

    #[tokio::test]
    async fn pinned_playbook_round_trips_losslessly_with_headings_fences_blank_lines_and_overlap() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        // Default chunk_chars = 1500, chunk_overlap = 200; build a >3.5 KiB Markdown
        // playbook with headings, fenced code blocks (containing `#` comments), blank
        // lines, and an oversized section that spans multiple overlapping chunks.
        let oversized_section = (0..25)
            .map(|i| {
                format!(
                    "Rule {i:02}: Use distinct natural lighting cues and concrete lens descriptors so unique_marker_{i:02} stays crisp."
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let playbook = format!(
            "# Image Gen Operating Manual\n\n\
             Intro paragraph explaining defaults.\n\n\
             ## Prompt Structure\n\n\
             {oversized_section}\n\n\
             ## Code Fence Example\n\n\
             ```json\n\
             # not a heading inside fence\n\
             {{\"cfg\": 1.0, \"steps\": 6}}\n\
             ```\n\n\
             ### Negative Prompts\n\n\
             Avoid plastic skin and over-saturated bloom."
        );
        assert!(
            playbook.len() > 2500,
            "playbook should span multiple chunks"
        );

        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Image Gen Operating Manual".into()),
                content: Some(playbook.clone()),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        let brief = format_tool_load_brief_with_ids(&ctx.config.knowledge, "image_gen")
            .expect("brief should be generated");

        // All Markdown headings, code fences, and blank lines must survive intact.
        assert!(brief.text.contains("  # Image Gen Operating Manual"));
        assert!(brief.text.contains("  ## Prompt Structure"));
        assert!(brief.text.contains("  ## Code Fence Example"));
        assert!(brief.text.contains("  # not a heading inside fence"));
        assert!(brief.text.contains("  ### Negative Prompts"));
        assert!(
            brief
                .text
                .contains("  Intro paragraph explaining defaults.\n\n  ## Prompt Structure"),
            "expected paragraph blank lines to be preserved:\n{}",
            brief.text
        );
        // Zero chunk-overlap duplication: every unique marker must appear exactly once.
        for i in 0..25 {
            let marker = format!("unique_marker_{i:02}");
            assert_eq!(
                brief.text.matches(&marker).count(),
                1,
                "expected '{marker}' to appear once (no overlap duplication)"
            );
        }
        assert_eq!(brief.inlined_source_ids.len(), 1);
    }

    #[tokio::test]
    async fn knowledge_get_reads_by_id_or_title_filters_sections_and_paginates() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        let doc = "\
# Playbook Title

Top intro line.

## Prompting

Prompt line one.
```sh
## Not A Real Heading
echo hi
```
Prompt line two.

### Sub Guidance

Sub detail line.

## Troubleshooting

Fix line A.
Fix line B.
Fix line C.";

        let add_out = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Image Playbook".into()),
                content: Some(doc.into()),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let id = add_out
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .expect("add output should include source id")
            .to_string();

        // 1. Get by exact ID returns verbatim Markdown.
        let by_id = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(by_id.contains("# Playbook Title"));
        assert!(by_id.contains("## Not A Real Heading"));
        assert!(by_id.contains("Fix line C."));

        // 2. Get by collection + case-insensitive title with section filter.
        let sec = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                collection: Some("image_gen".into()),
                title: Some("image playbook".into()),
                section: Some("## Prompting".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(sec.contains("## Prompting"));
        assert!(sec.contains("## Not A Real Heading"));
        assert!(sec.contains("### Sub Guidance"));
        assert!(
            !sec.contains("## Troubleshooting"),
            "section filter must stop before next equal-level heading:\n{sec}"
        );

        // 3. Missing section lists available headings.
        let missing = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(id.clone()),
                section: Some("Nonexistent".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap_err();
        let msg = format!("{missing:#}");
        assert!(msg.contains("Available headings"));
        assert!(msg.contains("## Troubleshooting"));

        // 4. Pagination respects tight `max_output_size` cleanly on line boundaries.
        let mut tight_ctx = ctx.clone();
        tight_ctx.max_output_size = 420;
        let long_doc = (1..=30)
            .map(|i| format!("Line {i:02}: deterministic payload text for pagination check."))
            .collect::<Vec<_>>()
            .join("\n");
        let add_long = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("docs".into()),
                title: Some("Long Doc".into()),
                content: Some(long_doc),
                ..Default::default()
            },
            &tight_ctx,
        )
        .await
        .unwrap();
        let long_id = add_long
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        let page1 = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(long_id.clone()),
                ..Default::default()
            },
            &tight_ctx,
        )
        .await
        .unwrap();
        assert!(page1.contains("Line 01:"));
        assert!(page1.contains("[Showing lines 1.."));
        assert!(page1.contains("start_line:"));
        assert!(!page1.contains("Line 30:"));

        let page_end = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(long_id),
                start_line: Some(29),
                end_line: Some(30),
                ..Default::default()
            },
            &tight_ctx,
        )
        .await
        .unwrap();
        assert!(page_end.contains("Line 29:"));
        assert!(page_end.contains("Line 30:"));
        assert!(page_end.contains("[Showing lines 29..30 of 30.]"));
    }

    #[tokio::test]
    async fn oversized_pinned_playbook_degrades_to_outline_and_excludes_from_inlined_ids() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );

        let huge_sections = (1..=8)
            .map(|i| {
                format!(
                    "## Section {i}\n\n{}\n",
                    format!("Detailed guidance paragraph for section {i}. ").repeat(18)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let body = format!("Opening overview for image_gen.\n\n{huge_sections}");
        assert!(body.len() > 5000);

        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Giant Playbook".into()),
                content: Some(body),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        let brief =
            format_tool_load_brief_with_budget(&ctx.config.knowledge, "image_gen", 1024)
                .expect("oversized brief should still render outline");
        assert!(
            brief.text.contains("Outline:"),
            "expected Markdown outline fallback:\n{}",
            brief.text
        );
        assert!(brief.text.contains("- ## Section 1"));
        assert!(brief.text.contains("knowledge(action: \"get\""));
        assert!(
            brief
                .text
                .contains("collection: \"image_gen\", title: \"Giant Playbook\", section: \"...\""),
            "outline pointer should reference collection + title:\n{}",
            brief.text
        );
        assert!(
            !brief.text.contains("(id:") && !brief.text.contains("id: \""),
            "outline brief should not include source IDs:\n{}",
            brief.text
        );
        assert!(
            brief.inlined_source_ids.is_empty(),
            "outlined playbook must NOT be marked fully inlined for lookup_on_use dedup"
        );

        // Batch helper agrees with outline exclusion when the pinned budget is tight.
        let mut tight_settings = ctx.config.knowledge.clone();
        tight_settings.max_pinned_brief_bytes = 1024;
        let tight_batch = surface_briefs_for_loaded_tools(
            &tight_settings,
                        &["image_gen".to_string()],
            None,
            32_768,
            &HashSet::new(),
        );
        assert!(tight_batch.inlined_source_ids.is_empty());
        assert_eq!(tight_batch.briefed_tools, vec!["image_gen".to_string()]);
        assert!(tight_batch.text.contains("Outline:"));

        // With generous budget, the batch helper reports the source ID as fully inlined.
        let mut generous_settings = ctx.config.knowledge.clone();
        generous_settings.max_pinned_brief_bytes = 32_768;
        let full_batch = surface_briefs_for_loaded_tools(
            &generous_settings,
                        &["image_gen".to_string()],
            None,
            32_768,
            &HashSet::new(),
        );
        assert_eq!(full_batch.inlined_source_ids.len(), 1);
        assert_eq!(full_batch.briefed_tools, vec!["image_gen".to_string()]);
    }

    #[tokio::test]
    async fn surface_briefs_for_loaded_tools_dedups_shared_collection_and_falls_back_to_titles() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["media".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        ctx.config.knowledge.tools.insert(
            "video_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["media".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );

        let body = format!(
            "## Shared Media Rules\n\n{}",
            "Media rule detail. ".repeat(30)
        );
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("media".into()),
                title: Some("Media Playbook".into()),
                content: Some(body),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        let tools = vec!["image_gen".to_string(), "video_gen".to_string()];

        // Generous output budget: first tool inlines the shared playbook, second tool dedups it.
        let batch = surface_briefs_for_loaded_tools(
            &ctx.config.knowledge,
                        &tools,
            Some(16_384),
            16_384,
            &HashSet::new(),
        );
        assert_eq!(batch.briefed_tools, tools);
        assert_eq!(batch.inlined_source_ids.len(), 1);
        assert_eq!(batch.text.matches("Shared Media Rules").count(), 1);
        assert!(
            batch
                .text
                .contains("Already inlined earlier in this session"),
            "second tool in same batch should dedup already-inlined source:\n{}",
            batch.text
        );
        assert!(
            batch
                .text
                .contains("knowledge(action: \"get\", collection: \"media\", title: \"Media Playbook\")"),
            "already-inlined pointer should reference collection + title:\n{}",
            batch.text
        );
        assert!(
            !batch.text.contains("(id:") && !batch.text.contains("id: \""),
            "brief should not include source IDs:\n{}",
            batch.text
        );

        // Tight output budget: cannot fit the inlined body, so degrades to titles-only
        // without marking the source ID as inlined.
        let titles_only = surface_briefs_for_loaded_tools(
            &ctx.config.knowledge,
                        &["image_gen".to_string()],
            Some(16_384),
            360,
            &HashSet::new(),
        );
        assert_eq!(titles_only.briefed_tools, vec!["image_gen".to_string()]);
        assert!(titles_only.inlined_source_ids.is_empty());
        assert!(titles_only.text.contains("Media Playbook"));
        assert!(!titles_only.text.contains("Shared Media Rules"));
    }

    #[test]
    fn split_trailing_working_knowledge_handles_single_multiple_and_non_brief_text() {
        let single = "Activated tool schema(s) for next turn: image_gen.\n\nWorking knowledge for `image_gen` (collection `image_gen`):\n- Playbook";
        let (body, kb) = split_trailing_working_knowledge(single);
        assert_eq!(body, "Activated tool schema(s) for next turn: image_gen.");
        assert_eq!(
            kb,
            Some("Working knowledge for `image_gen` (collection `image_gen`):\n- Playbook")
        );

        let multi = "Loaded/enabled: image_gen, video_gen\n\nWorking knowledge for `image_gen` (collection `image_gen`):\n- A\n\nWorking knowledge for `video_gen` (collection `video_gen`):\n- B";
        let (body, kb) = split_trailing_working_knowledge(multi);
        assert_eq!(body, "Loaded/enabled: image_gen, video_gen");
        assert_eq!(
            kb,
            Some(
                "Working knowledge for `image_gen` (collection `image_gen`):\n- A\n\nWorking knowledge for `video_gen` (collection `video_gen`):\n- B"
            )
        );

        // No paragraph break before the prefix -> not split.
        let plain = "Just text mentioning Working knowledge for `image_gen` inline.";
        assert_eq!(split_trailing_working_knowledge(plain), (plain, None));
    }

    #[test]
    fn effective_pinned_brief_budget_scales_with_model_max_tool_output_size() {
        assert_eq!(effective_pinned_brief_budget(32_768, Some(16_384)), 8_192);
        assert_eq!(effective_pinned_brief_budget(32_768, Some(131_072)), 32_768);
        assert_eq!(effective_pinned_brief_budget(32_768, Some(4096)), 2048);
        assert_eq!(effective_pinned_brief_budget(32_768, None), 32_768);
        assert_eq!(effective_pinned_brief_budget(0, Some(131_072)), 0);
    }

    #[tokio::test]
    async fn knowledge_get_single_oversized_line_does_not_suggest_duplicate_start_line() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.max_output_size = 512;

        let single_line = "x".repeat(2000);
        let add_out = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("docs".into()),
                title: Some("Single Giant Line".into()),
                content: Some(single_line),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let id = add_out
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        let out = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(id),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            out.contains("line 1 was truncated to fit max_output_size"),
            "expected explicit single-line truncation notice:\n{out}"
        );
        assert!(
            !out.contains("start_line: 1"),
            "must not suggest re-requesting the same start_line:\n{out}"
        );
    }

    #[test]
    fn sanitize_fts_query_strips_stop_words_with_all_stop_word_fallback() {
        assert_eq!(
            sanitize_fts_query("how to generate a video with txt2vid prompt tips"),
            Some("\"generate\" OR \"video\" OR \"txt2vid\" OR \"prompt\" OR \"tips\"".into())
        );
        // If every token is a conversational stop word, fall back to keeping them
        // instead of failing the search.
        assert_eq!(
            sanitize_fts_query("what is it"),
            Some("\"what\" OR \"is\" OR \"it\"".into())
        );
    }

    #[tokio::test]
    async fn query_caps_chunks_per_source_and_deduplicates_injected_sources() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.chunk_chars = 140;
        ctx.config.knowledge.chunk_overlap = 0;

        // Multi-section pinned doc with 25 distinct chunks all matching `minimax_prompt`
        // in both heading and body (far exceeding any heuristic `limit * 3` / `limit * 4`
        // candidate window) to verify SQL `ROW_NUMBER()` prevents multi-chunk starvation.
        let big_pinned = (1..=25)
            .map(|i| {
                format!(
                    "## minimax_prompt Ref Section {i}\n\nDetailed minimax_prompt reference rule {i} with extra words to split cleanly."
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let add_a = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("video_gen".into()),
                title: Some("Full Reference Guide".into()),
                content: Some(big_pinned),
                kind: Some(KnowledgeKind::Doc),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let id_a = add_a
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        // Second unpinned doc with 2 chunks matching `minimax_prompt`.
        let add_b = <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("video_gen".into()),
                title: Some("Base T2VA Guide".into()),
                content: Some(
                    "## T2VA Case\n\nUse minimax_prompt with integrated_multimodal_description for txt2vid.\n\n## Soundscape\n\nDescribe minimax_prompt ambient soundscape cleanly.".into(),
                ),
                kind: Some(KnowledgeKind::Doc),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let id_b = add_b
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        // 1. Without injected exclusions: Source A is capped at MAX_QUERY_CHUNKS_PER_SOURCE (2),
        //    so Source B surfaces instead of being crowded out by A's 5 chunks.
        let unfiltered = execute_with_injected_sources(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                collection: Some("video_gen".into()),
                query: Some("minimax_prompt".into()),
                limit: Some(6),
                ..Default::default()
            },
            &ctx,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            unfiltered.matches("Full Reference Guide").count(),
            MAX_QUERY_CHUNKS_PER_SOURCE,
            "expected per-source cap of {MAX_QUERY_CHUNKS_PER_SOURCE} for Source A:\n{unfiltered}"
        );
        assert!(
            unfiltered.contains("Base T2VA Guide"),
            "Source B should surface alongside capped Source A:\n{unfiltered}"
        );

        // 2. With Source A already inlined in session: Source A is skipped completely,
        //    returning only Source B's unseen chunks.
        let mut injected = HashSet::from([id_a.clone()]);
        let deduped = execute_with_injected_sources(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                collection: Some("video_gen".into()),
                query: Some("minimax_prompt".into()),
                limit: Some(6),
                ..Default::default()
            },
            &ctx,
            Some(&injected),
        )
        .await
        .unwrap();
        assert!(
            !deduped.contains("Full Reference Guide"),
            "already-inlined Source A must not be duplicated:\n{deduped}"
        );
        assert!(deduped.contains("Base T2VA Guide"), "{deduped}");

        // 3. With BOTH Source A and Source B already inlined: returns compact 1-line
        //    pointers instead of duplicating chunk bodies or reporting zero matches.
        injected.insert(id_b.clone());
        let all_inlined = execute_with_injected_sources(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                collection: Some("video_gen".into()),
                query: Some("minimax_prompt".into()),
                limit: Some(6),
                ..Default::default()
            },
            &ctx,
            Some(&injected),
        )
        .await
        .unwrap();
        assert!(
            all_inlined.contains("already inlined earlier in this session"),
            "expected compact pointer notice:\n{all_inlined}"
        );
        assert!(all_inlined.contains(&id_a), "{all_inlined}");
        assert!(all_inlined.contains(&id_b), "{all_inlined}");
        assert!(
            !all_inlined.contains("integrated_multimodal_description"),
            "fallback pointers must not duplicate chunk body text:\n{all_inlined}"
        );
    }

    #[test]
    fn extract_full_get_source_id_distinguishes_full_vs_partial_reads() {
        let full_output = "[video_gen | global | pinned, doc] \"Base Guide\" (id: 9f9b6f29daf9477b | locator: https://example.com)\n\n# Guide\nBody text.";
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                full_output,
                false,
            ),
            Some("9f9b6f29daf9477b".to_string())
        );
        // Title-based full `get` also resolves canonical ID from header.
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "collection": "video_gen", "title": "Base Guide"}),
                full_output,
                false,
            ),
            Some("9f9b6f29daf9477b".to_string())
        );
        // Section-filtered, line-range, paginated, truncated, or non-get calls return None.
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b", "section": "Case 1"}),
                full_output,
                false,
            ),
            None
        );
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b", "start_line": 1}),
                full_output,
                false,
            ),
            None
        );
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                &format!(
                    "{full_output}\n\n[Showing lines 1..10 of 40. Call `knowledge(...)` to read more.]"
                ),
                false,
            ),
            None
        );
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                full_output,
                true,
            ),
            None
        );
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "query", "query": "test"}),
                full_output,
                false,
            ),
            None
        );
        // Title containing `(id: ...)` must still extract the canonical header ID.
        let tricky_title = "[docs | global] \"Lookup by (id: fake)\" (id: 9f9b6f29daf9477b | locator: note:lookup)\n\nBody.";
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "collection": "docs", "title": "Lookup by (id: fake)"}),
                tricky_title,
                false,
            ),
            Some("9f9b6f29daf9477b".to_string())
        );
        // Missing ` | locator:` delimiter must not yield a bogus ID.
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "abc"}),
                "[docs | global] \"Title\" (id: abc)\n\nBody.",
                false,
            ),
            None
        );
        // Body mentioning `[Showing lines ` in the middle of the document is NOT pagination.
        let body_mentions_footer = "[docs | global] \"Pagination Docs\" (id: 9f9b6f29daf9477b | locator: note:pag)\n\nExample footer:\n\n[Showing lines 1..10 of 40.]\n\nEnd of note.";
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                body_mentions_footer,
                false,
            ),
            Some("9f9b6f29daf9477b".to_string())
        );
        // Trailing user feedback suffix does not mask either full or paginated reads.
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                &format!("{full_output}\n\n[User attached a message]: looks good"),
                false,
            ),
            Some("9f9b6f29daf9477b".to_string())
        );
        assert_eq!(
            extract_full_get_source_id(
                &serde_json::json!({"action": "get", "id": "9f9b6f29daf9477b"}),
                &format!(
                    "{full_output}\n\n[Showing lines 1..10 of 40. Call `knowledge(...)` to read more.]\n\n[User attached a message]: continue"
                ),
                false,
            ),
            None
        );
    }

    #[tokio::test]
    async fn knowledge_update_modifies_metadata_and_reindexes_content() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        ctx.config.knowledge.tools.insert(
            "video_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["video_gen".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );

        let added = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("video_gen".into()),
                kind: Some(KnowledgeKind::Doc),
                pinned: Some(true),
                title: Some("Full-Reference Guide".into()),
                content: Some("# Guide\n\nOriginal alpha_token guidance.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let id = added
            .split('\'')
            .nth(1)
            .expect("add response should contain quoted source id")
            .to_string();

        // Pinned source is present in the tool playbook snapshot before unpinning.
        let snap_before = load_tool_playbooks_snapshot(&ctx.config.knowledge);
        assert!(
            snap_before
                .get("video_gen")
                .is_some_and(|docs| docs.iter().any(|d| d.id == id)),
            "expected pinned source in video_gen playbook snapshot: {snap_before:?}"
        );

        // 1. Unpin in place without changing content or ID.
        let unpinned = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(id.clone()),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(unpinned.contains("Updated metadata"), "{unpinned}");
        assert!(unpinned.contains("pinned: false"), "{unpinned}");
        assert!(unpinned.contains(&id), "{unpinned}");

        let snap_after = load_tool_playbooks_snapshot(&ctx.config.knowledge);
        assert!(
            !snap_after
                .get("video_gen")
                .is_some_and(|docs| docs.iter().any(|d| d.id == id)),
            "unpinned source should no longer appear in playbook snapshot: {snap_after:?}"
        );

        let got = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(!got.contains("pinned"), "{got}");
        assert!(got.contains("Original alpha_token guidance."), "{got}");

        // 2. Repeating the same pin state is a no-op.
        let unchanged = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(id.clone()),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(unchanged.contains("is unchanged"), "{unchanged}");

        // 3. Update title, kind, and collection together (recomputes deterministic ID).
        let moved = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(id.clone()),
                collection: Some("coder".into()),
                kind: Some(KnowledgeKind::Lesson),
                title: Some("Refined Lesson".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let moved_id = deterministic_source_id("coder", "", "note:full-reference-guide");
        assert_ne!(moved_id, id);
        assert!(moved.contains("Updated metadata"), "{moved}");
        assert!(moved.contains(&moved_id), "{moved}");
        assert!(moved.contains(&format!("(moved from '{id}')")), "{moved}");
        assert!(moved.contains("in 'coder'"), "{moved}");
        assert!(moved.contains("kind: lesson"), "{moved}");
        assert!(moved.contains("title: \"Refined Lesson\""), "{moved}");

        let migrated_query = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                collection: Some("coder".into()),
                query: Some("alpha_token".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            migrated_query.contains("Refined Lesson"),
            "{migrated_query}"
        );
        assert!(migrated_query.contains("alpha_token"), "{migrated_query}");

        let old_list = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                collection: Some("video_gen".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(!old_list.contains(&id), "{old_list}");

        let new_list = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                collection: Some("coder".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(new_list.contains(&moved_id), "{new_list}");
        assert!(new_list.contains("Refined Lesson"), "{new_list}");
        assert!(new_list.contains("lesson"), "{new_list}");

        // 4. Replace content and verify FTS5 re-indexing + verbatim `get`.
        let reindexed = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(moved_id.clone()),
                content: Some("# Updated\n\nReplacement beta_token instructions.".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            reindexed.contains("Updated knowledge source"),
            "{reindexed}"
        );
        assert!(reindexed.contains("chunk(s)"), "{reindexed}");
        assert!(reindexed.contains("pinned: true"), "{reindexed}");

        let old_query = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("alpha_token".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(old_query.contains("No matching knowledge"), "{old_query}");

        let new_query = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("beta_token".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(new_query.contains("Refined Lesson"), "{new_query}");
        assert!(new_query.contains("beta_token"), "{new_query}");

        let got_after = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(moved_id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            got_after.contains("Replacement beta_token instructions."),
            "{got_after}"
        );
        assert!(got_after.contains("pinned, lesson"), "{got_after}");

        // 5. Re-submitting identical content with no metadata changes reports unchanged.
        let same_content = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(moved_id),
                content: Some("# Updated\n\nReplacement beta_token instructions.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(same_content.contains("is unchanged"), "{same_content}");
    }

    #[tokio::test]
    async fn knowledge_update_move_recomputes_id_avoids_upsert_collision_and_rejects_conflicts() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        // Add original note in `notes`.
        let orig_added = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("notes".into()),
                title: Some("Shared Rule".into()),
                content: Some("Original moved_rule_v1 content.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let orig_id = orig_added.split('\'').nth(1).unwrap().to_string();

        // Move to `coder` while also updating content in one call.
        let moved = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(orig_id.clone()),
                collection: Some("coder".into()),
                content: Some("Promoted moved_rule_v2 content.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        let promoted_id = deterministic_source_id("coder", "", "note:shared-rule");
        assert!(moved.contains(&promoted_id), "{moved}");
        assert!(
            moved.contains(&format!("(moved from '{orig_id}')")),
            "{moved}"
        );

        // Old ID no longer exists; old content token is purged from FTS5.
        let old_get = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(orig_id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await;
        assert!(old_get.is_err());
        let old_q = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Query,
                query: Some("moved_rule_v1".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(old_q.contains("No matching knowledge"), "{old_q}");

        // Re-adding at the OLD (collection, title) creates a fresh note without
        // overwriting or moving the promoted record.
        let readded = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("notes".into()),
                title: Some("Shared Rule".into()),
                content: Some("Fresh replacement_v3 content.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(readded.contains(&orig_id), "{readded}");

        let promoted_still_intact = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(promoted_id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            promoted_still_intact.contains("Promoted moved_rule_v2 content."),
            "{promoted_still_intact}"
        );
        assert!(
            promoted_still_intact.contains("[coder]"),
            "{promoted_still_intact}"
        );

        // Moving onto the already-occupied `(coder, note:shared-rule)` fails with conflict.
        let conflict = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some(orig_id.clone()),
                collection: Some("coder".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(
            conflict.to_string().contains("already exists"),
            "expected conflict error, got: {conflict}"
        );

        let orig_note_intact = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Get,
                id: Some(orig_id.clone()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(
            orig_note_intact.contains("Fresh replacement_v3 content."),
            "{orig_note_intact}"
        );

        // Re-adding at `(coder, Shared Rule)` upserts cleanly without duplicates.
        let upserted = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("coder".into()),
                title: Some("Shared Rule".into()),
                content: Some("Upserted moved_rule_v4 content.".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(upserted.contains(&promoted_id), "{upserted}");

        let coder_list = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::List,
                collection: Some("coder".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(
            coder_list.matches("Shared Rule").count(),
            1,
            "expected upsert to avoid duplicates:\n{coder_list}"
        );
    }

    #[tokio::test]
    async fn knowledge_update_validates_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        let err = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("'id' is required"), "{err}");

        let err = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some("deadbeef".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("At least one field"), "{err}");

        for (label, args) in [
            (
                "collection",
                KnowledgeArgs {
                    action: KnowledgeAction::Update,
                    id: Some("deadbeef".into()),
                    collection: Some("   ".into()),
                    ..Default::default()
                },
            ),
            (
                "title",
                KnowledgeArgs {
                    action: KnowledgeAction::Update,
                    id: Some("deadbeef".into()),
                    title: Some("".into()),
                    ..Default::default()
                },
            ),
            (
                "content",
                KnowledgeArgs {
                    action: KnowledgeAction::Update,
                    id: Some("deadbeef".into()),
                    content: Some(" \n\t ".into()),
                    ..Default::default()
                },
            ),
        ] {
            let err = Tool::execute(args, &ctx).await.unwrap_err();
            assert!(
                err.to_string()
                    .contains(&format!("'{label}' cannot be empty")),
                "expected empty error for {label}, got: {err}"
            );
        }

        let err = Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Update,
                id: Some("nonexistent123456".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("No knowledge source found"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn first_class_opt_out_tool_knowledge_works_without_explicit_config() {
        use crate::config::ToolKnowledgeConfig;

        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);
        assert!(ctx.config.knowledge.tools.is_empty());

        // 1. Before any entries exist: briefs, playbooks, and error hints are
        //    silent no-ops; routine plumbing tools (`read_file`, `edit_file`)
        //    stay quiet on recovery, while domain/external tools (`cargo`,
        //    `git`) nudge immediately for cold-start lesson capture.
        assert!(load_tool_playbooks_snapshot(&ctx.config.knowledge).is_empty());
        assert!(format_tool_load_brief(&ctx.config.knowledge, "cargo").is_none());
        assert!(
            format_tool_error_hints(&ctx.config.knowledge, "cargo", "E0308 mismatch").is_none()
        );
        assert!(format_tool_recovery_nudge(&ctx.config.knowledge, "read_file").is_none());
        assert!(format_tool_recovery_nudge(&ctx.config.knowledge, "edit_file").is_none());
        let cold_cargo_nudge = format_tool_recovery_nudge(&ctx.config.knowledge, "cargo").unwrap();
        assert!(
            cold_cargo_nudge.contains("collection: \"cargo\""),
            "{cold_cargo_nudge}"
        );
        let cold_git_nudge = format_tool_recovery_nudge(&ctx.config.knowledge, "git").unwrap();
        assert!(
            cold_git_nudge.contains("collection: \"git\""),
            "{cold_git_nudge}"
        );

        // 2. Store a pinned playbook and a troubleshooting lesson in `cargo`
        //    without declaring `[knowledge.tools.cargo]`.
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("cargo".into()),
                title: Some("Cargo Playbook".into()),
                content: Some("Always run clippy with all targets.".into()),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();
        Tool::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("cargo".into()),
                title: Some("E0308 borrow_checker fix".into()),
                content: Some("Symptom: E0308 borrow_checker mismatch. Fix: coerce slice.".into()),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 3. Playbook snapshot, load brief, error hints, and recovery nudge all
        //    activate automatically for `cargo`, while `read_file` stays quiet
        //    on recovery even if a note is added to `read_file`.
        let playbooks = load_tool_playbooks_snapshot(&ctx.config.knowledge);
        assert_eq!(playbooks.len(), 1);
        assert!(playbooks.contains_key("cargo"));
        assert!(playbooks["cargo"][0].body.contains("clippy"));

        let brief = format_tool_load_brief(&ctx.config.knowledge, "cargo").unwrap();
        assert!(brief.contains("Cargo Playbook"), "{brief}");
        assert!(brief.contains("Always run clippy"), "{brief}");

        let err_hint = format_tool_error_hints(
            &ctx.config.knowledge,
            "cargo",
            "error[E0308]: borrow_checker",
        )
        .unwrap();
        assert!(err_hint.contains("E0308 borrow_checker fix"), "{err_hint}");

        let cargo_nudge = format_tool_recovery_nudge(&ctx.config.knowledge, "cargo").unwrap();
        assert!(
            cargo_nudge.contains("collection: \"cargo\""),
            "{cargo_nudge}"
        );
        assert!(format_tool_recovery_nudge(&ctx.config.knowledge, "read_file").is_none());

        // 4. Explicit opt-in `[knowledge.tools.read_file]` enables recovery
        //    nudges for a quiet tool, while `nudge_on_recovery = false` can opt
        //    a domain tool out of recovery nudges without disabling briefs.
        ctx.config
            .knowledge
            .tools
            .insert("read_file".into(), ToolKnowledgeConfig::default());
        let rf_nudge = format_tool_recovery_nudge(&ctx.config.knowledge, "read_file").unwrap();
        assert!(rf_nudge.contains("collection: \"read_file\""), "{rf_nudge}");

        ctx.config.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                nudge_on_recovery: false,
                ..ToolKnowledgeConfig::default()
            },
        );
        assert!(format_tool_recovery_nudge(&ctx.config.knowledge, "cargo").is_none());
        assert!(format_tool_load_brief(&ctx.config.knowledge, "cargo").is_some());

        // 5. Explicit opt-out (`enabled = false`) disables all hooks for `cargo`
        //    even though `cargo` has entries in knowledge.db.
        ctx.config.knowledge.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                enabled: false,
                ..ToolKnowledgeConfig::default()
            },
        );
        assert!(load_tool_playbooks_snapshot(&ctx.config.knowledge).is_empty());
        assert!(format_tool_load_brief(&ctx.config.knowledge, "cargo").is_none());
        assert!(
            format_tool_error_hints(
                &ctx.config.knowledge,
                "cargo",
                "error[E0308]: borrow_checker"
            )
            .is_none()
        );
        assert!(format_tool_recovery_nudge(&ctx.config.knowledge, "cargo").is_none());
    }

    #[test]
    fn extract_query_chunk_keys_parses_headers_ignores_fences_and_truncation() {
        let query_args = serde_json::json!({"action": "query", "query": "Roslen"});
        let output = "\
Found 2 matching knowledge chunk(s):

1. [image_gen | Character LoRA: Roslen > MOSS-Image example] (id: 9a64148247ed27f9 | bm25: -6.18 | note:krea2-character-lora-roslen | lesson)
```markdown
1. [fake | Inside Fence] (id: fake123 | bm25: -1.00 | note:fake)
```

2. [image_gen | Krea2 Refusal-Reduction LoRA > Example invocation] (id: b87c459186b5115c | bm25: -5.26 | note:krea2-refusal-reduction-lora | lesson)
Body line here.

[User attached a message]: looks good";

        let keys = extract_query_chunk_keys(&query_args, output, false);
        assert_eq!(
            keys,
            vec![
                (
                    "9a64148247ed27f9".to_string(),
                    "[image_gen | Character LoRA: Roslen > MOSS-Image example]".to_string()
                ),
                (
                    "b87c459186b5115c".to_string(),
                    "[image_gen | Krea2 Refusal-Reduction LoRA > Example invocation]".to_string()
                ),
            ]
        );
        assert!(extract_query_chunk_keys(&query_args, output, true).is_empty());
        assert!(
            extract_query_chunk_keys(&serde_json::json!({"action": "get"}), output, false)
                .is_empty()
        );
        let pointers = "No new knowledge chunks found. Matching source(s) already inlined earlier in this session:\n- [image_gen | Playbook] (id: abc | lesson) — refer to the earlier brief/playbook.";
        assert!(extract_query_chunk_keys(&query_args, pointers, false).is_empty());
    }

    #[tokio::test]
    async fn archon_knowledge_snapshot_prompt_and_cross_tool_error_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(&tmp);

        // 1. Cold start: empty DB yields None snapshot and no prompt block.
        assert!(load_archon_knowledge_snapshot(&ctx.config.knowledge).is_none());
        assert!(
            format_archon_knowledge_for_prompt(
                &ctx.config.knowledge,
                None,
                DEFAULT_MAX_PINNED_BRIEF_BYTES,
            )
            .is_none()
        );

        // 2. Add a pinned playbook and several unpinned lessons to `archon`.
        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("archon".into()),
                title: Some("Archon Workflow Playbook".into()),
                content: Some("## Rules\nAlways prefer `repo_map` before raw search.".into()),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(true),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("archon".into()),
                title: Some("Wayland xdg_portal_timeout quirk".into()),
                content: Some(
                    "When `xdg_portal_timeout` occurs on Hyprland, restart xdg-desktop-portal-hyprland."
                        .into(),
                ),
                kind: Some(KnowledgeKind::Lesson),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        <Tool as AsyncTool>::execute(
            KnowledgeArgs {
                action: KnowledgeAction::Add,
                collection: Some("archon".into()),
                title: Some("Local mirror convention".into()),
                content: Some("Use the local CachyOS mirror when syncing packages.".into()),
                kind: Some(KnowledgeKind::Note),
                pinned: Some(false),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // 3. Cap title index at 1 -> snapshot loads 1 pinned doc, 1 title, total_titles = 2.
        ctx.config.knowledge.archon.max_brief_sources = 1;
        let snap = load_archon_knowledge_snapshot(&ctx.config.knowledge).unwrap();
        assert_eq!(snap.pinned.len(), 1);
        assert_eq!(snap.titles.len(), 1);
        assert_eq!(snap.total_titles, 2);
        // Lesson is prioritized ahead of note in the title index.
        assert_eq!(snap.titles[0].title, "Wayland xdg_portal_timeout quirk");

        let (block, cov) = format_archon_knowledge_for_prompt(
            &ctx.config.knowledge,
            Some(&snap),
            DEFAULT_MAX_PINNED_BRIEF_BYTES,
        )
        .unwrap();
        assert!(block.contains("<archon_knowledge>"));
        assert!(block.contains("Archon Workflow Playbook"));
        assert!(block.contains("Always prefer `repo_map`"));
        assert!(block.contains("Additional indexed entries:"));
        assert!(block.contains("[lesson] \"Wayland xdg_portal_timeout quirk\""));
        assert!(block.contains("... and 1 more"));
        assert_eq!(cov.inlined_source_ids.len(), 1);
        assert_eq!(cov.rendered_source_ids, cov.inlined_source_ids);
        assert_eq!(
            prompt_archon_knowledge_coverage(
                &ctx.config.knowledge,
                Some(&snap),
                DEFAULT_MAX_PINNED_BRIEF_BYTES,
            ),
            cov
        );

        // 4. When `inline_pinned = false`, pinned entries still appear in the title index.
        ctx.config.knowledge.archon.inline_pinned = false;
        ctx.config.knowledge.archon.max_brief_sources = 10;
        let titles_only = load_archon_knowledge_snapshot(&ctx.config.knowledge).unwrap();
        assert!(titles_only.pinned.is_empty());
        assert_eq!(titles_only.titles.len(), 3);
        let (block_titles, cov_titles) = format_archon_knowledge_for_prompt(
            &ctx.config.knowledge,
            Some(&titles_only),
            DEFAULT_MAX_PINNED_BRIEF_BYTES,
        )
        .unwrap();
        assert!(block_titles.contains("Indexed entries:"));
        assert!(block_titles.contains("[pinned] \"Archon Workflow Playbook\""));
        assert!(!block_titles.contains("Always prefer `repo_map`"));
        assert!(cov_titles.inlined_source_ids.is_empty());
        ctx.config.knowledge.archon.inline_pinned = true;

        // 5. Cross-tool error fallback: unrelated tool (`git`) surfaces the `archon` lesson
        //    when error tokens match with high precision.
        let hint = format_tool_error_hints(
            &ctx.config.knowledge,
            "git",
            "fatal: xdg_portal_timeout while invoking Hyprland credential helper",
        );
        assert!(
            hint.as_deref()
                .is_some_and(|h| h.contains("Wayland xdg_portal_timeout quirk")),
            "expected archon fallback error hint for git failure, got: {hint:?}"
        );

        // Disabling `archon.lookup_on_error` stops cross-tool fallback.
        ctx.config.knowledge.archon.lookup_on_error = false;
        assert!(
            format_tool_error_hints(
                &ctx.config.knowledge,
                "git",
                "fatal: xdg_portal_timeout while invoking Hyprland credential helper",
            )
            .is_none()
        );
        ctx.config.knowledge.archon.lookup_on_error = true;

        // Per-tool explicit opt-out still suppresses error hints even with Archon fallback on.
        ctx.config.knowledge.tools.insert(
            "git".into(),
            crate::config::ToolKnowledgeConfig {
                lookup_on_error: false,
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        assert!(
            format_tool_error_hints(
                &ctx.config.knowledge,
                "git",
                "fatal: xdg_portal_timeout while invoking Hyprland credential helper",
            )
            .is_none()
        );
    }

    #[test]
    fn pinned_brief_budget_and_coverage_helpers_stay_in_lockstep() {
        let make_doc = |id: &str, collection: &str, title: &str, body: &str| PinnedPlaybookDoc {
            id: id.into(),
            collection: collection.into(),
            title: title.into(),
            kind: KnowledgeKind::Note,
            body: body.into(),
        };

        // 1. PinnedBriefBudget enforces dedup, empty skip, 40-byte floor, and doc cap.
        let doc_small = make_doc("s1", "archon", "Small", "Short body text.");
        let doc_empty = make_doc("s_empty", "archon", "Empty", "   \n  ");
        let doc_large = make_doc(
            "s2",
            "archon",
            "Large",
            &format!("# Heading\n{}", "x".repeat(400)),
        );
        let doc_tail = make_doc("s3", "archon", "Tail", "Should not fit after floor.");

        let mut render_budget = PinnedBriefBudget::new(180);
        let mut measure_budget = PinnedBriefBudget::new(180);

        // First doc fits verbatim.
        let r1 = match render_budget.try_render_doc(&doc_small) {
            PinnedBudgetAttempt::Accepted(r) => r,
            _ => panic!("expected s1 accepted"),
        };
        let m1 = match measure_budget.try_measure_doc(&doc_small) {
            PinnedBudgetAttempt::Accepted(m) => m,
            _ => panic!("expected s1 measured"),
        };
        assert!(r1.is_full() && m1.is_full);
        assert_eq!(r1.as_str().len(), m1.bytes);
        assert_eq!(render_budget.used_bytes(), measure_budget.used_bytes());

        // Duplicate source is skipped without consuming budget.
        assert!(matches!(
            render_budget.try_render_doc(&doc_small),
            PinnedBudgetAttempt::AlreadySeen
        ));
        assert!(matches!(
            measure_budget.try_measure_doc(&doc_small),
            PinnedBudgetAttempt::AlreadySeen
        ));

        // Blank body is skipped without consuming budget.
        assert!(matches!(
            render_budget.try_render_doc(&doc_empty),
            PinnedBudgetAttempt::Empty
        ));
        assert!(matches!(
            measure_budget.try_measure_doc(&doc_empty),
            PinnedBudgetAttempt::Empty
        ));

        // Oversized doc degrades identically to outline in both paths.
        let r2 = match render_budget.try_render_doc(&doc_large) {
            PinnedBudgetAttempt::Accepted(r) => r,
            _ => panic!("expected s2 outline accepted"),
        };
        let m2 = match measure_budget.try_measure_doc(&doc_large) {
            PinnedBudgetAttempt::Accepted(m) => m,
            _ => panic!("expected s2 outline measured"),
        };
        assert!(!r2.is_full() && !m2.is_full);
        assert_eq!(r2.as_str().len(), m2.bytes);
        assert_eq!(render_budget.used_bytes(), measure_budget.used_bytes());

        // Remaining bytes below MIN_PINNED_ENTRY_BUDGET_BYTES triggers Exhausted.
        assert!(matches!(
            render_budget.try_render_doc(&doc_tail),
            PinnedBudgetAttempt::Exhausted
        ));
        assert!(matches!(
            measure_budget.try_measure_doc(&doc_tail),
            PinnedBudgetAttempt::Exhausted
        ));

        // 2. Archon coverage matches format across full + outline + duplicate + >8 cap.
        let settings = KnowledgeSettings {
            tool_knowledge: true,
            ..Default::default()
        };
        let mut pinned = vec![doc_small.clone(), doc_small.clone(), doc_empty.clone()];
        for i in 0..10 {
            pinned.push(make_doc(
                &format!("extra_{i}"),
                "archon",
                &format!("Extra {i}"),
                "Body content.",
            ));
        }
        let snap = ArchonKnowledgeSnapshot {
            collections: vec!["archon".into()],
            pinned,
            titles: Vec::new(),
            total_titles: 0,
        };
        let (_block, rendered_cov) =
            format_archon_knowledge_for_prompt(&settings, Some(&snap), 4096).unwrap();
        let measured_cov = prompt_archon_knowledge_coverage(&settings, Some(&snap), 4096);
        assert_eq!(measured_cov, rendered_cov);
        assert_eq!(
            rendered_cov.rendered_source_ids.len(),
            MAX_TOOL_BRIEF_PINNED_SOURCES
        );

        // 3. Tool playbook coverage preserves `covered_tools` even when already_rendered
        //    suppresses emitting a `<tool_playbooks>` block.
        let shared = make_doc("shared_id", "archon", "Shared", "Shared playbook.");
        let mut playbooks = BTreeMap::new();
        playbooks.insert("git".to_string(), vec![shared]);
        let core_tools = vec!["git".to_string()];
        let already: HashSet<String> = ["shared_id".to_string()].into_iter().collect();

        assert!(
            format_tool_playbooks_for_prompt_excluding(
                &settings,
                &playbooks,
                &core_tools,
                4096,
                &already,
            )
            .is_none()
        );
        let (covered, inlined) = prompt_tool_playbook_coverage_excluding(
            &settings,
            &playbooks,
            &core_tools,
            4096,
            &already,
        );
        assert_eq!(covered, vec!["git".to_string()]);
        assert!(inlined.is_empty());
    }
}
