+++
command = "export-kb"
description = "Export all knowledge sources from knowledge.db into a single consolidated Markdown file, organized by collection with per-source metadata headers. Uses a chunked-append pattern (marker + edit_file) to build the file incrementally, avoiding one giant write."
name = "kb-export"
tools = [
    "knowledge",
    "create_file",
    "edit_file",
    "plan",
]

[[args]]
default = "knowledge_base.md"
description = "Output file path (relative to workspace)."
name = "out"
required = false
type = "path"

[[args]]
description = "Optional: restrict the export to a single collection (e.g. image_gen). Omit for all collections."
name = "collection"
required = false
type = "string"
+++
# Knowledge Base Export

Export every source from the Archon knowledge base into **one consolidated Markdown file** (`{{out}}`), organized by collection with per-source metadata headers. The goal is a faithful, verbatim dump that can be read standalone (e.g. pasted into another LLM session) without needing the `knowledge` tool.

{{#if collection}}
**Scope:** only the `{{collection}}` collection.
{{/if}}
{{#unless collection}}
**Scope:** all collections.
{{/unless}}

## Key Constraint: Chunked Append

The file can be large (hundreds to thousands of lines). Do **not** try to write it in a single `create_file` call. Instead, build it incrementally using an **append-marker pattern**:

1. Create the file with a header, TOC, and a sentinel marker `<!-- ARCHON-KB-APPEND -->` at the end.
2. For each batch of content, use `edit_file` to replace the marker with `<new content>\n\n<!-- ARCHON-KB-APPEND -->`.
3. After the final batch, remove the marker (replace it with empty string).

This keeps every `edit_file` call small enough to avoid stream timeouts and makes progress visible.

## Workflow

### 1. Inventory

Call `knowledge(action: "list")` (no collection filter unless `{{collection}}` is set) to get the full source inventory. Record for each source:
- `id`, `collection`, `title`, `kind` (note/lesson/doc), `pinned`, `locator`, `scope`

Group sources by collection. Determine the total count and chunk count for the header.

### 2. Read All Sources

For **each** source, call `knowledge(action: "get", id: "<id>")` to retrieve its full verbatim content. Do this in batches (3–5 at a time) to keep context manageable. Store each source's content in working memory.

> **Tip:** If a source is very long (e.g. an ingested doc with 20+ chunks), you can still `get` it in one call — the tool returns the full `raw_content`. Just be mindful of context window; if needed, use `start_line`/`end_line` to paginate.

### 3. Create the File Skeleton

Use `create_file` to write the initial skeleton:

```markdown
# Archon Knowledge Base

> Consolidated export of all local knowledge — **{N} sources, {M} chunks** across {K} collections.
> Generated: {YYYY-MM-DD}. All sources are {scope-description} used by the {tool-list} tools and archon tooling.

## Table of Contents

- [Collection A](#collection-a) — n sources
- [Collection B](#collection-b) — m sources
...

---

<!-- ARCHON-KB-APPEND -->
```

Fill in:
- **N** = total source count, **M** = total chunk count (from inventory), **K** = collection count.
- **TOC** entries: one per collection, with source count. Use GitHub-style anchor links (lowercase, spaces → dashes, strip special chars).
- **Scope description**: e.g. "global-scope lessons, notes, and docs" if all are global.
- **Tool list**: the collections that have tool associations (e.g. `image_gen`, `video_gen`, `browser`).

### 4. Append Content by Collection

For each collection (alphabetical or logical order), append a section:

```markdown
## {Collection Display Name}

### {Source Title}
*Type: {kind} · scope: {scope}{ · pinned: yes if pinned}{ · locator: {locator} if present}*

{full verbatim content from knowledge get}

---
```

**Formatting rules:**
- Collection heading: `##` level. Convert collection name to a readable title (e.g. `image_gen` → "Image Generation", `rust_serde` → "Rust / Serde", `browser` → "Browser").
- Source heading: `###` level, using the source's `title` field verbatim.
- Metadata line: italic, one line. Include `kind`, `scope`, and conditionally `pinned: yes` and `locator`. Omit fields that are absent/default.
- Content: paste the full verbatim content from `knowledge get`. Do **not** summarize, reformat, or truncate. Preserve all code blocks, tables, lists, and formatting exactly as stored.
- Separator: a `---` horizontal rule between sources (and after the last source in a collection, before the next collection heading).

**Batch size:** append 1–3 sources per `edit_file` call depending on their length. Short lessons (a few paragraphs) can be batched together; long docs (hundreds of lines) should go one at a time. The goal is to keep each `edit_file` replacement under ~200 lines of new content.

### 5. Finalize

After all collections are appended:
1. Remove the `<!-- ARCHON-KB-APPEND -->` marker (replace with empty string via `edit_file`).
2. Verify the file: read the first 40 lines and last 10 lines to confirm the header/TOC and final content are intact.
3. Report to the user: total line count, collection breakdown, and any sources that were skipped or truncated (should be none).

## Plan Management

Use `plan` to track progress across collections, especially for large knowledge bases (10+ sources):

- Add one task per collection (e.g. "Append browser + rust_serde", "Append image_gen (15 sources)", "Append video_gen (9 sources)").
- Remove each task as it completes.
- This makes the work resumable if a stream interruption occurs mid-export.

## Error Recovery

- **Stream interruption during `edit_file`:** The file is in a valid state (marker still present). Simply re-issue the same append for the interrupted batch. Check the current line count with `read_file` to confirm where you left off.
- **Source content too long for one append:** Split it into two appends — first half + marker, then second half + marker. The `---` separator goes after the complete source, not between halves.
- **Duplicate or missing source in inventory:** Cross-check with `knowledge(action: "list", collection: "<name>")` to confirm.

## Notes

- **Verbatim is critical.** This file is a faithful export, not a summary. Preserve all code blocks, JSON examples, tables, and formatting exactly as stored in the knowledge base.
- **No content transformation.** Do not add commentary, reorganize sections within a source, or fix typos. The file should be a 1:1 dump.
- **Idempotent re-runs.** If `{{out}}` already exists, overwrite it (use `create_file` with `overwrite: true` for the skeleton). The append pattern naturally rebuilds from scratch.
- **Collection display names:** use a readable title for each collection heading. Common mappings: `browser` → "Browser", `rust_serde` → "Rust / Serde", `krea2_lora_training` → "Krea 2 LoRA Training", `image_gen` → "Image Generation", `video_gen` → "Video Generation". For unknown collections, title-case the name.
