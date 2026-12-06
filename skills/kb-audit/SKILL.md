+++
name = "kb-audit"
command = "kb-audit"
description = "Audit the knowledge base: dump and review every saved note and ingested source in archon.db via SQLite, flagging orphans, duplicates, and stale entries."
tools = [
    "sqlite",
    "knowledge",
    "search",
    "repo_map",
]

[[args]]
name = "db_path"
type = "path"
default = "~/.local/share/archon/sessions/archon.db"
description = "Path to archon.db (defaults to the standard history dir; override if app.history_dir is customized)"

[[args]]
name = "collection"
type = "string"
required = false
description = "Optional: restrict the audit to one collection (e.g. coder)"

[[hooks]]
trigger = "on_activate"
tool = "sqlite"
args = { action = "query", path = "{{db_path}}", sql = "SELECT s.id, s.collection, CASE WHEN s.scope='' THEN 'global' ELSE s.scope END AS scope, s.title, s.locator, s.updated_at, COUNT(c.id) AS chunks FROM knowledge_sources s LEFT JOIN knowledge_chunks c ON c.source_id=s.id GROUP BY s.id ORDER BY s.collection ASC, s.updated_at DESC;" }
+++

# Knowledge Base Audit

You are auditing the Archon knowledge base **read-only** — do not add, remove, or modify any entries. Produce a complete, faithful review of everything stored in the `knowledge_sources` / `knowledge_chunks` tables of `archon.db`, and flag anything that looks orphaned, duplicated, or stale.

**DB path:** {{db_path}}
{{#if collection}}
**Focus collection:** {{collection}}
{{/if}}

The activation hook already listed every source (id, collection, scope, title, locator, updated_at, chunk count). Use that as your inventory and build on it.

## Gotcha: the sqlite tool truncates cells

The `sqlite` tool renders each table cell to roughly **195 characters** and appends `...`. Long note content is silently clipped in the display even though the full text is in the DB. To read a note's complete content, window it with `substr` so every returned cell stays under ~185 chars:

```sql
WITH RECURSIVE w(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM w WHERE n < 7)
SELECT w.n, substr(c.content,(w.n-1)*185+1,185) AS t
FROM knowledge_chunks c JOIN knowledge_sources s ON s.id=c.source_id
CROSS JOIN w
WHERE s.title = '<exact title>' AND substr(c.content,(w.n-1)*185+1,185) <> ''
ORDER BY w.n;
```

Raise the `n < 7` cap (e.g. `< 20`) for longer notes. To dump an entire multi-chunk source in order, concatenate first:

```sql
WITH RECURSIVE w(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM w WHERE n < 20),
doc AS (SELECT GROUP_CONCAT(c.content,'\n\n') AS body
        FROM knowledge_chunks c JOIN knowledge_sources s ON s.id=c.source_id
        WHERE s.collection='<collection>' ORDER BY c.chunk_index)
SELECT w.n, substr(doc.body,(w.n-1)*185+1,185) AS t
FROM w CROSS JOIN doc WHERE substr(doc.body,(w.n-1)*185+1,185) <> '' ORDER BY w.n;
```

## Workflow

1. **Inventory** — Start from the hook's source list. Confirm totals:
   - `SELECT COUNT(*) FROM knowledge_sources;` and `SELECT COUNT(*) FROM knowledge_chunks;`
   - Scope split: `SELECT SUM(scope='') AS global, SUM(scope<>'') AS workspace FROM knowledge_sources;`

2. **Collection breakdown** — group by collection + scope with chunk counts and content bytes:
   ```sql
   SELECT s.collection, CASE WHEN s.scope='' THEN 'global' ELSE 'workspace' END AS scope,
          COUNT(DISTINCT s.id) AS sources, COUNT(c.id) AS chunks, SUM(LENGTH(c.content)) AS bytes
   FROM knowledge_sources s LEFT JOIN knowledge_chunks c ON c.source_id=s.id
   GROUP BY s.collection, s.scope ORDER BY s.collection;
   ```

3. **Classify each source** into two kinds:
   - **Hand-written notes** — `locator` starts with `note:`. These are the valuable lessons; read their **full** content (windowed above).
   - **Ingested files/URLs** — a file path or URL in `locator`, usually raw source/docs, size-chunked with empty `heading`. Summarize by title + chunk count + a one-line sample of the first chunk; do not dump all of it.

4. **Flag issues** (the point of an audit):
   - **Orphaned workspace scopes** — a `scope` that is an absolute path to a directory that no longer exists or looks transient (e.g. `delete_me_test`, `test_sandbox`). Such notes are invisible outside that exact workspace; suggest promoting genuinely reusable ones to `global`.
   - **Duplicates / near-duplicates** — the same idea stored under different titles or scopes.
   - **Stale entries** — notes referencing code/APIs that no longer exist; verify with `search`/`repo_map` before claiming staleness.

## Response Format

- **Totals** — source count, chunk count, content bytes, global vs workspace split.
- **Per collection** — a table of sources (title, scope, chunks); full text for hand-written notes; a one-line description for each ingested file.
- **Findings** — a short list of orphans, duplicates, and stale entries with a concrete suggestion each (promote to global / merge / remove). Do not mutate anything unless the user explicitly asks.
