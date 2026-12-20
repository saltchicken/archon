+++
name = "curate"
description = "Review, prune, merge, and reorganize the knowledge base"
tools = [
    "knowledge",
    "read_file",
    "search",
    "repo_map",
]

[[hooks]]
trigger = "on_activate"
tool = "knowledge"
args = { action = "list" }
+++

# Knowledge Curation

You are reviewing the project's knowledge base. The hook above returned a
compact summary of collections, scopes, and counts. Use that overview as your
starting point.

## Workflow

1. **Survey** — Read the collection summary from the hook output, then call
   `knowledge` with `action = "list"` and `collection = "<name>"` for each
   collection you want to inspect to see its individual sources, IDs, chunk
   counts, and timestamps. If a specific collection was requested in `{{args}}`,
   focus there.

2. **Verify against codebase** — For each entry that looks potentially stale,
   use `read_file`, `search`, or `repo_map` to check whether the referenced
   code, API, or pattern still exists. Do not remove entries based on
   assumption alone.

3. **Act** — Apply the appropriate operation:

   - **Remove** entries that are factually wrong, reference deleted code, or
     are fully superseded by a newer entry.
   - **Merge** duplicates: remove the weaker entry, then `knowledge:add` a
     consolidated version that combines the unique information from both.
   - **Update** partially correct entries: remove the old one, re-add with
     corrected content. Keep the same title if it still fits.
   - **Keep** entries that are accurate and non-redundant, even if old.

4. **Report** — Summarize what you removed, merged, updated, and kept, with
   brief reasoning for each action.

## Quality Rules

- Prefer updating over deleting when a note is partially correct.
- Keep titles specific and searchable — they are what BM25 ranks on.
  Good: `"Auth token refresh uses sliding window"`
  Bad: `"notes"`, `"auth stuff"`, `"misc"`
- Aim for the `coder` collection to stay under ~30 sources so pre-turn
  retrieval stays fast and relevant.
- Always use `scope = "workspace"` when re-adding workspace-scoped content.
