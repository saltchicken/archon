+++
name = "learn"
description = "Quickly store a lesson, pattern, or decision in the knowledge base"
tools = ["knowledge"]

[[args]]
name = "topic"
type = "string"
required = true
description = "What to remember — the lesson, pattern, decision, or gotcha"

[[args]]
name = "collection"
type = "string"
required = false
default = "coder"
description = "Target collection (default: coder)"
+++

# Store Knowledge

Store the following in the knowledge base:

**What**: {{topic}}
**Collection**: {{collection}}

## Instructions

1. Use `knowledge:add` with `scope = "workspace"` to tie it to this project.
2. Derive a clear, specific, searchable title from the topic.
   - Good: `"Migration runner requires PG14+ for GENERATED ALWAYS columns"`
   - Bad: `"db notes"`, `"postgres stuff"`
3. If the content covers multiple distinct ideas, split into separate
   `knowledge:add` calls — one chunk per idea. BM25 ranks per-chunk, so
   focused entries retrieve better.
4. Confirm what was stored: show the title, collection, and chunk count.
