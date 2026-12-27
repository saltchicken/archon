+++
abstract = true
description = "Abstract base: shared Civitai model-registration workflow — browser scraping, base-model→collection routing, common args (name/file/collection/url), and lesson storage. Extended by civitai-add-checkpoint and civitai-add-lora."
name = "base-civitai"
tools = [
    "browser",
    "knowledge",
    "ask_user",
]

[[args]]
description = "Model name or slug (e.g. dirty_moss_v3). Used for the title and default file path."
name = "name"
required = true
type = "string"

[[args]]
description = "Full ComfyUI model file path. Defaults to <base-model-prefix>/<Name>.safetensors — moss_image/ for MOSS Image, krea2/ for Krea2, minimax_h3/ for MiniMax H3."
name = "file"
required = false
type = "string"

[[args]]
description = "Target knowledge collection: image_gen or video_gen. If omitted, inferred from the base model (MOSS Image/Krea2 -> image_gen, MiniMax H3 -> video_gen); ask the user if it cannot be determined."
name = "collection"
required = false
type = "string"

[[args]]
description = "Civitai model page URL to scrape. If omitted, uses the current browser tab if it is a Civitai /models/... page."
name = "url"
required = false
type = "string"
+++
# Civitai Model Registration (Shared Base)

Register a new model from Civitai as a **lesson** in the correct knowledge collection so future generations know when and how to use it. This base defines the shared args, base-model routing, and workflow skeleton (steps 1–5). The concrete skill (`civitai-add-checkpoint` or `civitai-add-lora`) customizes **step 2** (page-extraction eval) and **step 4** (lesson content template), plus its own title format.

## Base-model routing
| Base model | Collection | File prefix |
|---|---|---|
| MOSS Image | `image_gen` | `moss_image/` |
| Krea2 | `image_gen` | `krea2/` |
| MiniMax H3 | `video_gen` | `minimax_h3/` |

> Multiple base models can share a collection (Krea2 + MOSS Image both use `image_gen`). Models from different base models are **incompatible** and must not be mixed in a single generation call.

## Shared args
- `{{name}}` — required. Model name/slug (e.g. `dirty_moss_v3`). Used for the title and default file path.
- `{{file}}` — optional. Full ComfyUI file path. **Default:** `<base-model-prefix>/{{Name}}.safetensors`. Prefer the int8/convrot variant if available (smaller VRAM footprint).
- `{{collection}}` — optional. Target collection (`image_gen` or `video_gen`). If omitted, infer from the base model; ask the user if it cannot be determined.
- `{{url}}` — optional. Civitai model page URL to scrape. If omitted, use the current active browser tab if it is a Civitai `/models/...` page.

## Shared workflow (steps 1–5)

1. **Get the model details.**
   - If `{{url}}` was provided, navigate: `browser(action: "goto", url: "{{url}}")`.
   - Otherwise confirm the active tab is a Civitai model page: `browser(action: "status")`. If it is not on a `/models/...` URL, ask the user for the model URL before continuing.

2. **Extract model details** from the page using the extraction eval defined by the concrete skill (checkpoint or LoRA). Read the returned snippets carefully — the **base model** determines the collection, file prefix, and title format (see routing table above). If a snippet is missing or unclear, do one more targeted eval or read a wider slice of `document.body.innerText` to find the description block.

3. **Determine collection + file path.**
   - **Collection:** use `{{collection}}` if provided; otherwise infer from the base model (MOSS Image/Krea2 → `image_gen`, MiniMax H3 → `video_gen`). If unknown, ask the user.
   - **File path:** use `{{file}}` if provided, else default `<base-model-prefix>/{{Name}}.safetensors`. Prefer the int8/convrot variant if available.
   - Confirm collection + file path with the user via `ask_user`, offering sensible defaults. If the user already gave you the file path in conversation, skip this confirmation and proceed.

4. **Save as a lesson** in the determined collection using the content template defined by the concrete skill:
   ```
   knowledge(action: "add", collection: "<image_gen or video_gen>", kind: "lesson", title: "<per concrete skill>", content: "<structured markdown>")
   ```

5. **Confirm** to the user with the saved title, file path, and a one-line summary of when to use it.

## Shared notes
- **Do not pin** these lessons — they are searchable knowledge for that generation type (image or video), not always-loaded working knowledge. Pin only on explicit user request.
- **Human-readable title:** convert the slug to a readable name (e.g. `dirty_moss_v3` → "Dirty-Moss V3").
