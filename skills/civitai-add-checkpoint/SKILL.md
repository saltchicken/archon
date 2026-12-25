+++
command = "civitai-add-checkpoint"
description = "Register a new checkpoint model in the correct knowledge collection (image_gen or video_gen, chosen by base model): scrape its Civitai model page for description/recommended settings/base model, confirm file path, and store it as a pinned lesson with an example invocation showing unet_name override."
name = "civitai-add-checkpoint"
tools = [
    "browser",
    "knowledge",
    "ask_user",
]

[[args]]
description = "Checkpoint name or slug (e.g. dirty_moss_v3). Used for the title and default file path."
name = "name"
required = true
type = "string"

[[args]]
description = "Full model file path in ComfyUI (e.g. moss_image/Dirty-MossV3-CONVROT8.safetensors). Defaults to <base-model-prefix>/<Name>.safetensors — moss_image/ for MOSS Image, krea2/ for Krea2."
name = "file"
required = false
type = "string"

[[args]]
description = "Target knowledge collection: image_gen or video_gen. If omitted, inferred from the base model (MOSS Image -> image_gen, MiniMax H3 -> video_gen); ask the user if it cannot be determined."
name = "collection"
required = false
type = "string"

[[args]]
description = "Civitai model page URL to scrape for description/settings/base model. If omitted, uses the current browser tab if it is a Civitai model page."
name = "url"
required = false
type = "string"
+++
## Add a New Checkpoint

Register a new **checkpoint model** (full UNet/DiT, not a LoRA) as a **pinned lesson** in the correct knowledge collection so future generations know when and how to use it. The key difference from LoRAs: checkpoints are used by overriding `unet_name` while keeping the base preset's CLIP/VAE/sampler defaults.

| Base model | Collection | File prefix | Preset | Title format |
|---|---|---|---|---|
| MOSS Image | `image_gen` | `moss_image/` | `moss_image` | "<Name> Checkpoint (MOSS Image)" |
| Krea2 | `image_gen` | `krea2/` | `krea2` | "<Name> Checkpoint (Krea2)" |
| MiniMax H3 | `video_gen` | `minimax_h3/` | — | "<Name> Checkpoint (MiniMax H3)" |

### Inputs
- `{{name}}` — required. The checkpoint name/slug (e.g. `dirty_moss_v3`).
- `{{file}}` — optional. Full file path in ComfyUI. **Default:** `<base-model-prefix>/{{Name}}.safetensors` (e.g. `moss_image/Dirty-MossV3-CONVROT8.safetensors`).
- `{{collection}}` — optional. Target collection (`image_gen` or `video_gen`). If omitted, infer from the base model; ask the user if it cannot be determined.
- `{{url}}` — optional. Civitai model page URL to scrape. If omitted, use the current active browser tab if it is a Civitai `/models/...` page.

### Steps

1. **Get the model details.**
   - If `{{url}}` was provided, navigate there: `browser(action: "goto", url: "{{url}}")`.
   - Otherwise confirm the active tab is a Civitai model page: `browser(action: "status")`. If it is not on a `/models/...` URL, ask the user for the model URL before continuing.

2. **Extract description / settings / base model** from the model page with this eval:
   ```js
   (() => {
     const text = document.body.innerText;
     const grab = (kw, span) => {
       const i = text.toLowerCase().indexOf(kw);
       return i >= 0 ? text.slice(Math.max(0, i - 40), i + (span || 500)) : null;
     };
     return JSON.stringify({
       title: document.title,
       url: window.location.href,
       base_model: grab('base model') || grab('BASE MODEL'),
       type: grab('type') || grab('checkpoint') || grab('merge'),
       settings: grab('cfg scale') || grab('cfg') || grab('steps') || grab('sampler'),
       description: grab('about this version') || grab('description') || grab('this model'),
       downloads: grab('download'),
     });
   })()
   ```
   - Read the returned snippets carefully. The **base model** determines the collection, file prefix, preset, and title format (see table above).
   - The **settings** snippet gives author-recommended CFG, steps, sampler, resolution — capture these for the lesson.
   - The **description** explains what the checkpoint does / its aesthetic focus.
   - If a snippet is missing or unclear, do one more targeted eval or read a wider slice of `document.body.innerText` to find the description block (it typically sits between "About this version" and "Suggested Resources").

3. **Determine collection + file path + preset.**
   - **Collection:** use `{{collection}}` if provided; otherwise infer from the base model (MOSS Image → `image_gen`, Krea2 → `image_gen`, MiniMax H3 → `video_gen`). If unknown, ask the user.
   - **File path:** use `{{file}}` if provided, else default `<base-model-prefix>/{{Name}}.safetensors`. Note: prefer the int8/convrot variant if available (smaller, matches existing setup).
   - **Preset:** the base model's preset (`moss_image`, `krea2`, etc.) — this is what the user passes to keep CLIP/VAE/sampler defaults.
   - Confirm collection + file path with the user via `ask_user`, offering sensible defaults.

4. **Save as a pinned lesson** in the determined collection using:
   ```
   knowledge(action: "add", collection: "<image_gen or video_gen>", kind: "lesson", pinned: true,
             title: "<Name> Checkpoint (<Base Model>)",
             content: "<structured markdown below>")
   ```

   Use this content template (fill in real values):
   ```markdown
   ## <Name> Checkpoint (<Base Model>)

   - **File:** `<file path>`
   - **Type:** Checkpoint merge (full model, NOT a LoRA) — swap in as UNET, do not stack alongside base SFT
   - **Source:** <model URL>
   - **Author:** <author name>
   - **Style:** <1-2 sentence summary of the aesthetic/focus from the description>

   ### Usage
   Use `preset="<base preset>"` and override only `unet_name`:
   ```json
   {
     "action": "txt2img",
     "preset": "<moss_image or krea2>",
     "unet_name": "<file path>",
     "prompt": "..."
   }
   ```
   All other preset defaults (CLIP, VAE, latent type, sampler) remain unchanged.

   ### Author-recommended settings
   - Resolution: <from page>
   - CFG: <from page>, Steps: <from page>, Shift: <if mentioned>
   - Sampler: <from page>

   ### Notes
   - <LoRA compatibility notes if mentioned>
   - <known issues / community feedback from reviews>
   - <how it differs from the base SFT model>
   ```

5. **Confirm** to the user with the saved title, file path, and a one-line summary of when to use it.

### Notes
- **Always pin** these checkpoint lessons (`pinned: true`) — they are always-loaded working knowledge for that generation type.
- **Human-readable title:** convert the slug to a readable name (e.g. `dirty_moss_v3` → "Dirty-Moss V3"). Use the format "<Name> Checkpoint (<Base Model>)".
- **Key distinction from LoRAs:** Checkpoints replace the UNet entirely — they are NOT added to the `loras` array. The example invocation must show `unet_name` override, not a `loras` entry.
- **Prefer int8/convrot variants** for the file path when available (smaller VRAM footprint, matches existing setup).
- If the user already gave you the file path in conversation, skip the `ask_user` confirmation and just proceed.
