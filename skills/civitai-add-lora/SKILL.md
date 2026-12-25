+++
command = "civitai-add-lora"
description = "Register a new LoRA in the correct knowledge collection (image_gen or video_gen, chosen by base model): scrape its Civitai model page for usage/strength/tips, confirm trigger word + file path, and store it as a pinned lesson with an example invocation. Supports multiple image models (Krea2, MOSS Image) that share the image_gen collection but must not be mixed."
name = "civitai-add-lora"
tools = [
    "browser",
    "knowledge",
    "ask_user",
]

[[args]]
description = "LoRA name or slug (e.g. clothed_slopes). Used for the title and default file path."
name = "name"
required = true
type = "string"

[[args]]
description = "Full LoRA file path (e.g. krea2/clothed_slopes.safetensors, moss_image/cumonface.safetensors, minimax_h3/cumshot.safetensors). Defaults to <base-model-prefix>/<name>.safetensors — krea2/ for Krea2, moss_image/ for MOSS Image, minimax_h3/ for MiniMax H3."
name = "file"
required = false
type = "string"

[[args]]
description = "Target knowledge collection: image_gen or video_gen. If omitted, inferred from the base model (Krea2 -> image_gen, MOSS Image -> image_gen, MiniMax H3 -> video_gen); ask the user if it cannot be determined."
name = "collection"
required = false
type = "string"

[[args]]
description = "Civitai model page URL to scrape for description/usage/tips. If omitted, uses the current browser tab if it is a Civitai model page."
name = "url"
required = false
type = "string"
+++
## Add a New LoRA

Register a new LoRA as a **pinned lesson** in the correct knowledge collection so future generations know when and how to use it. The collection, default file prefix, title prefix, and example action all depend on the **base model**:

| Base model | Collection | File prefix | Example action | Title prefix |
|---|---|---|---|---|
| Krea2 | `image_gen` | `krea2/` | `txt2img` | "Krea2 <Name> LoRA" |
| MOSS Image | `image_gen` | `moss_image/` | `txt2img` | "MOSS Image <Name> LoRA" |
| MiniMax H3 | `video_gen` | `minimax_h3/` | `txt2video` | "MiniMax H3 <Name> LoRA" |

> **Important:** Multiple base models can share the same collection (e.g. Krea2 and MOSS Image both use `image_gen`). LoRAs from different base models **must not be mixed** in a single generation call — they are incompatible. The title prefix and the "Base model:" callout line in the lesson body keep them distinguishable when the collection is searched.

Match the exact shape of the existing lessons in that collection (e.g. "Krea2 Clothed Slopes LoRA", "MOSS Image CumOnFace LoRA" for image, "MiniMax H3 Cumshot LoRA" for video).

### Inputs
- `{{name}}` — required. The LoRA name/slug (e.g. `clothed_slopes`).
- `{{file}}` — optional. Full file path. **Default:** `<base-model-prefix>/{{name}}.safetensors` (`krea2/` for Krea2, `moss_image/` for MOSS Image, `minimax_h3/` for MiniMax H3).
- `{{collection}}` — optional. Target collection (`image_gen` or `video_gen`). If omitted, infer from the base model (see table above); ask the user if it cannot be determined.
- `{{url}}` — optional. Civitai model page URL to scrape. If omitted, use the current active browser tab if it is a Civitai `/models/...` page.

### Steps

1. **Get the model details.**
   - If `{{url}}` was provided, navigate there: `browser(action: "goto", url: "{{url}}")`.
   - Otherwise confirm the active tab is a Civitai model page: `browser(action: "status")`. If it is not on a `/models/...` URL, ask the user for the model URL before continuing.

2. **Extract description / usage / tips** from the model page with this eval (returns title plus any trigger/strength/description context):
   ```js
   (() => {
     const text = document.body.innerText;
     const grab = (kw, span) => {
       const i = text.toLowerCase().indexOf(kw);
       return i >= 0 ? text.slice(Math.max(0, i - 40), i + (span || 300)) : null;
     };
     return JSON.stringify({
       title: document.title,
       url: window.location.href,
       trigger: grab('trigger'),
       strength: grab('strength') || grab('1.00 and') || grab('between'),
       description: grab('shape you know') || grab('this lora') || grab('use this'),
     });
   })()
   ```
   - Read the returned snippets carefully. The **description** usually states what the LoRA does; the **strength** snippet gives the recommended strength range (e.g. "1.00 to 1.75"); reviews often contain practical tips (what works, what to avoid).
   - If a snippet is missing or unclear, do one more targeted eval or read a wider slice of `document.body.innerText` to find the description block (it typically sits between the "Reviews" heading and "Suggested Resources").
   - **Detect the base model** (e.g. "Krea2", "MOSS Image", or "MiniMax H3") from the page title, the "Base Model" / "Downloaded weights" section, or the LoRA type label. This determines the collection, file prefix, title prefix, and example action (see the table above).
   - If the base model is **not in the table**, ask the user: which collection it belongs to, what file prefix to use, and what the title prefix should be. Record the answer so future LoRAs for that base model can reuse it.

3. **Determine collection + file path + trigger word.**
   - **Collection:** use `{{collection}}` if provided; otherwise infer from the base model (Krea2 → `image_gen`, MOSS Image → `image_gen`, MiniMax H3 → `video_gen`). If the base model is unknown or not in the table, ask the user which collection it belongs to.
   - **File path:** use `{{file}}` if provided, else default `<base-model-prefix>/{{name}}.safetensors` (`krea2/` for Krea2, `moss_image/` for MOSS Image, `minimax_h3/` for MiniMax H3).
   - **Trigger word:** if the page states one explicitly, use it. If not, assume "None — works from prompt context".
   - Confirm collection + file path + trigger word with the user via `ask_user`, offering sensible defaults (e.g. options: "No trigger word — works from prompt context", plus any candidate trigger phrases you saw). Default answer: inferred collection + default file path + no trigger word.

4. **Save as a pinned lesson** in the determined collection using:
   ```
   knowledge(action: "add", collection: "<image_gen or video_gen>", kind: "lesson", pinned: true,
             title: "<Title prefix> <Human Name> LoRA",
             content: "<structured markdown below>")
   ```

   Use this content template (fill in real values; use the correct title prefix and example action for the base model — `txt2img` for Krea2/MOSS Image, `txt2video` for MiniMax H3; drop the `trigger` field from the example JSON if there is no trigger word):
   ```markdown
   ## <Title prefix> <Human Name> LoRA

   > **Base model: <Krea2 | MOSS Image | MiniMax H3>** — do NOT load alongside LoRAs from other base models.

   - **File:** `<file path>`
   - **Trigger word:** <trigger phrase, or "None — works from prompt context (describe X in the prompt)">
   - **Source:** <model URL>
   - **Usage:** Use this LoRA when the user wants <what it does>. Load via the `loras` array with strength <range> (<what higher/lower does>).

   ### Tips
   - <practical tip from description/reviews — what works best>
   - <what to avoid / known failure modes>

   ### Example invocation
   ```json
   {
     "action": "<txt2img for Krea2/MOSS Image, txt2video for MiniMax H3>",
     "prompt": "<a representative prompt that triggers the effect>",
     "loras": [{"name": "<file path>", "strength": <n>, "trigger": "<trigger if any>"}]
   }
   ```
   ```

5. **Confirm** to the user with the saved title, file path, trigger word (or "none"), and the strength range — one or two lines.

### Notes
- **Always pin** these LoRA lessons (`pinned: true`) — they are always-loaded working knowledge for that generation type (image or video), matching the existing entries in each collection.
- **Human-readable title:** convert the slug to a readable name (e.g. `clothed_slopes` → "Clothed Slopes"). Lead with the base-model title prefix ("Krea2 <Name> LoRA", "MOSS Image <Name> LoRA", or "MiniMax H3 <Name> LoRA").
- **Base model callout:** every lesson body MUST include the `> **Base model: ...**` blockquote line so that when multiple image models share the `image_gen` collection, the agent can tell which LoRAs are compatible with each other.
- **No mixing across base models:** LoRAs from different base models (e.g. Krea2 and MOSS Image) must never be loaded together in a single generation call, even though they share the same collection.
- **Strength range** is important — capture it from the page when present; it tells future generations how strong to run the LoRA.
- **Example prompt** should be a realistic, self-contained prompt that would actually produce the intended effect (not a placeholder).
- If the user already gave you the trigger word / file path in conversation, skip the `ask_user` confirmation for those and just proceed.
