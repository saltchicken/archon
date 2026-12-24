+++
command = "civitai-add-lora"
description = "Register a new Krea2 LoRA in the image_gen knowledge collection: scrape its Civitai model page for usage/strength/tips, confirm trigger word + file path, and store it as a pinned lesson with an example invocation."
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
description = "Full LoRA file path (e.g. krea2/clothed_slopes.safetensors). Defaults to krea2/<name>.safetensors."
name = "file"
required = false
type = "string"

[[args]]
description = "Civitai model page URL to scrape for description/usage/tips. If omitted, uses the current browser tab if it is a Civitai model page."
name = "url"
required = false
type = "string"
+++
## Add a New LoRA

Register a new Krea2 LoRA as a **pinned lesson** in the `image_gen` knowledge collection so future image generations know when and how to use it. Follow the exact same shape as the existing "Krea2 Clothed Slopes LoRA" and "Krea2 Jack-O Pose LoRA" lessons.

### Inputs
- `{{name}}` — required. The LoRA name/slug (e.g. `clothed_slopes`).
- `{{file}}` — optional. Full file path. **Default:** `krea2/{{name}}.safetensors`.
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

3. **Determine trigger word + file path.**
   - **File path:** use `{{file}}` if provided, else default `krea2/{{name}}.safetensors`.
   - **Trigger word:** if the page states one explicitly, use it. If not, assume "None — works from prompt context".
   - Confirm both with the user via `ask_user`, offering sensible defaults (e.g. options: "No trigger word — works from prompt context", plus any candidate trigger phrases you saw). Default answer: no trigger word + the default file path.

4. **Save as a pinned lesson** using:
   ```
   knowledge(action: "add", collection: "image_gen", kind: "lesson", pinned: true,
             title: "Krea2 <Human Name> LoRA",
             content: "<structured markdown below>")
   ```

   Use this content template (fill in real values; drop the `trigger` field from the example JSON if there is no trigger word):
   ```markdown
   ## Krea2 <Human Name> LoRA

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
     "action": "txt2img",
     "prompt": "<a representative prompt that triggers the effect>",
     "loras": [{"name": "<file path>", "strength": <n>, "trigger": "<trigger if any>"}]
   }
   ```
   ```

5. **Confirm** to the user with the saved title, file path, trigger word (or "none"), and the strength range — one or two lines.

### Notes
- **Always pin** these LoRA lessons (`pinned: true`) — they are always-loaded working knowledge for image generation, matching the existing Jack-O Pose and Clothed Slopes entries.
- **Human-readable title:** convert the slug to a readable name (e.g. `clothed_slopes` → "Clothed Slopes"). Lead with "Krea2 <Name> LoRA".
- **Strength range** is important — capture it from the page when present; it tells future generations how strong to run the LoRA.
- **Example prompt** should be a realistic, self-contained prompt that would actually produce the intended effect (not a placeholder).
- If the user already gave you the trigger word / file path in conversation, skip the `ask_user` confirmation for those and just proceed.
