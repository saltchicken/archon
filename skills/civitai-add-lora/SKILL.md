+++
command = "civitai-add-lora"
description = "Register a new LoRA in the correct knowledge collection (image_gen or video_gen, chosen by base model): scrape its Civitai model page for usage/strength/tips, confirm trigger word + file path, and store it as a pinned lesson with an example invocation. Supports multiple image models (Krea2, MOSS Image) that share the image_gen collection but must not be mixed."
name = "civitai-add-lora"
extends = ["base-civitai"]
+++
## Add a New LoRA

Register a new LoRA following the shared Civitai workflow in `base-civitai` (steps 1–5). Match the exact shape of the existing lessons in that collection (e.g. "Krea2 Clothed Slopes LoRA", "MOSS Image CumOnFace LoRA" for image, "MiniMax H3 Cumshot LoRA" for video).

| Base model | Example action | Title prefix |
|---|---|---|
| Krea2 | `txt2img` | "Krea2 <Name> LoRA" |
| MOSS Image | `txt2img` | "MOSS Image <Name> LoRA" |
| MiniMax H3 | `txt2video` | "MiniMax H3 <Name> LoRA" |

> **Important:** Multiple base models can share the same collection (e.g. Krea2 and MOSS Image both use `image_gen`). LoRAs from different base models **must not be mixed** in a single generation call — they are incompatible. The title prefix and the "Base model:" callout line in the lesson body keep them distinguishable when the collection is searched.

### Step 2 — Extract description / usage / tips
Run this eval on the model page (returns title plus any trigger/strength/description context):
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
- The **description** usually states what the LoRA does; the **strength** snippet gives the recommended strength range (e.g. "1.00 to 1.75"); reviews often contain practical tips (what works, what to avoid).
- **Detect the base model** (e.g. "Krea2", "MOSS Image", or "MiniMax H3") from the page title, the "Base Model" / "Downloaded weights" section, or the LoRA type label. This determines the collection, file prefix, title prefix, and example action (see table above).
- If the base model is **not in the table**, ask the user: which collection it belongs to, what file prefix to use, and what the title prefix should be. Record the answer so future LoRAs for that base model can reuse it.

### Step 3 — Trigger word
- **Trigger word:** if the page states one explicitly, use it. If not, assume "None — works from prompt context".
- Confirm collection + file path + trigger word with the user via `ask_user`, offering sensible defaults (e.g. options: "No trigger word — works from prompt context", plus any candidate trigger phrases you saw).

### Step 4 — Content template
Save with `title: "<Title prefix> <Human Name> LoRA"` and this content (fill in real values; use the correct title prefix and example action for the base model — `txt2img` for Krea2/MOSS Image, `txt2video` for MiniMax H3; drop the `trigger` field from the example JSON if there is no trigger word):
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

### LoRA-specific notes
- **Base model callout:** every lesson body MUST include the `> **Base model: ...**` blockquote line so that when multiple image models share the `image_gen` collection, the agent can tell which LoRAs are compatible with each other.
- **No mixing across base models:** LoRAs from different base models (e.g. Krea2 and MOSS Image) must never be loaded together in a single generation call, even though they share the same collection.
- **Strength range** is important — capture it from the page when present; it tells future generations how strong to run the LoRA.
- **Example prompt** should be a realistic, self-contained prompt that would actually produce the intended effect (not a placeholder).
