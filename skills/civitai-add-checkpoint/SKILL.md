+++
command = "civitai-add-checkpoint"
description = "Register a new checkpoint model in the correct knowledge collection (image_gen or video_gen, chosen by base model): scrape its Civitai model page for description/recommended settings/base model, confirm file path, and store it as a pinned lesson with an example invocation showing unet_name override."
name = "civitai-add-checkpoint"
extends = ["base-civitai"]
+++
## Add a New Checkpoint

Register a new **checkpoint model** (full UNet/DiT, not a LoRA) following the shared Civitai workflow in `base-civitai` (steps 1–5). The key difference from LoRAs: checkpoints are used by overriding `unet_name` while keeping the base preset's CLIP/VAE/sampler defaults.

| Base model | Preset | Title format |
|---|---|---|
| MOSS Image | `moss_image` | "<Name> Checkpoint (MOSS Image)" |
| Krea2 | `krea2` | "<Name> Checkpoint (Krea2)" |
| MiniMax H3 | — | "<Name> Checkpoint (MiniMax H3)" |

### Step 2 — Extract description / settings / base model
Run this eval on the model page:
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
- The **base model** determines the collection, file prefix, preset, and title format (see table above).
- The **settings** snippet gives author-recommended CFG, steps, sampler, resolution — capture these for the lesson.
- The **description** explains what the checkpoint does / its aesthetic focus.

### Step 4 — Content template
Save with `title: "<Name> Checkpoint (<Base Model>)"` and this content (fill in real values):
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

### Checkpoint-specific notes
- **Key distinction from LoRAs:** Checkpoints replace the UNet entirely — they are NOT added to the `loras` array. The example invocation must show `unet_name` override, not a `loras` entry.
- **Prefer int8/convrot variants** for the file path when available (smaller VRAM footprint, matches existing setup).
