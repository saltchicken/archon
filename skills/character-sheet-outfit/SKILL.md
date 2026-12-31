+++
command = "character-sheet-outfit"
description = "Generate a 4-view character sheet (close-up portrait, full-body front, side, back) of the character from image-1 wearing the outfit from image-2, via Qwen Image 2.1 edit on a 16:9 canvas."
name = "character-sheet-outfit"
tools = ["image_gen"]

[[args]]
description = "Character reference (local path, i#N handle, or attachment selector) — becomes <image1> and the canvas"
name = "character"
required = true
type = "path"

[[args]]
description = "Outfit reference (local path, i#N handle, or attachment selector) — becomes <image2>"
name = "outfit"
required = true
type = "path"

[[args]]
description = "Optional shared random seed"
name = "seed"
required = false
type = "int"
+++
# Qwen Image 2.1 Character + Outfit Sheet

Reproduces the "Qwen Image 2.1 character sheet" workflow: the character from `{{character}}` wears the outfit from `{{outfit}}`, laid out as a 4-view sheet — close-up portrait (left), full-body front (middle left), full-body side (middle right), full-body back (right) — on a 16:9 ~4MP canvas.

## Resolved Parameters

- **Character:** `{{character}}` → passed as `image=` (canvas, `<image1>`).
- **Outfit:** `{{outfit}}` → passed as `reference_images=[...]` (`<image2>`).
- **Seed:** if `{{seed}}` is set, pass the same `seed` to the `image_gen` call; otherwise omit it.
- **Output paths:** never pass `output=` unless the user explicitly asked for a specific file path (keep the `.cache/archon/images/` default).

## Step 1 — Generate the 4-View Sheet

Single `image_gen` edit call (Qwen Image 2.1, matching the workflow's sampler settings; the workflow's Viggle Turbo LoRA was bypassed, so no LoRA):

```
image_gen(
  action="edit",
  image={{character}},
  reference_images=[{{outfit}}],
  width=2656,
  height=1600,
  steps=40,
  cfg=1.0,
  sampler_name="euler",
  scheduler="simple",
  denoise=1.0,
  seed=<seed if set>,
  wait=true,
  prompt="<image1> character standing, wearing the outfit from <image2>. On the left side of the screen is a close-up portrait of the character wearing the outfit from <image2>, front view. Middle left is a full-body front view of the character wearing the outfit from <image2>. Middle right is a full-body side view of the character wearing the outfit from <image2>. Right side is a full-body back view of the character wearing the outfit from <image2>. The screen forms a 4-view character sheet, unified hairstyle."
)
```

## Notes

- The original workflow's acceleration nodes (SageAttention, Spectrum, cache nodes) and `QwenPERewriteT8` prompt rewriting are not reproducible via the tool; the plain 40-step euler run matches the quality, and the raw prompt works well.
- The character canvas aspect ratio usually differs from the 16:9 target; Qwen reframes without skewing. Relay any crop/reframe note emitted by the tool.
- If the outfit reference is a portrait crop (e.g. head-and-shoulders), the model infers the garment from the visible portion — mention this to the user if the result looks off.

## Reporting

Report the final sheet handle (`i#N`) and dimensions. Note clearly if any view looks off so the user can re-run with a new seed.
