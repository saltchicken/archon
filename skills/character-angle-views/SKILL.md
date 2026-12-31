+++
command = "character-angle-views"
description = "Generate front, right-side, back, and headshot views of a character from a white-background cutout via Qwen Image 2.1 edit (prompt-only angles, no LoRA)."
name = "character-angle-views"
tools = []

[[args]]
description = "Character source image (photo or cutout); white-background cutout preferred"
name = "image"
required = true
type = "path"

[[args]]
description = "Character name for labeling the outputs"
name = "name"
required = false
type = "string"
+++
# Character Angle Views

Produces four views of a character — front, right side, back, and close-up headshot — from a single source image, using Qwen Image 2.1 `edit` with prompt-only angle phrasing. This recipe produced the best results of the 2026-12-30 session (images i#12–i#15).

## Procedure

1. **Canvas prep.** If `{{image}}` is not already a white-background cutout, flatten it first: `image_ops` with `action=background`, `background=#ffffff`. Use the result as the edit canvas. (A white background keeps the model from dragging scene context into the new angles.)
2. **Run four `image_gen` `edit` calls in parallel** on the canvas. Use default settings — 1200×1600 portrait, 25 steps, cfg 1, euler/simple, denoise 1 — do not override them.
   - **Front:** `Re-render the person from <image1> as a straight-on FRONT view at eye level: full body standing upright facing the camera directly, arms relaxed at her sides, identical face, hair, and outfit as <image1>, plain pure white background, photorealistic, entire body in frame.`
   - **Right side:** `Re-render the person from <image1> as a RIGHT-SIDE profile view at eye level: full body standing, her right side facing the camera, identical face, hair, and outfit as <image1>, plain pure white background, photorealistic, entire body in frame.`
   - **Back:** `Re-render the person from <image1> as a BACK view at eye level: full body standing seen from directly behind, identical face, hair, and outfit as <image1>, plain pure white background, photorealistic, entire body in frame.`
   - **Headshot:** `Close-up headshot of the person from <image1> at eye level: head and shoulders filling the frame, identical face, hair, calm confident expression, plain pure white background, photorealistic, sharp focus on the face, natural skin texture.`
3. **Report** the four outputs labeled front / right / back / headshot.

## Notes

- Keep the `identical face, hair, and outfit as <image1>` clause — it is what makes the recipe character-agnostic. Do not hardcode outfit details from a previous character.
- Do NOT stack the multiple-angles camera LoRA (`qwen_image/qwen-image-edit-2511-multiple-angles-lora.safetensors`, `<sks>` phrases): it is incompatible with the installed `qwen_image_2.1` base (LoRA hidden dim 4096 vs base 3072 → shape-mismatch errors). Prompt-only phrasing is the working approach.
- If a view collapses back to the input pose, retry once with a stronger phrasing (e.g. "camera positioned directly behind her, her face not visible") before giving up.
