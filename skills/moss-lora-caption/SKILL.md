+++
command = "lora-caption"
description = "Caption a directory of images for a MOSS-Image character LoRA: inspect each image with vision and write matching <name>.txt captions that start with the trigger token + class noun, following MOSS-Image captioning rules (no baking-in, explicit variable elements)."
name = "moss-lora-caption"
tools = [
    "fs",
    "image_analyze",
    "create_file",
    "edit_file",
    "ask_user",
]

[[args]]
description = "Trigger token for the character (e.g. Roslen). Must be the first word of every caption."
name = "trigger"
required = true
type = "string"

[[args]]
default = "woman"
description = "Class noun paired with the trigger in every caption (e.g. woman, man, girl, character)."
name = "class_noun"
required = false
type = "string"

[[args]]
default = "."
description = "Directory containing the images to caption (defaults to current dir)."
name = "dir"
required = false
type = "path"

[[args]]
choices = [
    "prose",
    "tags",
]
default = "prose"
description = "Caption style: prose (natural English sentences) or tags (booru-style tag sequence)."
name = "style"
required = false
type = "enum"

[[args]]
default = false
description = "If true, regenerate captions that already have a .txt file; otherwise skip existing captions."
name = "overwrite"
required = false
type = "bool"
+++
# MOSS-Image LoRA Captioning

You are preparing a training dataset for a **MOSS-Image character LoRA**. You are sitting in a directory full of images of one character. Your job is to give every image a matching `<name>.txt` caption that follows MOSS-Image's captioning rules, so the frozen Qwen3.5-9B text encoder binds the character to the trigger token **without** baking in scene details (backgrounds, outfits, lighting).

## Inputs
- `{{trigger}}` — the trigger token (e.g. `Roslen`). **Must be the first word of every caption.**
- `{{class_noun}}` — the class noun paired with the trigger (default `woman`).
- `{{dir}}` — directory containing the images (default: current dir).
- `{{style}}` — `prose` (natural English sentences, default) or `tags` (booru-style tag sequence).
- `{{overwrite}}` — if true, regenerate captions that already have a `.txt`; otherwise skip them.

## Workflow

### 1. Inventory the directory
Call `fs(action: "list", path: "{{dir}}")`. From the listing, build three lists:
- **Images:** files ending in `.jpg .jpeg .png .webp .bmp .tiff`
- **Already captioned:** any `<stem>.txt` whose stem matches an image file
- **Stray files:** `.DS_Store`, `Thumbs.db`, loose notes, etc. (flag them — some trainers index every `*.txt`)

**Work list** = images with no matching `.txt` (or ALL images if `{{overwrite}}` is true). If there are no images, stop and tell the user.

### 2. Confirm trigger + class noun
- If `{{trigger}}` was not supplied, ask for it via `ask_user` — it is the single most important value and must be identical in every caption.
- Default `{{class_noun}}` to `woman`; if the character is clearly a different class (man, girl, boy, character), confirm with the user before proceeding.

### 3. Caption each image (one at a time)
For each image in the work list:

1. **Inspect** it with vision (keeps raw bytes out of context):
   ```
   image_analyze(
     image: "<dir>/<name>.<ext>",
     prompt: "Describe this image in objective detail for a LoRA caption. Cover ALL of: character identity (face, hair color/style, build), pose and body orientation (which way they face), setting/background, lighting direction & quality, camera framing & crop (close-up / medium / full-body), and every removable clothing item and accessory. Be specific and factual.",
     system_prompt: "You write training captions for a MOSS-Image character LoRA. The caption must start with the trigger token + class noun (no comma, no article), be in English, factual and specific, and explicitly describe all variable elements (background, lighting, framing, pose, clothing, accessories) so they are learned as swappable scene details, not part of the character."
   )
   ```
2. **Compose** the final caption following the reference below. It MUST:
   - start with `{{trigger}} {{class_noun}}` (no comma, no article),
   - be in English, one consistent style (`{{style}}`),
   - be factual and specific — no mood words ("beautiful"), no quality tags unless using booru ordering,
   - explicitly describe the variable elements (setting, lighting, framing/crop, pose, orientation, removable clothing & accessories).
3. **Write** it: `create_file(file_path: "<dir>/<name>.txt", content: "<caption>")`. Plain UTF-8, one line (or a few lines). Filename must match the image exactly except for extension (`5.jpg` ↔ `5.txt`).

### 4. Self-check & report
Run the checklist below across the whole set. Fix any failures (rewrite the offending caption with `edit_file`/`create_file`). Then report:
- how many captions were written and which files,
- any **baking-in warnings** (same background/outfit/lighting repeated across most images),
- **coverage gaps** (missing left/right profile, back view, or full-body shots),
- any stray files found in the directory.

## MOSS-Image captioning reference

### Trigger word rules (most important)
The Qwen3.5-9B text encoder is **frozen** during LoRA/LoKr training, so a bare obscure token is often ignored. You MUST pair the trigger with a clear class noun in **every** caption:
- Pattern: `[trigger] + [class noun]` → `{{trigger}} {{class_noun}}` (e.g. `Roslen woman`)
- **No comma between them, no article:**
  - ✅ `Roslen woman sits upright on a bed...`
  - ❌ `Roslen, a woman, sits...`
- The trigger must be the **first thing** in the caption.
- Use the **same token + class noun in all captions** — consistency is what lets the model bind the concept to the token.
- At inference, prompts also start with `{{trigger}} {{class_noun}} ...`.

### Caption format & language
- Natural-language English prose (strongest encoder coverage) — this is the default `prose` style.
- Booru-style tag sequences also work (`tags` style), but **pick ONE style and stay consistent** across the whole dataset.
- Write in **English**. Keep captions factual and specific; no mood words, no "beautiful", no quality tags unless using booru ordering (see tag ordering).

### Positional / directional tags
MOSS-Image relies heavily on directional phrasing — be explicit:
- ✅ `right profile facing right`, `three-quarter view facing left`, `viewed from behind`
- ❌ `side view` (too vague)
- Concrete framing terms: `medium close-up`, `tight close-up`, `full-body shot`, `facing the camera`.

### Describe all variable elements
Explicitly caption anything that is **not** core identity — this tells the model these belong to the SCENE, not the character (prevents baking-in):
- setting / background · lighting conditions · camera framing & crop · pose · removable clothing & accessories.
- If you describe a jacket, the model learns "jacket = swappable", not "jacket = part of the character".

### Preventing baking-in (modular variation)
Whatever stays **constant** across the dataset gets permanently attached:
- Mix & match outfit pieces across images — don't repeat the same full outfit in every shot.
- Vary backgrounds & lighting (indoor + outdoor, different light). Avoid training mostly on plain white / studio backgrounds.
- ⚠ If many captions repeat the SAME room or the SAME "sits on a bed" framing, that's fine only if you caption them — but make sure the FULL dataset has enough varied backgrounds/poses to counterbalance the repeats.
- Photorealism bias: MOSS skews photoreal. For a 2D/anime character, include plenty of full stylized-environment images, not just tight crops on plain backgrounds.

### Tag ordering (only if using `tags` style)
Follow MOSS's native order: **Quality → Score → Meta → Year → Character → Series → Artist → General**. The Character slot is where the trigger token goes.

### Dataset size & selection
- Simple likeness (face/person): 15–30 images is usually enough.
- Complex character (distinct outfit/hair/accessories/style): aim 30–60.
- More data helps **only if it's varied** — repetitive images worsen baking-in.
- 360° coverage: front, three-quarter, left & right profiles, back views.
- Mix crops (close-up / medium / full-body), but subject + background variety matters more than crop variety.
- Clean sources: sharp, high-detail, no watermarks/borders/heavy JPEG artifacts.

### Resolution & aspect ratio
MOSS supports arbitrary aspect ratios; trainers preserve them via aspect-ratio bucketing. Target training dimensions should be multiples of 16 (most trainers handle this automatically when scaling to a 512px or 1024px equivalent area).

## Caption template (prose)
```
{{trigger}} {{class_noun}} <pose + body orientation> in <setting/background>, <lighting direction & quality>, <framing/crop>, wearing <removable clothing & accessories>.
```
Worked example (Roslen):
```
Roslen woman sits upright on a bed, three-quarter view facing left, soft warm indoor light from the right, medium close-up, wearing a loose grey hoodie and a thin silver necklace.
```

## Self-check before training
- [ ] Every caption starts with `{{trigger}} {{class_noun}}` (no comma, no article)?
- [ ] Same token + class noun in **all** captions?
- [ ] All captions in English, one consistent style?
- [ ] Variable elements (bg/light/pose/outfit) explicitly described?
- [ ] No constant accessory/outfit repeated in every image?
- [ ] Backgrounds & lighting varied across the set?
- [ ] Filenames match image↔txt exactly?
- [ ] Images clean, sharp, no watermarks/borders?

## Notes
- **One caption per image.** No shared or blank captions. Some trainers index every `*.txt` they find — keep the folder free of stray text files.
- **Filenames must match** the image exactly except for extension (`448.jpg` ↔ `448.txt`).
- If a caption already exists and `{{overwrite}}` is false, **skip it** (report how many were skipped).
- Verify each caption starts with the trigger before moving on to the next image.
