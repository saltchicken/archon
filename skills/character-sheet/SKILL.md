+++
command = "character-sheet"
description = "Generate individual full-resolution (1200x1600) character turnaround views (front, three-quarter, side, back, headshot, plus optional expressions) from one or more subject photos via Qwen Image 2.1 edit, using 2-stage front-anchored consistency, optional outfit transfer, Qwen 2.1 Angle LoRA toggle, vision verification, optional SeedVR2 2x upscale, optional stitched contact sheet, and optional folder export for @character-motion-transfer."
name = "character-sheet"
tools = [
    "image_gen",
    "image_ops",
    "image_analyze",
    "fs",
]

[[args]]
description = "Primary source character photo (local path, i#N handle, or attachment selector) — clearest front-facing image preferred"
name = "image"
required = true
type = "path"

[[args]]
description = "Optional comma-separated extra subject reference photos (local paths, i#N handles, or attachment selectors) for stronger face, hair, and angle fidelity (best: 1–4 complementary angles)"
name = "refs"
required = false
type = "string"

[[args]]
description = "Optional outfit reference image (local path, i#N handle, or attachment selector) to dress the character in across all views"
name = "outfit"
required = false
type = "path"

[[args]]
description = 'Optional unseen clothing, footwear, or accessory details not visible in the source photo (e.g. "blue jeans and white sneakers")'
name = "details"
required = false
type = "string"

[[args]]
default = "plain pure white background"
description = "Background description for all generated views"
name = "background"
required = false
type = "string"

[[args]]
default = "front,three_quarter,side,back,headshot"
description = "Comma-separated individual views to generate (front, three_quarter, three_quarter_left, three_quarter_right, side, side_left, side_right, three_quarter_rear, back, headshot)"
name = "views"
required = false
type = "string"

[[args]]
description = 'Optional comma-separated front-facing expression headshots (e.g. "warm smile,surprised,annoyed"), or "default" for 4 standard expressions'
name = "expressions"
required = false
type = "string"

[[args]]
default = false
description = "Enable the Qwen 2.1 native Angle LoRA (qwen_image/character_creation.safetensors, strength 0.8) with trained angle trigger phrases instead of prompt-only angles"
name = "angle_lora"
required = false
type = "bool"

[[args]]
choices = [
    "auto",
    "always",
    "never",
]
default = "auto"
description = "Source background removal to opaque white (#ffffff) via BiRefNet: auto (only cluttered backgrounds), always, or never"
name = "cutout"
required = false
type = "enum"

[[args]]
default = true
description = "Batch-inspect generated views with image_analyze to detect pose collapse or drift and retry broken views once"
name = "verify"
required = false
type = "bool"

[[args]]
default = false
description = "Upscale each finished individual view 2x with SeedVR2 (1200x1600 -> 2400x3200)"
name = "upscale"
required = false
type = "bool"

[[args]]
default = false
description = "Also stitch the finished individual views horizontally into a combined contact sheet via image_ops (no extra diffusion pass)"
name = "contact_sheet"
required = false
type = "bool"

[[args]]
default = false
description = "When contact_sheet=true, prepend the original source photo on the left with an 8px white divider"
name = "photo_left"
required = false
type = "bool"

[[args]]
description = "Optional destination directory (workspace-relative or under write_roots) to copy numbered individual views (01_headshot.png, 02_front.png, ...) for @character-motion-transfer"
name = "save_dir"
required = false
type = "path"

[[args]]
description = "Optional shared random seed across generation passes"
name = "seed"
required = false
type = "int"
+++
# Individual-View Character Sheet (Qwen Image 2.1)

Generates individual `1200×1600` (~1.92 MP) character turnaround views using Qwen Image 2.1 `edit`, combining 2-stage front-anchored cross-view consistency with optional outfit transfer, expressions, Qwen 2.1 Angle LoRA, vision verification, SeedVR2 2× upscaling, optional zero-cost contact-sheet stitching, and clean folder export for `@character-motion-transfer`.

## Resolved Parameters

- **Source photo:** `{{image}}` (`raw_source`).
- **Extra subject refs:** parse comma-separated `{{refs}}` (trimmed, drop empty entries) into `extra_refs` (`K = len(extra_refs)`). If `K > 4`, warn that too many competing refs slow conditioning and can dilute pose following, and prioritize the best 4 complementary angles (e.g. front, 3/4, side, full-body/back).
- **Outfit reference:** `{{outfit}}` (optional).
- **Extra details:** trim leading/trailing whitespace and trailing periods from `{{details}}`. Call this `{details}`.
- **Background:** trim leading/trailing whitespace and trailing periods from `{{background}}`; if empty, use `plain pure white background`. Call this `{background}`.
- **Requested views:** parse comma-separated `{{views}}` (lowercase, trimmed; aliases: `3/4` → `three_quarter`, `side` → `side_right`).
- **Expressions:** if `{{expressions}}` is `"default"`, expand to `["calm, relaxed face", "big, warm smile", "surprised, raised eyebrows", "annoyed, slight frown"]`; if non-empty otherwise, split on commas and trim each entry.
- **Need Stage 1 Front anchor?** `true` whenever any full-body view is requested (`front`, `three_quarter*`, `side*`, `back`) **or** `{{outfit}}` is provided. (`false` only when generating headshot/expressions with no outfit change and no full-body views.)
- **Seed:** if `{{seed}}` is set, pass the same `seed` to every `image_gen` call; otherwise omit `seed`.
- **Output paths:** never pass `output=` to `image_ops` unless the user explicitly asked for a specific file path (keep `.cache/archon/images/` default). Only export copies when `{{save_dir}}` is set.

## Step 0 — Inspect Source & Prep Canvas

1. **Inspect inputs (`image_analyze`):** batch `{{image}}`, every item in `extra_refs`, and `{{outfit}}` (if set) via `image_analyze(images=[...])` (max 8 images per call — split into two calls if total > 8) to check:
   - Whether `{{image}}` is full-body, waist-up, or headshot (helps judge missing garments and flag if `{{details}}` would help).
   - Whether `{{image}}` already has a clean/plain background or a cluttered scene (used for `cutout="auto"`).
   - If `extra_refs` is non-empty:
     - Note which angle/framing each extra ref covers (3/4, side profile, back, full-body, close-up) so you can drop redundant duplicates if `K > 4`.
     - Decide whether `extra_refs` share the **same outfit** as `{{image}}` (`same_outfit=true`) or show **different/mixed outfits** (`same_outfit=false`). When `same_outfit=false` (or `{{outfit}}` is set), prompts **must** restrict `extra_refs` to face, head-shape, and hair identity only so clothing does not blend.
   - If `{{outfit}}` is provided, whether it is cropped (e.g. head-and-shoulders only — note this to the user if the model must infer lower garments).
2. **Prepare `source_canvas`:**
   - If `{{cutout}}` is `"always"`, **or** (`{{cutout}}` is `"auto"` AND the background is cluttered AND `{{outfit}}` is empty):
     ```
     image_ops(action="background", image="{{image}}", background="#ffffff")
     ```
     Set `source_canvas` to this **opaque** white-background cutout. (Never use `background="transparent"` — Qwen `edit` reads RGB and transparent regions arrive black/noisy.)
   - Otherwise, set `source_canvas = {{image}}`.
   - Always keep `raw_source = {{image}}` untouched for face identity anchoring (in case BiRefNet clipped fine hair/edges). Leave `extra_refs` untouched as well.

## Step 1 — Stage 1: Canonical Full-Body Front Anchor (`wait=true`)

*(Skip only if no full-body views were requested and `{{outfit}}` is empty.)*

Generating the canonical full-body **front** view first locks in body proportions, hairstyle, outfit drape, and unseen lower garments/footwear so every subsequent view stays consistent instead of hallucinating conflicting details in parallel.

Run a single `image_gen` `edit` call (`1200×1600`, `steps=25`, `cfg=1.0`, `sampler_name="euler"`, `scheduler="simple"`, `denoise=1.0`, `wait=true`, `seed` if set):

- **Images & exact `<imageN>` tag mapping** (append entries to `reference_images` in this exact order; never hardcode `<image2>` when `extra_refs` are present):
  - `image=<source_canvas>` → `<image1>`
  - `extra_refs` (if `K > 0`) → `<image2>` .. `<image{1+K}>` (call this tag list `{ref_tags}`, e.g. `<image2>` if `K=1` or `<image2>–<image5>` if `K=4`)
  - `{{outfit}}` (if set) → `<image{2+K}>` (call this `{outfit_tag}`)
- **LoRA (only if `{{angle_lora}}` is `true`):**
  `loras=[{"name": "qwen_image/character_creation.safetensors", "strength": 0.8}]`
- **Extra-refs identity clause** (append when `K > 0`):
  - If `{{outfit}}` is set: ` Use {ref_tags} strictly as additional face, head-shape, and hair identity references for the same person as <image1>; take the outfit exclusively from {outfit_tag}.`
  - Else if `same_outfit=true`: ` Use {ref_tags} as additional angle, face, hair, and outfit references for the exact same person as <image1>.`
  - Else (`same_outfit=false`): ` Use {ref_tags} strictly as additional face, head-shape, and hair identity references for the same person as <image1>; do not copy clothing from {ref_tags}, and take the outfit exclusively from <image1>.`
- **Prompt** (always subject-neutral — never hardcode gendered pronouns):
  - **`angle_lora=false`, no outfit:**
    `Re-render the person from <image1> as a straight-on FRONT view at eye level: full body standing upright facing the camera directly, arms relaxed at their sides, identical face, hair, and outfit as <image1>, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.` (+ extra-refs clause if `K > 0`, + ` They are also wearing {details}.` if `{details}` is non-empty.)
  - **`angle_lora=false`, with outfit:**
    `Re-render the person from <image1> wearing the complete outfit from {outfit_tag} as a straight-on FRONT view at eye level: full body standing upright facing the camera directly, arms relaxed at their sides, identical face and hairstyle as <image1>, wearing the exact clothing and styling from {outfit_tag}, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.` (+ extra-refs clause if `K > 0`, + ` Include {details}.` if `{details}` is non-empty.)
  - **`angle_lora=true`:**
    Start with `Make the shot a full body front view of the person from <image1>` (+ ` wearing the exact outfit from {outfit_tag}` if `{{outfit}}` is set), followed by `, standing upright facing the camera directly, arms relaxed at their sides, identical face and hair as <image1>, {background}, character reference sheet, photorealistic, sharp focus, entire body from head to shoes in frame.` (+ extra-refs clause if `K > 0`, + ` Include {details}.` if `{details}` is non-empty.)

Record the output as `front_view` (this is the final `front` image if `front` is in `views`).

## Step 2 — Stage 2: Remaining Individual Views in Parallel

Generate every remaining requested view (and every expression headshot in `{{expressions}}`) in parallel at `1200×1600`, `steps=25`, `cfg=1.0`, `sampler_name="euler"`, `scheduler="simple"`, `denoise=1.0` (`seed` if set).
- Set `wait=true` if `{{verify}}`, `{{upscale}}`, `{{contact_sheet}}`, or `{{save_dir}}` is enabled; otherwise `wait=false` is fine so images stream directly into chat.
- If `{{angle_lora}}` is `true`, pass `loras=[{"name": "qwen_image/character_creation.safetensors", "strength": 0.8}]` on every call.

### Reference wiring
- **Full-body secondary views** (`three_quarter*`, `side*`, `three_quarter_rear`, `back`):
  - `image=<front_view>` → `<image1>` (canonical full-body silhouette, proportions, outfit, footwear)
  - `reference_images` in order:
    1. `<raw_source>` → `<image2>` (original photo to prevent second-generation face/hair drift)
    2. `extra_refs` (if `K > 0`) → `<image3>` .. `<image{2+K}>` (`{stage2_ref_tags}`)
    3. `"{{outfit}}"` (optional, if `{{outfit}}` has distinct back/side garment details) → last tag (`<image{3+K}>`)
  - When `K > 0`, append to the prompt:
    - If `same_outfit=true` and `{{outfit}}` is unset: ` Also match face, hair, and visible angle/back details with {stage2_ref_tags}.`
    - Else (`same_outfit=false` or `{{outfit}}` is set): ` Use {stage2_ref_tags} strictly for face, head-shape, and hair consistency; do not copy clothing from them, and keep the exact outfit from <image1>.`
- **Headshot & Expressions** (`headshot`, plus each entry in `{{expressions}}`):
  - `image=<raw_source>` → `<image1>` (highest original face fidelity)
  - `reference_images` in order:
    1. `<front_view>` (if generated) → `<image2>` (matches updated neckline/clothing and hair from the turnaround)
    2. `extra_refs` (if `K > 0`) → `<image3>` .. `<image{2+K}>` if `front_view` exists, else `<image2>` .. `<image{1+K}>` (strictly for face, head-shape, and hair consistency)
  - When `K > 0`, append: ` Also match the face structure and hair from {headshot_ref_tags}.` (plus `; do not copy clothing from them` if `same_outfit=false` or `{{outfit}}` is set).

### Prompts (`angle_lora=false`, prompt-only — subject-neutral)
- **`three_quarter` / `three_quarter_right`:**
  `Re-render the person from <image1> as a THREE-QUARTER view at eye level: full body standing, body and head angled 45 degrees toward the right side of the frame, identical face and hair as <image2>, identical outfit, proportions, and footwear as <image1>, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.`
- **`three_quarter_left`:**
  Same as above, with `angled 45 degrees toward the left side of the frame`.
- **`side` / `side_right`:**
  `Re-render the person from <image1> as a strict RIGHT-SIDE profile view at eye level: full body standing in full 90-degree side profile with their right side facing the camera, identical face profile and hair as <image2>, identical outfit, proportions, and footwear as <image1>, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.`
- **`side_left`:**
  Same as above, with `strict LEFT-SIDE profile view` and `their left side facing the camera`.
- **`three_quarter_rear`:**
  `Re-render the person from <image1> as a THREE-QUARTER REAR view at eye level: full body standing seen from behind at a 45-degree angle turned slightly to the side, back of the head and hair matching <image2>, identical outfit, proportions, and footwear as <image1>, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.`
- **`back`:**
  `Re-render the person from <image1> as a strict BACK view at eye level: full body standing seen directly from behind, camera positioned straight behind the person, face completely hidden, back of the head and hair matching <image2>, back of the exact same outfit, proportions, and footwear as <image1>, {background}, photorealistic, sharp focus, entire body from head to shoes in frame.`
- **`headshot`:**
  `Close-up headshot photograph of the person from <image1> at eye level: head and shoulders filling the frame with slight space above the head, facing the camera directly, calm relaxed expression, identical face and hair as <image1>, wearing the same neckline and clothing visible in <image2>, {background}, photorealistic, sharp focus on the eyes, natural skin texture.` *(Omit the `<image2>` clause if no `front_view` was generated.)*
- **Expression headshot `{expr}`:**
  Same as `headshot`, replacing `calm relaxed expression` with `{expr}` and adding `only the facial expression changes; identical face structure, hair, and clothing`.

### Prompts (`angle_lora=true`, Qwen 2.1 Angle LoRA trigger phrasing)
Lead each prompt with its trained trigger phrase and keep the `<image1>` / `<image2>` identity and outfit anchoring + `{background}, character reference sheet, photorealistic, sharp focus`:
- `three_quarter_left`: `Make the shot a full body three-quarter view of the person from <image1> facing left, ...`
- `three_quarter` / `three_quarter_right`: `Make the shot a full body three-quarter view of the person from <image1> facing right, ...`
- `side_left`: `Make the shot a full body side view of the person from <image1> facing left, ...`
- `side` / `side_right`: `Make the shot a full body side view of the person from <image1> facing right, ...`
- `three_quarter_rear`: `Make the shot a full body three-quarter rear view of the person from <image1> turned right, ...`
- `back`: `Make the shot a full body rear view of the person from <image1>, camera directly behind, face not visible, ...`
- `headshot` / `{expr}`: `Make the shot a head shot front view of the person from <image1>, ...`

## Step 3 — Vision Quality Check & One-Shot Retry (only if `{{verify}}` is `true`)

Batch-inspect all generated views (up to 8 per `image_analyze(images=[...])` call) checking for:
1. **Pose collapse** (e.g. `back` view turning around to show the face, or `side` view staying front/3/4).
2. **Framing cutoff** (head or feet cropped out on a full-body view).
3. **Major identity or outfit drift** compared against `front_view` and `raw_source`.

Retry any collapsed or clearly broken view **once** with stronger camera-placement phrasing (e.g. for `back`: `"camera positioned directly behind the subject, only the back of the head and back of the outfit visible, face completely hidden"`, omitting any pinned `seed` on the retry so it samples a new trajectory). Do not retry more than once per view; flag any remaining flaws clearly in the report.

## Step 4 — SeedVR2 2× Upscale (only if `{{upscale}}` is `true`)

Upscale each final individual view in parallel (`1200×1600` → `2400×3200`):
```
image_gen(action="upscale", image=<view>, scale=2.0, wait=true)
```
Replace each view handle with its upscaled output.

## Step 5 — Stitched Contact Sheet (only if `{{contact_sheet}}` is `true`)

Stitch the finished individual views horizontally with zero extra diffusion cost:
```
image_ops(action="stitch", image=<first_view>, stitch_images=[<remaining_views>], direction="right", match_size=true, spacing=8, background="#ffffff")
```
If `{{photo_left}}` is also `true`, prepend the original photo on the left:
```
image_ops(action="stitch", image=<contact_sheet>, stitch_images=["{{image}}"], direction="left", match_size=true, spacing=8, background="#ffffff")
```

## Step 6 — Clean Directory Export for `@character-motion-transfer` (only if `{{save_dir}}` is set)

Copy each final individual view into `{{save_dir}}` via `fs(action="copy")` using sorted filenames with **headshot first, then full-body views** (matching `@character-motion-transfer`'s `ref_images` order):
- `01_headshot.png` (if generated)
- `02_front.png`, `03_three_quarter.png`, `04_side.png`, `05_back.png` (in requested order)
- `06_expr_1.png`, ... (if expressions were generated)
- `contact_sheet.png` (if `contact_sheet=true` — note: omit from `save_dir` if the folder is meant solely for `ref2vid`, or warn the user so `ref2vid` only loads individual views).

If `{{save_dir}}` is outside writable roots, do not fail the run — report the exact `~/.cache/archon/images/` paths so the user can copy them directly.

## Notes

- **Never** stack `qwen_image/qwen-image-edit-2511-multiple-angles-lora.safetensors` (`<sks>` phrases): it is incompatible with Qwen Image 2.1 (hidden dim 4096 vs 3072 → shape mismatch). Only `qwen_image/character_creation.safetensors` is Qwen 2.1-compatible.
- **Never** pass a transparent-alpha PNG canvas into Qwen `edit`; always flatten cutouts onto opaque `#ffffff`.
- Individual views are already native `1200×1600`, so the old 672px band-padded `denoise=0.4` redraw pass is unnecessary; use `upscale=true` (SeedVR2) when higher resolution is desired.

## Reporting

Report each individual view labeled clearly with its handle (`i#N`), dimensions, and path (plus any retried views, contact sheet handle if enabled, and `save_dir` path if exported). Note any minor imperfections so the user can re-run a single angle cleanly.
