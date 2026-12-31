+++
command = "character-sheet"
description = "Generate a 4-view character turnaround sheet (front, three-quarter, side, back) from a single photo via Qwen Image 2.1 (AusBoss workflow), with optional SeedVR2 2x upscale, head close-ups/expressions row, 2x per-view redraw refinement, individual view crops, and source photo on the left."
name = "character-sheet"
tools = [
    "image_gen",
    "image_ops",
]

[[args]]
description = "Source character photo (local path, i#N handle, or attachment selector)"
name = "image"
required = true
type = "path"

[[args]]
description = 'Optional background description (omit for "one plain white background")'
name = "background"
required = false
type = "string"

[[args]]
description = 'Optional details not visible in the source photo (e.g. "blue jeans and white sneakers")'
name = "details"
required = false
type = "string"

[[args]]
default = false
description = "Add a row of 4 head close-ups stitched underneath the sheet"
name = "closeups"
required = false
type = "bool"

[[args]]
default = false
description = "Use 4 front-facing expressions instead of head turns in the close-ups row (implies closeups=true)"
name = "expressions"
required = false
type = "bool"

[[args]]
default = "calm, relaxed face"
description = "Expression 1 (far left) when expressions=true"
name = "expression_1"
required = false
type = "string"

[[args]]
default = "big, warm smile"
description = "Expression 2 when expressions=true"
name = "expression_2"
required = false
type = "string"

[[args]]
default = "surprised, raised eyebrows"
description = "Expression 3 when expressions=true"
name = "expression_3"
required = false
type = "string"

[[args]]
default = "annoyed, slight frown"
description = "Expression 4 (far right) when expressions=true"
name = "expression_4"
required = false
type = "string"

[[args]]
default = false
description = "Upscale the sheet (and close-ups row if enabled) 2x with SeedVR2 (1344x768 -> 2688x1536, close-ups 2048x512 -> 4096x1024)"
name = "upscale"
required = false
type = "bool"

[[args]]
default = false
description = "Redraw each of the 4 sheet views at 2x (672x1536 -> 2688x1536 sheet) using Qwen 2.1 denoise=0.4 refinement"
name = "redraw"
required = false
type = "bool"

[[args]]
default = false
description = "Also save each of the 4 individual sheet views as separate cropped images"
name = "save_views"
required = false
type = "bool"

[[args]]
default = false
description = "Stitch the original photo onto the left of the final sheet with an 8px white divider"
name = "photo_left"
required = false
type = "bool"

[[args]]
description = "Optional shared random seed across generation passes"
name = "seed"
required = false
type = "int"
+++
# Qwen Image 2.1 Character Sheet (AusBoss Workflow)

Reproduces AusBoss's Qwen Image 2.1 Character Sheet workflow using `image_ops` and `image_gen` (`edit` + `upscale`, full 25-step base Qwen 2.1 without Fast/Viggle Turbo).

## Resolved Parameters

- **Source photo:** `{{image}}`
- **Background:** trim leading whitespace and trailing whitespace/periods from `{{background}}`; if empty, use `one plain white background`. Call this `{background}`.
- **Extra details:** trim leading whitespace and trailing whitespace/periods from `{{details}}`. Call this `{details}`.
- **Close-ups row:** enabled if `{{closeups}}` is `true` **or** `{{expressions}}` is `true`.
- **Seed:** if `{{seed}}` is set, pass the same `seed` to every `image_gen` call; otherwise omit `seed`.
- **Output paths:** never pass `output=` to `image_ops` unless the user explicitly asked for a specific file path (keep `.cache/archon/images/` default).

## Step 1 — Core 4-View Sheet (1344×768)

1. **Pad source photo onto a wide `#808080` grey canvas (1344×768):**
   ```
   image_ops(action="pad", image="{{image}}", width=1344, height=768, background="#808080")
   ```
   Record the resulting handle/path as `sheet_canvas`.

2. **Assemble the sheet prompt:**
   - If `{details}` is empty:
     `Make a character turnaround sheet of the person in the picture: four views of this person in one row, each the same size, from the front, in a three-quarter view, from the side and from behind, framed the same way as in the picture, the same face, hair and clothes, on {background}.`
   - If `{details}` is non-empty:
     `Make a character turnaround sheet of the person in the picture: four views of this person in one row, each the same size, from the front, in a three-quarter view, from the side and from behind, framed the same way as in the picture, the same face, hair and clothes, on {background}. In every view where they can be seen, the person also has these details: {details}.`

3. **Generate the 4-view sheet:**
   ```
   image_gen(
     action="edit",
     image=<sheet_canvas>,
     width=1344,
     height=768,
     steps=25,
     cfg=1.0,
     sampler_name="euler",
     scheduler="simple",
     denoise=1.0,
     wait=true, // omit if no further steps are enabled
     prompt=<sheet_prompt>
   )
   ```
   Record the output handle/path as `sheet` (1344×768).

## Step 2 — Upscale Sheet 2× with SeedVR2 (only if `{{upscale}}` is `true`)

Sharpens and doubles the sheet to `2688×1536` (and serves as the cleanest starting image if `{{redraw}}` is also enabled).

```
image_gen(
  action="upscale",
  image=<sheet>,
  scale=2.0,
  wait=true // omit if no further steps are enabled
)
```
Update `sheet` to this `2688×1536` upscaled image.

## Step 3 — Redraw Each View at 2× (only if `{{redraw}}` is `true`)

Produces a sharper 2688×1536 sheet by refining each 672×1536 quarter with Qwen 2.1 latent img2img (`denoise=0.4`) guided by the original photo.

1. **Ensure `sheet` is 2688×1536:**
   - If `{{upscale}}` was `true`, `sheet` is already `2688×1536` from SeedVR2 — use it directly.
   - Otherwise, scale `sheet` 2× to `2688×1536`:
     ```
     image_ops(action="resize", image=<sheet>, width=2688, height=1536, keep_aspect=false, filter="lanczos3")
     ```
2. **Crop into 4 equal tiles (672×1536 each):**
   - `tile_1` (`from the front`): `x=0, y=0, width=672, height=1536`
   - `tile_2` (`in a three-quarter view`): `x=672, y=0, width=672, height=1536`
   - `tile_3` (`from the side`): `x=1344, y=0, width=672, height=1536`
   - `tile_4` (`from behind`): `x=2016, y=0, width=672, height=1536`
3. **For each of the 4 tiles (`tile_i`, `{view}`):**
   a. Sample the top-left 64×64 corner and stretch it to a `672×256` band:
      ```
      image_ops(action="crop", image=<tile_i>, x=0, y=0, width=64, height=64)
      image_ops(action="resize", image=<corner_i>, width=672, height=256, keep_aspect=false, filter="lanczos3")
      ```
   b. Stitch the band above and below the tile (`672×2048`):
      ```
      image_ops(action="stitch", image=<band_i>, stitch_images=[<tile_i>, <band_i>], direction="down", match_size=false, spacing=0)
      ```
   c. Refine with Qwen 2.1 (`denoise=0.4`, `encode_resolution=1024`, conditioned on the **original** `{{image}}`):
      ```
      image_gen(
        action="edit",
        image="{{image}}",
        latent_image=<banded_tile_i>,
        encode_resolution=1024,
        denoise=0.4,
        steps=25,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        wait=true,
        prompt="A sharp, detailed photograph of the person in the picture, seen {view}, framed exactly as in this view, on {background}: the same face, hair, skin, body and clothes. Fine detail in the hair, the skin and the fabric, in sharp focus, with natural light."
      )
      ```
   d. Crop the top and bottom 256px bands back off (`672×1536`):
      ```
      image_ops(action="crop", image=<refined_i>, x=0, y=256, width=672, height=1536)
      ```
4. **Reassemble the 4 refined views into `sheet` (2688×1536):**
   ```
   image_ops(action="stitch", image=<clean_1>, stitch_images=[<clean_2>, <clean_3>, <clean_4>], direction="right", match_size=false, spacing=0)
   ```
   Update `sheet` to this merged 2688×1536 image.

## Step 4 — Save Individual Views (only if `{{save_views}}` is `true`)

Always taken from `sheet` **before** adding close-ups or `photo_left`.
- If `{{redraw}}` was `true`, you already have the 4 individual 672×1536 views (`clean_1`..`clean_4`) — keep and report them directly.
- Else if `{{upscale}}` was `true`, crop `sheet` (`2688×1536`) into 4 quarters of `672×1536`:
  - Front: `x=0, y=0, width=672, height=1536`
  - Three-quarter: `x=672, y=0, width=672, height=1536`
  - Side: `x=1344, y=0, width=672, height=1536`
  - Back: `x=2016, y=0, width=672, height=1536`
- Otherwise, crop `sheet` (`1344×768`) into 4 quarters of `336×768`:
  - Front: `x=0, y=0, width=336, height=768`
  - Three-quarter: `x=336, y=0, width=336, height=768`
  - Side: `x=672, y=0, width=336, height=768`
  - Back: `x=1008, y=0, width=336, height=768`

## Step 5 — Close-ups Row Under Sheet (only if `{{closeups}}` or `{{expressions}}` is `true`)

1. **Pad the original photo onto a `#808080` grey canvas (2048×512):**
   ```
   image_ops(action="pad", image="{{image}}", width=2048, height=512, background="#808080")
   ```
   Record as `closeups_canvas`.

2. **Choose the close-ups prompt:**
   - **If `{{expressions}}` is `false` (head turns):**
     `Make four close-up photographs of the person in the first picture, in one row, each a square of the same size, separated, never overlapping, on {background}. The second picture shows this person from the front, the side and the back. The same face, hair, skin, clothes and accessories in all four, with anything worn on the head kept on. Each one shows the head and shoulders with space above the head. From left to right: the face straight from the front, looking at the camera; the face in a three-quarter view; the face in a strict side profile; the back of the head and the hair, the face not visible. Sharp focus, natural skin texture.`
   - **If `{{expressions}}` is `true` (4 front-facing expressions):**
     `Make four close-up photographs of the person in the first picture, in one row, each a square of the same size, separated, never overlapping, on {background}. The second picture shows this person from the front, the side and the back. The same face, hair, skin, clothes and accessories in all four, with anything worn on the head kept on; only the facial expression changes. Each one shows the head and shoulders from the front, looking at the camera, with space above the head. From left to right: {{expression_1}}; {{expression_2}}; {{expression_3}}; {{expression_4}}. Sharp focus, natural skin texture.`

3. **Generate the 2048×512 close-ups row** (feeding `closeups_canvas` as `<image1>` and `sheet` as `<image2>`):
   ```
   image_gen(
     action="edit",
     image=<closeups_canvas>,
     reference_images=[<sheet>],
     width=2048,
     height=512,
     steps=25,
     cfg=1.0,
     sampler_name="euler",
     scheduler="simple",
     denoise=1.0,
     wait=true,
     prompt=<closeups_prompt>
   )
   ```

4. **If `{{upscale}}` is `true`, upscale the close-ups row 2× with SeedVR2 (`2048×512` → `4096×1024`):**
   ```
   image_gen(
     action="upscale",
     image=<closeups_row>,
     scale=2.0,
     wait=true
   )
   ```
   Update `closeups_row` to this `4096×1024` upscaled image.

5. **Stitch the close-ups row underneath `sheet`:**
   ```
   image_ops(action="stitch", image=<sheet>, stitch_images=[<closeups_row>], direction="down", match_size=true, spacing=0, background="#ffffff")
   ```
   Update `sheet` to this combined image (`1344×1104`, or `2688×2208` when `upscale=true` or `redraw=true`).

## Step 6 — Original Photo on the Left (only if `{{photo_left}}` is `true`)

```
image_ops(action="stitch", image=<sheet>, stitch_images=["{{image}}"], direction="left", match_size=true, spacing=8, background="#ffffff")
```
Update `sheet` to this final image.

## Reporting

Report the final character sheet handle (`i#N`) and dimensions, plus the 4 individual view handles if `save_views=true`. Note clearly if any view looks off so the user can re-run with a new seed.
