+++
command = "character-motion-transfer"
description = "Replace the person in a video with a character from a reference-image directory via MiniMax H3 ref2vid, then trim to source duration."
name = "character-motion-transfer"
tools = [
    "fs",
    "image_analyze",
    "video_ops",
    "video_gen",
]

[[args]]
description = "Directory of character reference images (face + full-body views)"
name = "character_dir"
required = true
type = "path"

[[args]]
description = "Source video whose motion to transfer onto the character"
name = "video"
required = true
type = "path"
+++
Transfer the motion of a source video onto a character defined by a directory of reference images, using MiniMax H3 ref2vid.

## Inputs
- `character_dir`: directory containing individual reference images of the character (typically a frontal close-up plus full-body front/three-quarter/side/back views, such as the exported `save_dir` from `@character-sheet`).
- `video`: the source video whose motion, framing, and pacing should be reproduced.

## Procedure
1. **Inventory the character directory** (`fs` list). Expect multiple individual images (skip any combined contact sheet if present); identify which is the frontal close-up (best face identity) and which are full-body views.
2. **Analyze the character images** (`image_analyze`, batch all of them): confirm identity/outfit consistency across views and note the best identity anchor.
3. **Inspect the source video** (`video_ops` info): get dimensions, fps, frame count, duration. Note the reference-video constraints: 2–15s, 24fps, 64–1536px per side. If fps ≠ 24 or duration out of range, transcode/trim the source first.
4. **Analyze source motion** (`video_ops` extract_frame first + last, then `image_analyze`): describe pose, framing, background, and the actual motion (expression shifts, light changes, camera movement) so the prompt can name it explicitly. ALSO enumerate EVERY piece of visible content in the source video beyond the person being replaced: other people or body parts (e.g. a POV/reclined body, hands, legs), props, clothing items, and environment elements (walls, furniture, lighting, bedding). Each enumerated item must become its own `<Subject N>` in the prompt.
5. **Generate** (`video_gen` ref2vid):
   - `ref_images`: ALL individual character images, ordered close-up first, then full-body views.
   - `ref_videos`: the source video.
   - `aspect_ratio` / dimensions: match the **source video's orientation** (portrait 800×1190 ≈ 2:3 → 768×1152; 9:16 / 3:4 portrait → 768×1024; 16:9 landscape → 1376×768).
   - `duration` / `length`: match the source duration in seconds at 24fps.
   - `timeout_secs`: pass `1200` (or higher) for portrait `ref2vid` runs — the default `900s` can time out while ComfyUI is still finishing the render.
   - `turbo: true`: always enabled — use the 8-step fast path for every ref2vid run unless the user explicitly asks for full quality.
   - `prompt`: full-reference mode. BEFORE writing it, read the "MiniMax H3 Full-Reference Mode Prompt Guide" in the `video_gen` knowledge collection and use its six-section format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`). Define the source video's person as a `<Subject N>` whose pose, body orientation, head tilt, and gaze are TRANSFERRED to the character — the character must face the same way as the reference subject, never a neutral front re-render. Reference `<Picture N>` for each image and `<Video 1>` for the source.
   - **Multi-subject preservation (critical):** ref2vid regenerates the WHOLE frame from the prompt; any visible content not explicitly defined and described can be dropped (known failure: POV body/penis vanishing when only the character is defined). Therefore: (a) define EVERY enumerated item from step 4 as its own `<Subject N>` — the replaced person gets `attribute_transfer` in `retention_analysis`, while all other subjects (other people/body parts, props, environment) get `fully_preserved`; (b) `detailed_description` must explicitly describe each preserved subject's appearance and position in the frame, not just the character; (c) state in `summary` that the non-character subjects are kept unchanged.
   - `wait: true` so the result is available for trimming in the same run.
   - **Proven model settings (Eros Max ref2va):** `unet_name="minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors"`, `sampler_name="res_multistep"` (the field is `sampler_name`, NOT `sampler`), `scheduler="simple"`, `denoise=1.0`, `ref_image_size="match"`, `include_video_audio=true`.
   - **Turbo gotcha:** when `turbo: true`, do NOT pass `steps=20` — an explicit `steps` value overrides turbo's 8-step default and the run silently renders at 20 steps without turbo. Either omit `steps` or pass `steps=8`.
   - **Face lock (critical):** ref2vid may transfer only the outfit and keep the source video's face. The prompt must explicitly state the face is REPLACED (e.g. "her FACE IS REPLACED — <Subject 1>'s face from <Picture 1> replaces the face of the woman in <Video 1> entirely; this is a face swap plus outfit swap, not an outfit-only transfer"), and `retention_analysis` must list the facial identity features (eyes, brows, nose, lips, face shape, skin tone, hair parting) as transferred frame-by-frame. If the face still drifts, reduce `ref_images` to the close-up + full-body front only — extra views dilute the face anchor.
6. **Trim to source duration** (`video_ops` trim, mode=accurate): MiniMax H3 snaps duration to the 17k+5 frame grid (e.g. 60f → 73f @ 24fps), so trim the output back to the exact source frame count/duration.
7. **Report**: output path, dimensions, fps, frame count, and what was trimmed.

## Notes
- Do not pass `output=` to `video_gen` or `video_ops` unless the user explicitly requests a path (default cache dirs apply).
- The source's audio is carried over automatically as `<Audio 1>`; keep it unless the user asks otherwise.
- If the character images are inconsistent (different outfits/faces), flag it and ask which set to use before generating.
