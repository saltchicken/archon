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
4. **Analyze source motion** (`video_ops` extract_frame first + last, then `image_analyze`): describe pose, framing, background, and the actual motion (expression shifts, light changes, camera movement) so the prompt can name it explicitly.
5. **Generate** (`video_gen` ref2vid):
   - `ref_images`: ALL individual character images, ordered close-up first, then full-body views.
   - `ref_videos`: the source video.
   - `aspect_ratio` / dimensions: match the **source video's orientation** (portrait 800×1190 ≈ 2:3 → 768×1152; 9:16 / 3:4 portrait → 768×1024; 16:9 landscape → 1376×768).
   - `duration` / `length`: match the source duration in seconds at 24fps.
   - `timeout_secs`: pass `1200` (or higher) for portrait `ref2vid` runs — the default `900s` can time out while ComfyUI is still finishing the render.
   - `turbo: true`: always enabled — use the 8-step fast path for every ref2vid run unless the user explicitly asks for full quality.
   - `prompt`: full-reference mode. Name the character with their defining features, instruct replacement of the video's subject, describe the motion frame-for-frame (pose, expression change, lighting effects, background), and state that camera framing/background/pacing stay unchanged. Reference `<Picture N>` for each image and `<Video 1>` for the source.
   - `wait: true` so the result is available for trimming in the same run.
6. **Trim to source duration** (`video_ops` trim, mode=accurate): MiniMax H3 snaps duration to the 17k+5 frame grid (e.g. 60f → 73f @ 24fps), so trim the output back to the exact source frame count/duration.
7. **Report**: output path, dimensions, fps, frame count, and what was trimmed.

## Notes
- Do not pass `output=` to `video_gen` or `video_ops` unless the user explicitly requests a path (default cache dirs apply).
- The source's audio is carried over automatically as `<Audio 1>`; keep it unless the user asks otherwise.
- If the character images are inconsistent (different outfits/faces), flag it and ask which set to use before generating.
