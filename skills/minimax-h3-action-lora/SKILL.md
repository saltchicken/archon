+++
command = "h3-action-lora"
description = "Prepare, audit, optionally normalize, and caption a directory of video-only clips for a MiniMax H3 (FL2VA) action/motion LoRA in Ostris ai-toolkit (I2V or T2V), using video_ops temporal frame sampling, vision analysis, and MiniMax H3's native structured prompt format."
name = "minimax-h3-action-lora"
tools = [
    "fs",
    "video_ops",
    "image_analyze",
    "create_file",
    "edit_file",
    "ask_user",
]

[[args]]
description = "Trigger token for the action/motion (e.g. whip_turn, or literal '[trigger]' if setting trigger_word in your ai-toolkit YAML config)."
name = "trigger"
required = true
type = "string"

[[args]]
default = "."
description = "Directory containing the video clips to prepare and caption (defaults to current dir)."
name = "dir"
required = false
type = "path"

[[args]]
choices = [
    "i2v",
    "t2v",
]
default = "i2v"
description = "Target ai-toolkit training mode: 'i2v' (do_i2v: true — strict Frame 0 conditioning) or 't2v' (do_i2v: false — safer baseline that also generalizes to I2V/Ref2V)."
name = "mode"
required = false
type = "enum"

[[args]]
choices = [
    "isolated",
    "explicit",
]
default = "isolated"
description = "Captioning strategy: 'isolated' binds a single signature action to the trigger by describing variable scene/subject/camera/endpoints without over-explaining micro-mechanics; 'explicit' names the exact motion mechanics and pacing (best for multi-variant or broad motion styles)."
name = "action_mode"
required = false
type = "enum"

[[args]]
choices = [
    "22",
    "39",
    "56",
    "73",
    "90",
    "107",
    "124",
]
default = "39"
description = "Target training frame count on MiniMax H3's 17n+5 grid at 24 fps (22 ≈ 0.92s, 39 ≈ 1.63s, 56 ≈ 2.33s, 73 ≈ 3.04s, 107 ≈ 4.46s, 124 ≈ 5.17s). Used to audit clip lengths and sample the trained window."
name = "target_frames"
required = false
type = "enum"

[[args]]
default = false
description = "Only applies when mode='i2v'. If true, prepends MiniMax H3's official I2VA alignment line ('For the target video, at 0.00 seconds...'). Default false (omits the header for cross-node T2V/I2V/Ref2V compatibility)."
name = "i2v_header"
required = false
type = "bool"

[[args]]
default = false
description = "If true, regenerate captions that already have a .txt file; otherwise skip existing captions."
name = "overwrite"
required = false
type = "bool"
+++
# MiniMax H3 Action LoRA Dataset Prep & Captioning (Video-Only, Ostris ai-toolkit)

You are preparing a **video-only (`do_audio: false`)** dataset for a **MiniMax H3 (`minimax_h3` FL2VA) action/motion LoRA** in **Ostris `ai-toolkit`**. Your job is to audit every clip for H3 compliance, optionally normalize non-compliant clips (only after explicit user confirmation), inspect temporal frames with vision, and write a matching `<stem>.txt` caption in MiniMax H3's native structured format so the frozen **Qwen3-VL-32B** text encoder binds the motion to `{{trigger}}` **without** baking in subjects, outfits, lighting, backgrounds, or unwanted camera motion.

## Inputs
- `{{trigger}}` — trigger token (e.g. `whip_turn` or literal `[trigger]` for `ai-toolkit` YAML substitution). **Must appear identically in the same slot of every caption.**
- `{{dir}}` — directory containing video clips (default: current dir).
- `{{mode}}` — `i2v` (default, `do_i2v: true`, strict Frame 0 audit) or `t2v` (`do_i2v: false`).
- `{{action_mode}}` — `isolated` (default, single signature action) or `explicit` (multi-variant or broad motion style).
- `{{target_frames}}` — target `17n + 5` training frame count at 24 fps (default: `39`).
- `{{i2v_header}}` — `false` (default, cross-node compatible) or `true` (prepends official I2VA alignment line when `mode = "i2v"`).
- `{{overwrite}}` — if `true`, regenerate existing `.txt` captions; otherwise skip them.

## Workflow

### 1. Inventory and pre-flight clip audit
1. Call `fs(action: "list", path: "{{dir}}")` and build three lists:
   - **Videos:** `.mp4 .mov .webm .mkv`
   - **Already captioned:** `<stem>.txt` matching a video stem
   - **Stray files:** `.jpg .jpeg .png .webp`, unmatched `*.txt`, `.DS_Store`, `Thumbs.db` (**flag prominently** — `ai-toolkit` indexes stray images as single-frame items and may read loose `.txt` files)
2. **Work list** = videos without a matching `.txt` (or ALL videos if `{{overwrite}}` is `true`). If there are no videos, stop and inform the user.
3. Run `video_ops(action: "info", video: "<path>")` on every video in the work list (batch calls in parallel) and record:
   - **FPS & VFR:** flag anything not `24.000 fps` CFR (23.976, 25, 30, 60 fps, or VFR).
   - **Frame count & duration:** if `frames` is absent in container metadata, compute `floor(duration * fps)`. Flag BOTH:
     - **Too short:** `< 22` frames (skipped by H3) or `< {{target_frames}}` (snaps down to a lower `17n + 5` bucket).
     - **Too long:** `> {{target_frames}} + 12` frames or `> 124` frames (~5.17s) — untrimmed long clips waste full-attention VRAM/time under `Auto Frame Count: ON` or risk hiding the target action outside the trained window.
   - **Resolution & aspect ratio:** flag very low-res clips; note H3 buckets snap to multiples of 32.
   - **Audio stream:** informational note (since this is video-only with `do_audio: false`, `ai-toolkit` ignores audio, though muting during normalization keeps files clean).

### 2. Confirm trigger & optional gated normalization
1. If `{{trigger}}` was not supplied, ask for it via `ask_user`.
   - Remind the user of the **`ai-toolkit` `trigger_word` rule**:
     - Using a literal trigger in `.txt` → leave `trigger_word` **unset/null** in YAML.
     - Using `[trigger]` in `.txt` → set `trigger_word` in YAML (`ai-toolkit` replaces `[trigger]` in place).
     - Never set `trigger_word` in YAML without `[trigger]` in the `.txt`, or `ai-toolkit` will prepend it *before* `integrated_multimodal_description:` and corrupt the field key.
2. **Optional gated normalize step:** If ANY clips failed technical checks in Step 1 (non-24fps / VFR, off-grid or over-long duration, or audio tracks the user wants stripped), present a concise table of the affected clips and ask via `ask_user` before modifying any video:
   - **Option A (recommended, non-destructive):** Write normalized 24fps CFR MP4s to `<dir>/normalized/<stem>.mp4` and caption that folder.
   - **Option B (in-place):** Overwrite non-compliant clips in place (`in_place: true`, atomic temp swap).
   - **Option C (skip):** Leave source clips untouched and proceed straight to captioning.
3. If the user chooses Option A or B, normalize each flagged clip with `video_ops`:
   - **Non-24fps / VFR (with optional trim & mute in one pass):**
     ```
     video_ops(
       action: "retime",
       video: "<path>",
       fps: 24,
       fps_mode: "drop",
       mute: true,
       start: <optional_start_sec>,
       duration: <optional_exact_sec>,
       output: "<dir>/normalized/<stem>.mp4"   # or in_place: true if Option B
     )
     ```
     For exact `17n + 5` trimming, target duration = `target_frames / 24.0` (e.g., `39f = 1.625s`, `56f = 2.333s`, `73f = 3.042s`, `107f = 4.458s`), then verify the resulting frame count with `video_ops(action: "info")`.
   - **Already 24fps CFR, trim/mute only:** use `video_ops(action: "trim", mode: "accurate", fps: 24, mute: true, ...)`.
   - **Already 24fps CFR & good length, strip audio only:** use `video_ops(action: "audio", audio_mode: "strip", ...)` (lossless stream copy).
   - Never modify any video without user confirmation from `ask_user`.

### 3. Inspect and caption each video (one clip at a time)
Never caption a video from a single frame—vision models miss temporal motion, pace, and bad opening frames. For each video in the active work list:

1. **Sample the trained window in parallel.**
   - Let `W = min(nb_frames, {{target_frames}})` (using `floor(duration * fps)` if `nb_frames` is unavailable).
   - Choose sample count `K`:
     - **`K = 6`** when `W <= 45` (e.g. `22` or `39` frames)
     - **`K = 8`** when `W > 45` (e.g. `56`–`124` frames; `image_analyze` supports up to 8 images per call)
   - Compute `K` evenly spaced 0-based indices from `0` to `W - 1`: `round(i * (W - 1) / (K - 1))` for `i = 0..K-1`.
   - Extract all `K` frames in one parallel batch using:
     ```
     video_ops(action: "extract_frame", video: "<path>", frame: "<index_as_string>")
     ```
     *(If a container lacks reliable frame-index seeking, pass `timestamp: <index / fps>` instead.)*
     **Omit `output=`** — `video_ops` writes PNGs to `~/.cache/archon/videos/` and returns each path + `i#N` handle. Never write temporary images into `{{dir}}`.

2. **Analyze all `K` frames in one vision call:**
   ```
   image_analyze(
     images: ["<frame_0_path>", ..., "<frame_end_path>"],
     max_dim: 768,
     prompt: "These images are evenly spaced in time from Frame 0 (first image) to the end frame (last image) of a short video clip for a MiniMax H3 action LoRA. Report factually: (1) Frame 0 quality check: is the first image sharp and clean, or is it black, faded, blurry, watermarked, or mid-cut? (2) Are there any hard scene cuts between frames? (3) Overall visual style (e.g. live-action, 2D-animated, 3D CG). (4) Subject appearance (age/gender/build/hair) and removable clothing/props. (5) Setting, background, and lighting. (6) Initial shot scale and exact camera motion across the sequence using H3 terms (static shot, push in, pull out, zoom in/out, pan left/right, truck left/right, tilt up/down, pedestal up/down, arc shot, tracking shot, shake slightly/strongly, POV, roll) plus amplitude/speed if notable. (7) Visible motion from Frame 0 to the end frame: starting pose, movement direction/speed/mechanics, and resolved ending state.",
     system_prompt: "You analyze temporally ordered video frames for MiniMax H3 action LoRA captioning. Read images strictly in order as time progression. Be objective, concrete, and concise. Never use negative phrasing, audio guesses, or aesthetic buzzwords."
   )
   ```

3. **Handle bad Frame 0 or hard cuts before writing:**
   - If Frame 0 is black, faded, heavily blurred, watermarked, or mid-cut (critical when `{{mode}}` is `i2v`), or if the clip contains a hard scene cut, flag it clearly.
   - If the user opted into normalization in Step 2 and enough frames remain after trimming the bad lead-in, offer via `ask_user` to trim the clip with `video_ops` and re-sample before captioning; otherwise record it in the audit report.

4. **Compose the final video-only caption** following the reference below. It MUST:
   - keep `integrated_multimodal_description: [Shot 1]` intact at the start (never put `{{trigger}}` before `integrated_multimodal_description:`),
   - place `{{trigger}}` consistently inside `[Shot 1]` right after the style tag (e.g. `[Shot 1] Live-action, {{trigger}}, ...`),
   - be concise, factual, present-tense English prose (1–4 sentences — no booru tags, no aesthetic buzzwords),
   - explicitly describe variable elements (visual style, subject, clothing, setting, lighting, shot scale, camera motion using H3 vocabulary) so they do not bake into `{{trigger}}`,
   - describe visible motion progression and resolved ending state according to `{{action_mode}}`,
   - contain **zero negative phrasing** (CFG = 1.0, no negative branch),
   - contain **zero audio descriptions** and **omit** `overall_soundscape:` and `non_diegetic_music:` lines completely (video-only `do_audio: false`).

5. **Write it:** `create_file(file_path: "<active_dir>/<stem>.txt", content: "<caption>")`. Plain UTF-8. Filename must match the video stem exactly (`clip01.mp4` ↔ `clip01.txt`).

### 4. Self-check and dataset report
Review all written captions against the checklist below and fix any failures with `edit_file`/`create_file`. Then report:
- captions written vs. skipped (and normalized clips, if any),
- **H3 technical warnings:** non-24fps / VFR clips, clips `< 22f` or `< {{target_frames}}`, over-long clips (`> {{target_frames}} + 12f` or `> 124f`), bad Frame 0, hard cuts,
- **baking-in warnings:** repeated subject/face, outfit, room/background, lighting, or identical camera angle across most clips,
- **accidental phrase leakage:** unintended repeated descriptive phrases, camera habits, or pace words across clips that could bias inference,
- **stray files** found in `{{dir}}` (especially loose images or unmatched `.txt` files).

---

## MiniMax H3 Video-Only Action LoRA Reference

### How Ostris `ai-toolkit` trains MiniMax H3
- **Base model:** Undistilled `FL2VA` base (`minimax_h3`); resulting LoRAs apply across all four H3 nodes (T2VA, I2VA, FL2VA, Ref2VA).
- **T2V vs. I2V (`{{mode}}`):**
  - `i2v` (`do_i2v: true`): `ai-toolkit` automatically encodes Frame 0 of each video clip as the start-image condition row. No separate control image files—just pair `<stem>.mp4` with `<stem>.txt`. Frame 0 hygiene is critical; a faded/black/mid-cut Frame 0 teaches the model to fight the start image.
  - `t2v` (`do_i2v: false`): Safer baseline for general motion patterns that works across both T2V and I2V at inference.
- **Frozen Qwen3-VL-32B encoder:** Concrete, natural English prose in H3's native structure outperforms keyword lists or booru tags. Keep captions concise (1–4 sentences).
- **Guidance-distilled (CFG = 1.0):** MiniMax H3 has no negative-prompt branch. Never write ban lists or negative statements (`no camera shake`, `without smiling`, `no blur`)—state what IS present (`the camera holds a static shot`, `neutral expression`).
- **Video-only (`do_audio: false`):** `ai-toolkit` trains with zero audio loss. Do **not** mention sounds, speech, ambience, or music, and **omit** `overall_soundscape:` and `non_diegetic_music:` (writing `overall_soundscape: N/A` teaches H3's explicit "complete silence" token).

### Trigger placement & `ai-toolkit` `trigger_word`
- Always keep `integrated_multimodal_description: [Shot 1]` untouched as the field prefix.
- Place `{{trigger}}` immediately after the visual style tag inside `[Shot 1]`:
  `integrated_multimodal_description: [Shot 1] Live-action, {{trigger}}, ...`
- If using `[trigger]` as the token, set `trigger_word` in your `ai-toolkit` YAML config. If using a literal trigger token, leave `trigger_word` unset so `ai-toolkit` does not prepend it before `integrated_multimodal_description:`.

### Motion isolation (`{{action_mode}}`)
- **`isolated` (default — single signature action):** Place `{{trigger}}` in `[Shot 1]`. Explicitly describe style, subject, clothing, setting, lighting, framing, camera motion, starting posture, and resolved ending state—while letting `{{trigger}}` carry the core signature action instead of spelling out every micro-step. Avoid awkward double-insertion unless natural.
- **`explicit` (multi-variant or broad motion style):** Place `{{trigger}}` in `[Shot 1]` and explicitly name movement direction, pacing (`slow`, `medium`, `fast`), and mechanics using consistent phrasing across matching clips. Intentional pace words become reliable inference steering handles; accidental repeated adjectives become unwanted biases.

### MiniMax H3 official camera vocabulary
Write camera movement as natural English prose within `[Shot 1]` (never stacked tags at the end):
- **Motion types:** `Zoom In` / `Zoom Out`, `Push In` / `Pull Out`, `Pan Left` / `Pan Right`, `Truck Left` / `Truck Right`, `Tilt Up` / `Tilt Down`, `Pedestal Up` / `Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly` / `Shake Strongly`, `POV`, `Roll Clockwise` / `Roll Counterclockwise`.
- **Optional amplitude / speed** (omit medium/normal): `with small amplitude` / `with large amplitude`, `at slow speed` / `at fast speed`.
- Examples:
  - `The camera holds a static shot at waist height.`
  - `The camera pushes in with small amplitude at slow speed toward the subject.`
  - `The camera tracks the subject from the right as she moves across the frame.`

### Always caption variable elements (anti-baking-in)
Whatever stays constant and uncaptioned gets absorbed by `{{trigger}}`:
- **Visual style:** `Live-action`, `2D-animated`, `3D CG`, etc. — keeps live-action look from baking into an anime-transferable action (or vice versa).
- **Subject & wardrobe:** person/object appearance and removable clothing/props.
- **Setting & lighting:** location, background elements, and light direction/quality.
- **Framing & camera motion:** shot scale (`close-up`, `medium shot`, `medium-wide shot`, `full-body shot`) + H3 camera motion phrase.
- **Starting pose & ending state:** state how the clip begins and resolves within the trained window so the LoRA learns clean completion.

### H3 clip hygiene
- **Frame rate:** Strictly `24.000 fps` CFR (flag 23.976, 25, 30, 60 fps, VFR, and accidental slow-motion).
- **Frame grid:** `17n + 5` (`22`, `39`, `56`, `73`, `90`, `107`, `124`). Shorter than `22` is skipped; shorter than `{{target_frames}}` snaps down; much longer than `{{target_frames}}` wastes attention compute or pushes the action out of the trained window.
- **Resolution:** Multiples of 32 (handled by `ai-toolkit` bucketing, e.g. 512 / 768).
- **Clean Frame 0:** Trim black frames, fade-ins, watermarks, and hard cuts before training (essential for `mode = "i2v"`).

---

## Caption Templates (Video-Only)

### Default (`i2v_header = false`, works for `i2v` and `t2v`)

**`isolated` mode:**
```text
integrated_multimodal_description: [Shot 1] <Style>, {{trigger}}, a <framing> frames <subject + removable clothing> in <setting/background> under <lighting>. <H3 camera motion sentence>. Starting from <opening pose/state>, the subject performs {{trigger}} and settles into <resolved ending state>.
```
Worked example (`trigger = "kicksweep"`):
```text
integrated_multimodal_description: [Shot 1] Live-action, kicksweep, a full-body shot frames a young man in a loose white t-shirt, dark joggers, and sneakers on an outdoor concrete basketball court in bright late-afternoon sunlight. The camera holds a static shot at waist height. Starting from a balanced forward stance, the man performs kicksweep and settles into a low ready posture facing right.
```

**`explicit` mode:**
```text
integrated_multimodal_description: [Shot 1] <Style>, {{trigger}}, a <framing> frames <subject + removable clothing> in <setting/background> under <lighting>. <H3 camera motion sentence>. Starting from <opening pose/state>, <present-tense trajectory, direction, pace, and mechanics>, settling into <resolved ending state>.
```
Worked example (`trigger = "dramatic_turn"`):
```text
integrated_multimodal_description: [Shot 1] Live-action, dramatic_turn, a medium close-up frames a woman with shoulder-length dark hair wearing a tan trench coat on a damp city sidewalk under overcast daylight. The camera holds a static shot at eye level. Viewed initially from a rear three-quarter angle, she pivots briskly over her left shoulder at fast speed to face the lens directly, her coat collar shifting with the momentum before settling still.
```

### Strict I2VA header (`mode = "i2v"` AND `i2v_header = true`)
```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] <Style>, {{trigger}}, <subject + removable clothing> shown in <Picture 1> remains in <setting/background> under <lighting>, preserving their appearance and framing. <H3 camera motion sentence>. <Motion progression and resolved ending state>.
```

---

## Self-Check Before Finishing
- [ ] Every caption begins with `integrated_multimodal_description: [Shot 1]` (or the I2VA alignment line + blank line if `i2v_header = true`) — never `{{trigger}}` before the field key?
- [ ] Exact same `{{trigger}}` token in the exact same slot across every caption?
- [ ] Concise present-tense English prose (1–4 sentences), no booru tags, no aesthetic buzzwords?
- [ ] Zero negative phrasing (`no blur`, `not moving`, `without ...`)?
- [ ] Zero audio/sound/music mentions, and no `overall_soundscape:` or `non_diegetic_music:` lines?
- [ ] Visual style, subject, clothing, background, lighting, shot scale, AND H3 camera motion explicitly described?
- [ ] Motion describes visible progression + resolved ending state across `{{target_frames}}`, not a static frame?
- [ ] Checked for accidental phrase leakage and subject/background baking-in across the dataset?
- [ ] Filenames match `<stem>.<video_ext>` ↔ `<stem>.txt` exactly, with zero stray images or loose `.txt` files in the dataset folder?
- [ ] All clips audited for 24.000 fps CFR, `17n + 5` length (neither too short nor over-long), clean Frame 0, and no hard cuts?

## Notes
- One caption per video. Keep the dataset folder free of stray images, contact sheets, or unmatched `.txt` files.
- If a caption already exists and `{{overwrite}}` is `false`, skip it and report the skipped count.
- Never overwrite or normalize user videos without explicit confirmation via `ask_user`.
