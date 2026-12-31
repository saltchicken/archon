+++
command = "outfit-ref"
description = "Read outfit details from attached reference images and generate a photorealistic image of a character (via their MOSS-Image character LoRA) wearing that outfit."
name = "outfit-ref"
tools = ["image_gen", "knowledge"]

[[args]]
description = "Reference image(s) to read the outfit from (attachments, i#N handles, or local paths)"
name = "refs"
required = true
type = "string"

[[args]]
description = "Character name (must have a MOSS-Image character LoRA); omit to use the character from the references"
name = "character"
required = false
type = "string"

[[args]]
description = "Optional shared random seed"
name = "seed"
required = false
type = "int"
+++
# Outfit From Reference Images

Reproduces the confirmed workflow: visually read the outfit from the reference images, translate it into a detailed text prompt, and generate a photorealistic full-body portrait of a character wearing it on the MOSS-Image preset.

## Resolved Parameters

- **References:** `{{refs}}` — read visually (attachments render inline; for local paths use `image_analyze` if they can't be viewed directly).
- **Character:** `{{character}}` if provided; otherwise infer from the references and confirm with the user before generating.
- **Seed:** if `{{seed}}` is set, pass the same `seed` to the `image_gen` call; otherwise omit it.
- **Output paths:** never pass `output=` unless the user explicitly asked for a specific file path (keep the `.cache/archon/images/` default).

## Step 1 — Extract the Outfit

Read the reference images and record, in detail:

1. **Garments** — each piece, cut, coverage (e.g. "black long-sleeve crop top", "high-waisted brief-style bottoms").
2. **Fabric/print** — colors, patterns, and any legible text/lettering (quote the exact words, e.g. "GLAM", "VIBES").
3. **Accessories/hosiery** — stockings, shoes, jewelry.
4. **Hair** — color and style as shown.
5. **Setting cues** — background elements worth echoing (furniture, lighting, props).

Summarize the extraction to the user in one short paragraph before generating.

## Step 2 — Resolve the Character LoRA

If `{{character}}` is set (or inferred), query knowledge:

```
knowledge(action="query", collection="image_gen", query="<Character> character LoRA")
```

Use the **MOSS-Image** variant (`moss_image/characters/<Character>.safetensors`, trigger `<Character>`). Never stack a Krea2 LoRA on MOSS or vice versa. If no LoRA exists for the character, generate without one and describe the character fully in the prompt instead.

## Step 3 — Generate

Single `image_gen` txt2img call (the confirmed recipe):

```
image_gen(
  action="txt2img",
  preset="moss_image",
  unet_name="moss_image/Dirty-MossV3-CONVROT8.safetensors",
  aspect_ratio="3:4",
  timeout_secs=600,
  seed=<seed if set>,
  loras=[{"name": "moss_image/characters/<Character>.safetensors", "strength": 1.0, "trigger": "<Character>"}],
  prompt="<Character>, a young woman with soft natural features and a calm confident expression, <hair from refs>, wearing <full outfit description from Step 1>. <pose>. <setting echoing refs>. Soft natural daylight, realistic skin texture, photorealistic fashion photography, high detail.",
  negative_prompt="nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
)
```

**Always pass `preset="moss_image"` AND `unet_name` explicitly with MOSS LoRAs** — omitting them silently falls back to the krea2 preset and the job fails with "too many values to unpack (expected 4)".

## Notes

- Do NOT reuse the example scene/outfit from LoRA knowledge entries verbatim — the scene comes from the reference images; vary pose/framing across requests.
- The generation is pure txt2img (no reference conditioning); fidelity depends on how precisely Step 1 describes the outfit. Quote exact lettering words in the prompt.
- For variations, keep the outfit description identical and change only pose/setting/seed.

## Reporting

Report the outfit extraction summary, the image handle (`i#N`), seed, and file path. Offer a variation (new seed, different pose) if the result drifts.
