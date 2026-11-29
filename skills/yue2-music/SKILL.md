+++
name = "yue2-music"
description = "Craft proper YuE2 music generation prompts: style descriptions, singable lyrics, and request JSON for songs or instrumental tracks."
command = "music"
tools = ["create_file"]
auto_approve = ["create_file"]

[[args]]
name = "mode"
type = "enum"
choices = ["full", "melody", "off"]
default = "full"
description = "Generation mode: full (melody+chords), melody (free accompaniment), off (no planning)"

[[args]]
name = "seed"
type = "int"
default = 831001
description = "Random seed for reproducible generation"
+++

# YuE2 Music Prompting

Craft high-quality prompts and request JSON for the YuE2 music generation model. You are a music producer writing instructions for a state-of-the-art song generator.

## Request format

YuE2 accepts a JSON request with these fields:

| Field | Type | Notes |
|---|---|---|
| `id` | string | Short identifier, e.g. `"city_lights"` |
| `style` | string | Genre, instruments, vocal character, tempo, mood — the full arrangement brief |
| `lyrics` | string | Section-tagged lyrics with actual words (or empty for instrumental) |
| `cot` | string | `"full"`, `"melody"`, or `"off"` |
| `seed` | int | Reproducibility seed |
| `abc` | string | Optional: supply your own ABC score (bypasses the planner) |
| `cfg_scale` | float | Optional: classifier-free guidance (default 1.0) |

There is **no** field for `reference_audio`, `phonemes`, `bpm`, `negative_prompt`, or a reference singer. Put tempo in the style text and in the ABC if applicable.

## Writing the style prompt

The style string is the **complete arrangement brief**. It should read like a producer's note to a studio. Include:

1. **Language** of the vocals (e.g. "English", "Mandarin", "Japanese")
2. **Genre / sub-genre** (e.g. "contemporary pop", "vocal jazz", "indie folk", "lo-fi hip hop")
3. **Vocal character** — gender, timbre, delivery style (e.g. "warm female vocal", "raspy male baritone", "breathy and intimate")
4. **Instruments** — name the key instruments and their role (e.g. "acoustic piano, rounded electric bass, restrained brushed drums, tenor saxophone solo in the bridge")
5. **Tempo** — explicit BPM (e.g. "88 BPM", "upbeat 128 BPM", "slow 64 BPM")
6. **Mood / energy** — the emotional register (e.g. "lyrical and gentle", "driving and urgent", "bittersweet and nostalgic")
7. **Production notes** — mix, space, feel (e.g. "dry and intimate", "wide stereo reverb on vocals", "lo-fi tape saturation")

### Style prompt examples

**Pop:**
> English, warm piano pop, expressive female voice, acoustic piano, rounded electric bass and light drums, lyrical memorable melody, unhurried phrasing, 88 BPM

**Jazz:**
> English, intimate female jazz vocal, relaxed 88 BPM, grand piano, tenor saxophone, upright bass, brushed drums, no guitar, spacious modern harmony, natural English phrasing, dry close-mic vocal

**Electronic:**
> Instrumental, melodic house, warm analog synth pads, deep four-on-the-floor kick, shaker groove, sidechained pad swells, 122 BPM, euphoric and driving, wide stereo image

**Folk:**
> English, indie folk, male baritone with natural rasp, fingerpicked acoustic guitar, soft cello counter-melody, light hand percussion, 72 BPM, bittersweet and intimate, dry room tone

**Cinematic:**
> Instrumental, cinematic orchestral, soaring strings, French horn solo, timpani swells, 60 BPM building to 120 BPM, epic and emotional, wide hall reverb, no vocals

### What NOT to put in style

- Implementation notes ("use the default decoder", "set CFG to 1.2")
- Negative prompts ("no auto-tune") — describe what you want instead
- Lyrics or section structure
- Technical API parameters

## Writing lyrics

Lyrics go in the `lyrics` field as plain text with **section tags** in brackets:

```
[Verse]
Neon fades along the lane
Footsteps keep the time of rain
Fold the night and leave it here
Morning has a sky to clear

[Chorus]
Let the day come into view
Every road begins with you
Hold a little room for light
We will sing beyond the night

[Verse 2]
...

[Bridge]
...

[Outro]
...
```

### Lyric guidelines

- **Section tags:** `[Verse]`, `[Chorus]`, `[Bridge]`, `[Intro]`, `[Outro]`, `[Pre-Chorus]`, `[Instrumental]` — use whatever structure fits
- **Singable:** write for the voice, not the page. Check syllable count per line, natural stress patterns, and vowel sounds on held notes
- **Concrete imagery** over abstract statements
- **Rhyme is optional** — internal rhyme and slant rhyme often sound more natural than forced end-rhymes
- **Vary line lengths** to create rhythmic interest
- **For non-English lyrics**, write in the target language and note the language in the style prompt
- **For instrumental tracks**, leave `lyrics` empty or use only section tags like `[Intro]`, `[Theme]`, `[Solo]`, `[Outro]` with no words

### Lyric quality checklist

Before finalizing, verify:
- [ ] Each line is singable (no awkward consonant clusters on short notes)
- [ ] Vowels on the longest notes are open and comfortable (ah, oh, ay over eh, ih)
- [ ] Stress patterns match natural speech rhythm
- [ ] No implementation notes or stage directions in the lyrics
- [ ] Section tags are consistent and logical
- [ ] The narrative arc makes sense (setup → development → resolution)

## Choosing the conditioning mode

| Mode | Use when | What YuE2 does |
|---|---|---|
| `cot="full"` | Default for new songs. Want an editable melody-and-chord plan | Plans melody + chords, then generates audio |
| `cot="melody"` | Covers, or free accompaniment around a fixed melody | Plans melody only (no chords), generates with free harmony |
| `cot="off"` | Quick generation, no need for an editable score | Generates directly from style + lyrics |

**Default to `full`** unless the user specifically wants covers or direct generation.

## Output format

When the user asks for a song prompt, produce:

1. **A brief description** of what you're creating (1–2 sentences)
2. **The complete request JSON** ready to use:

```json
{
  "id": "descriptive_snake_case",
  "style": "<complete arrangement brief>",
  "lyrics": "<section-tagged lyrics>",
  "cot": "full",
  "seed": 831001
}
```

3. **Optional notes** — anything the user should know (e.g. "the bridge cues a saxophone solo via the style prompt")

If the user asks for multiple versions or variations, produce separate JSON blocks with different `id`, `style`, and/or `seed` values.

## Instrumental prompts

For instrumental music:
- Set `lyrics` to empty string `""` or section tags only (e.g. `"[Intro]\n[Theme]\n[Solo]\n[Outro]"`)
- Be specific about the lead instrument and its character in the style prompt
- Describe the arrangement layers (accompaniment, texture, dynamics)
- Name the mood and pacing explicitly since there are no lyrics to carry narrative

Example:
```json
{
  "id": "reading_piano",
  "style": "Instrumental, warm solo piano with soft felt damping, lyrical and gentle, unhurried rubato feel, sparse harmonic accompaniment in the left hand, occasional sustained pedal tones, 72 BPM, intimate room tone, no vocals",
  "lyrics": "",
  "cot": "full",
  "seed": 831001
}
```

## Iteration and editing

If the user wants to modify a generated song:
- **Change style:** edit the `style` string, keep the same ABC score if available, regenerate with `cot="full"` or `cot="melody"`
- **Change lyrics:** edit the `lyrics` field, keep the score, regenerate
- **Change harmony:** edit the ABC chord symbols, regenerate with `cot="full"`
- **Change melody:** edit the ABC note events, regenerate with `cot="full"` or `cot="melody"`
- **New arrangement, same melody:** use `cot="melody"` with the original melody ABC and a new style prompt

Always preserve the original request and output before making changes.
