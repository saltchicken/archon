+++
command = "civitai-grab"
description = "Extract generation data (prompt, LoRAs, settings, tags) from the current Civitai image page and save it to the image_gen knowledge collection."
name = "civitai-grab"
tools = [
    "browser",
    "knowledge",
]
+++
## Civitai Generation Data Grabber

Extract the full generation data from the **current browser page** (a Civitai image post) and save it as a structured note in the `image_gen` knowledge collection.

### Steps

1. **Extract generation data** — Run this JS eval to pull the generation data section:
   ```js
   (() => {
     const text = document.body.innerText;
     const m = text.match(/Generation data[\s\S]*?(?=Discussion|$)/);
     return m ? m[0] : "Not found";
   })()
   ```

2. **Get page metadata** — Run:
   ```js
   (() => {
     return JSON.stringify({ url: window.location.href, title: document.title });
   })()
   ```

3. **Parse the data** into these fields:
   - **Source URL** and **author** (from title)
   - **LoRA(s)** — name, version, file path if identifiable
   - **Prompt** — full text (if truncated with "Show more", click it first via `browser(action: "click", label: "Show more")` then re-extract)
   - **Settings** — CFG, Steps, Sampler, Seed, Engine, Denoise, Scheduler, Comfy Nodes
   - **Tags** — from the page's tag section

4. **Save to knowledge** using:
   ```
   knowledge(action: "add", collection: "image_gen", kind: "note", title: "Civitai Ref: <short descriptive name>", content: "<structured markdown>")
   ```

   Use this content template:
   ```markdown
   ## Civitai Reference: <short description>

   **Source:** <url> (by <author>)

   ### LoRA
   - <name> (<version>) (`<file path if known>`)

   ### Prompt
   <full prompt text>

   ### Settings
   - CFG Scale: <value>
   - Steps: <value>
   - Sampler: <value>
   - Seed: <value>
   - Engine: <value>
   - Denoise: <value>
   - Scheduler: <value>
   - Comfy Nodes: <value>

   ### Tags
   <comma-separated tags>
   ```

5. **Confirm** to the user with the saved title and a one-line summary of what was captured.

### Notes
- If the prompt is truncated ("...Show more"), click "Show more" first, wait briefly, then re-extract.
- If multiple LoRAs are listed, include all of them.
- Derive a short descriptive title from the prompt's subject (e.g. "Stellar Blade Cosplay (Overhead)").
- Do NOT pin the note unless the user explicitly asks.
