+++
command = "comfy"
description = "Fetch the most recent ComfyUI run from the local history API."
name = "comfy-last"
tools = ["curl"]
+++
# ComfyUI — Last Run

Fetch and summarise the most recent workflow execution from the local ComfyUI instance.

## Instructions

1. Use the `curl` tool to request:
   ```
   GET http://127.0.0.1:8188/history?max_items=1
   ```
   (method: GET, url: `http://127.0.0.1:8188/history?max_items=1`)

2. Parse the JSON response. The top-level object is keyed by prompt-id; each entry contains:
   - `prompt` — the workflow definition (nodes, links, etc.)
   - `outputs` — per-node output metadata (filenames, formats, seeds)
   - `status` — success / error info

3. Present a concise summary:
   - **Prompt ID** and **timestamp** (if present).
   - **Status**: succeeded or failed (include error message if any).
   - **Outputs**: list each output node's filename(s), format, and seed.
   - If the response is empty (`{}`), tell the user no runs have been recorded yet.

4. If the request fails (connection refused, non-200 status), report that ComfyUI does not appear to be running on `127.0.0.1:8188` and suggest checking that it is started.
