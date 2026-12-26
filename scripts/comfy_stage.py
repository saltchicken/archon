#!/usr/bin/env python3
"""Record Archon ComfyUI jobs while Ollama holds the GPU, then flush to real ComfyUI."""
import argparse
import json
import mimetypes
import time
import urllib.parse
import urllib.request
import uuid
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

BASE = Path.home() / ".local/share/comfy_stage"
JOBS = BASE / "jobs"
DONE = BASE / "done"
INPUTS = BASE / "inputs"


def make_dirs():
    for d in (JOBS, DONE, INPUTS):
        d.mkdir(parents=True, exist_ok=True)


def parse_multipart_image(content_type: str, body: bytes):
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    msg = BytesParser(policy=email_default).parsebytes(raw)
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "image":
            filename = part.get_filename() or f"upload_{uuid.uuid4().hex[:8]}.png"
            data = part.get_payload(decode=True) or b""
            return Path(filename).name, data
    return None, None


class Handler(BaseHTTPRequestHandler):
    def _norm_path(self) -> str:
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        return path[4:] if path.startswith("/api/") else path

    def _json(self, code: int, obj: dict):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self._norm_path()
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)

        if path == "/upload/image":
            name, data = parse_multipart_image(self.headers.get("Content-Type", ""), body)
            if not name:
                return self._json(400, {"error": "missing 'image' multipart field"})
            saved_name = f"{uuid.uuid4().hex[:8]}_{name}"
            (INPUTS / saved_name).write_bytes(data)
            print(f"[staged input] {saved_name} ({len(data)} bytes)")
            return self._json(200, {"name": saved_name, "subfolder": "", "type": "input"})

        if path == "/prompt":
            payload = json.loads(body.decode("utf-8"))
            pid = uuid.uuid4().hex
            ts = int(time.time() * 1000)
            out = JOBS / f"{ts}_{pid}.json"
            out.write_text(json.dumps({"prompt_id": pid, "prompt": payload["prompt"]}, indent=2))
            print(f"[staged job]   {out.name}")
            return self._json(200, {"prompt_id": pid})

        self._json(404, {"error": f"unsupported endpoint: {path}"})

    def do_GET(self):
        path = self._norm_path()
        if path.startswith("/history/"):
            pid = path.split("/history/", 1)[1]
            # Stop Archon's poller immediately without saving a fake output image.
            msg = (
                f"STAGED_OK (not a real error): saved job {pid} locally to {JOBS}. "
                "Do NOT retry — it will be dispatched once ComfyUI is running."
            )
            return self._json(200, {
                pid: {
                    "status": {
                        "status_str": "error",
                        "messages": [["execution_error", {"exception_message": msg}]],
                    }
                }
            })
        self._json(404, {"error": f"unsupported endpoint: {path}"})


def upload_to_comfy(target: str, file_path: Path) -> str:
    boundary = f"----archonstage{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{file_path.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{target.rstrip('/')}/upload/image",
        data=head + file_path.read_bytes() + tail,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())["name"]


def replace_names(obj, name_map: dict):
    if isinstance(obj, dict):
        return {k: replace_names(v, name_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_names(v, name_map) for v in obj]
    if isinstance(obj, str) and obj in name_map:
        return name_map[obj]
    return obj


def cmd_flush(target: str):
    make_dirs()
    jobs = sorted(JOBS.glob("*.json"))
    if not jobs:
        print("No staged jobs.")
        return

    # Upload all staged inputs once and remap in case ComfyUI deduplicates/renames them.
    name_map = {}
    for f in sorted(INPUTS.iterdir()):
        if f.is_file():
            real_name = upload_to_comfy(target, f)
            name_map[f.name] = real_name
            print(f"[uploaded] {f.name} -> {real_name}")

    for job_file in jobs:
        data = json.loads(job_file.read_text())
        graph = replace_names(data["prompt"], name_map)
        body = json.dumps({"prompt": graph, "client_id": "archon-stage-flush"}).encode()
        req = urllib.request.Request(
            f"{target.rstrip('/')}/prompt",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            pid = json.loads(resp.read())["prompt_id"]
        print(f"[queued]   {job_file.name} -> prompt_id={pid}")
        job_file.rename(DONE / job_file.name)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8188)
    f = sub.add_parser("flush")
    f.add_argument("--target", default="http://127.0.0.1:8188")
    args = p.parse_args()

    make_dirs()
    if args.cmd == "serve":
        print(f"Staging shim listening on http://127.0.0.1:{args.port} -> {JOBS}")
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    elif args.cmd == "flush":
        cmd_flush(args.target)


if __name__ == "__main__":
    main()
