"""Loopback-only desk. Explicit opt-in for each model and each cloud request."""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from setu.evaluation.parser import parse_strict

ROOT = Path("demo").resolve()
TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".mjs": "text/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
SLOT = BoundedSemaphore(1)
RUNNERS = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, content, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/models":
            self.reply(200, json.dumps(list(RUNNERS)).encode())
            return
        file = (ROOT / (path.lstrip("/") or "index.html")).resolve()
        if not file.is_relative_to(ROOT) or file.suffix not in TYPES or not file.is_file():
            return self.reply(404, b"{}")
        self.reply(200, file.read_bytes(), TYPES[file.suffix])

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.path != "/extract"
            or self.headers.get("Host") != host
            or self.headers.get("Origin") != "http://" + host
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(403, b"{}")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            text = data["text"].strip()
            runner = RUNNERS[data["model"]]
            if not 3 <= len(text) <= 600:
                raise ValueError
        except (AttributeError, TypeError, KeyError, ValueError):
            return self.reply(400, b"{}")
        if not SLOT.acquire(blocking=False):
            return self.reply(429, b"{}")
        try:
            parsed = parse_strict(runner(text))
        except Exception:
            return self.reply(502, b"{}")
        finally:
            SLOT.release()
        if not parsed.value:
            return self.reply(422, b"{}")
        self.reply(200, parsed.value.canonical_json().encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--gemini", action="store_true")
    parser.add_argument(
        "--vaahan",
        default=None,
        help="Base URL of a local vaahan server (e.g. http://127.0.0.1:7860).",
    )
    args = parser.parse_args()
    if args.vaahan:
        endpoint = args.vaahan.rstrip("/") + "/v1/analyze"

        def vaahan_runner(text: str) -> str:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps({"message": text}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.load(resp)
            return json.dumps(payload["result"], ensure_ascii=False, separators=(",", ":"))

        RUNNERS["qwen"] = vaahan_runner
    elif args.qwen:
        from record_qwen import ADAPTER, REVISION

        from setu.modeling import MODEL_A, MlxSetuModel

        # MLX streams are thread-local. Initialize and generate on the same worker.
        worker = ThreadPoolExecutor(max_workers=1)
        model = worker.submit(MlxSetuModel, MODEL_A, ADAPTER, REVISION).result()

        def local(text):
            return worker.submit(model.predict, "desk", text).result().raw_output

        RUNNERS["qwen"] = local
    if args.gemini:
        from gemini import predict

        if not os.getenv("GEMINI_API_KEY"):
            parser.error("Set GEMINI_API_KEY in the local process")
        RUNNERS["gemini"] = predict
    server = ThreadingHTTPServer(("127.0.0.1", 8766), Handler)
    print("Open http://127.0.0.1:8766", flush=True)
    server.serve_forever()
