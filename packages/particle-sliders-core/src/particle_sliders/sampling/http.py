"""Stdlib JSON-over-HTTP shell (generalized from ace-music-sampler's service.py).

Routes (all JSON):

* ``GET  /health``                 – status of every resident model
* ``GET  /samplers``               – describe every installed sampler
* ``GET  /samplers/<model>``       – describe one
* ``POST /sample``                 – ``particle-slider-sample-v1`` body → receipt
* ``POST /merge``                  – ``{model, sliders, mode?, output?}`` → receipt
* ``POST /unload``                 – ``{model?}``
* ``GET  /outputs/<file>``         – a file this server wrote

Binds to 127.0.0.1 by default. There is no authentication: put it behind your
own proxy before exposing it.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .contract import RequestError

MAX_BODY = 1024 * 1024


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        server_version = "particle-slider-sampler/1"

        def log_message(self, fmt, *args):  # keep agent stdout clean
            pass

        def _send(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                raise RequestError("request body too large")
            raw = self.rfile.read(size) if size else b"{}"
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise RequestError("request body must be a JSON object")
            return value

        def _guard(self, fn):
            try:
                self._send(200, fn())
            except (RequestError, FileExistsError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - report, keep serving
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/health":
                return self._guard(lambda: {"status": "ok", "models": hub.available()})
            if path == "/samplers":
                return self._guard(lambda: {"samplers": hub.describe()})
            if path.startswith("/samplers/"):
                return self._guard(lambda: hub.describe(unquote(path[len("/samplers/"):])))
            if path.startswith("/outputs/"):
                return self._file(unquote(path[len("/outputs/"):]))
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path == "/sample":
                return self._guard(lambda: self._sample(self._body()))
            if path == "/merge":
                def merge():
                    body = self._body()
                    return hub.merge(body["model"], body["sliders"], mode=body.get("mode", "exact"),
                                     options=body.get("options"))
                return self._guard(merge)
            if path == "/unload":
                return self._guard(lambda: hub.unload(self._body().get("model")))
            self._send(404, {"error": "not found"})

        def _sample(self, body):
            body.pop("output", None)  # callers do not choose server paths
            receipt = hub.sample(body)
            receipt["url"] = "/outputs/" + Path(receipt["output"]).name
            return receipt

        def _file(self, name):
            root = Path(hub.output_dir or ".").resolve()
            candidate = (root / name).resolve()
            if candidate.parent != root or not candidate.is_file():
                return self._send(404, {"error": "not found"})
            data = candidate.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(candidate.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def serve(hub, host="127.0.0.1", port=8919):
    server = ThreadingHTTPServer((host, port), make_handler(hub))
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return server
