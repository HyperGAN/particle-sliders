"""Fetch sliders from sliders.ntcai.xyz by id, verified and cached, for any model.

Lifted from the site's ComfyUI plugin client so every surface (CLI, HTTP,
MCP, ComfyUI, the site's own workers) resolves a slider the same way. Stdlib
only. The platform bearer token is sent only to the platform, never to the
signed storage redirect.

Slider references accepted by :func:`resolve_ref`:

* a local file path (``./smile.safetensors``)
* ``sha256:<hex>`` for a file already in the cache
* a platform slider id (``sl_…`` or the bare 32-hex / UUID form),
  optionally ``@<artifact_id>``
"""

from __future__ import annotations

import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .contract import RequestError

DEFAULT_URL = "https://sliders.ntcai.xyz"
MAX_JSON = 4 * 1024 * 1024
MAX_WEIGHTS = 8 * 1024 * 1024 * 1024
USER_AGENT = "particle-slider-sampler/1"
_LOCK = threading.RLock()


class CatalogError(RequestError):
    pass


def normalize_slider_id(value):
    trimmed = (value or "").strip()
    raw = trimmed[3:] if trimmed[:3].lower() == "sl_" else trimmed
    if len(raw) == 36 and [raw[i] for i in (8, 13, 18, 23)] == ["-"] * 4:
        raw = raw.replace("-", "")
    if len(raw) == 32 and all(c in "0123456789abcdefABCDEF" for c in raw):
        return "sl_" + raw.lower()
    return None


def checked_url(value):
    p = urlsplit(value)
    if (p.username or p.password or p.query or p.fragment or not p.hostname
            or p.scheme not in ("http", "https")
            or (p.scheme == "http" and p.hostname not in ("localhost", "127.0.0.1", "::1"))):
        raise CatalogError("Use HTTPS, or HTTP on localhost, without URL credentials or a query")
    return value.rstrip("/")


def config_path():
    return Path(os.environ.get("PARTICLE_SLIDERS_CONFIG",
                               Path.home() / ".config/particle-sliders/credentials.json"))


def cache_root():
    return Path(os.environ.get("PARTICLE_SLIDERS_CACHE", Path.home() / ".cache/particle-sliders"))


def atomic_write(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(pending, path)
    finally:
        Path(pending).unlink(missing_ok=True)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    """Platform catalog client. ``token`` may be None for public listings."""

    def __init__(self, server=DEFAULT_URL, token=None, cache_dir=None):
        self.server = checked_url(server)
        self.token = token
        namespace = hashlib.sha256((self.server + "\0" + (token or "")).encode()).hexdigest()
        self.cache = Path(cache_dir or cache_root()) / "core" / namespace
        self.blobs = Path(cache_dir or cache_root()) / "core" / "sha256"
        self._opener = build_opener(_NoRedirect())

    @classmethod
    def from_environment(cls, required=True):
        server = os.environ.get("PARTICLE_SLIDERS_URL", DEFAULT_URL)
        token = os.environ.get("PARTICLE_SLIDERS_TOKEN")
        if not token and config_path().is_file():
            try:
                saved = json.loads(config_path().read_text())
                if checked_url(saved["server"]) == checked_url(server):
                    token = saved["token"]
            except (OSError, ValueError, KeyError) as exc:
                raise CatalogError("Cannot read saved particle slider credentials") from exc
        if required and not token:
            raise CatalogError("Set PARTICLE_SLIDERS_TOKEN (a sldr_ API token from your account page)")
        return cls(server, token)

    def _open(self, url, authenticated=True):
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if authenticated and self.token:
            headers["Authorization"] = "Bearer " + self.token
        return self._opener.open(Request(url, headers=headers), timeout=120)

    def json(self, path):
        if not path.startswith("/api/v2/") or path.startswith("//"):
            raise CatalogError("Invalid platform API path")
        try:
            with self._open(self.server + path) as response:
                raw = response.read(MAX_JSON + 1)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            messages = {401: "Slider token expired or revoked", 403: "Slider access denied (membership?)",
                        404: "Slider or artifact not found", 429: "Platform rate limit; retry shortly"}
            raise CatalogError(messages.get(code, f"Platform returned HTTP {code}")) from None
        except (URLError, TimeoutError, OSError, HTTPException) as exc:
            raise CatalogError("Cannot reach the slider platform") from exc
        if len(raw) > MAX_JSON:
            raise CatalogError("Platform response exceeded the metadata limit")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise CatalogError("Platform returned invalid JSON") from exc

    def catalog(self, model=None):
        """All sliders visible to this token, optionally for one base model."""
        sliders = self.json("/api/v2/comfyui/sliders")["sliders"]
        if model:
            sliders = [s for s in sliders if s.get("base_model") == model]
        return sliders

    def manifest(self, slider_id, artifact_id="", model=None):
        path = "/api/v2/comfyui/sliders/" + quote(slider_id, safe="")
        if artifact_id:
            path += "?" + urlencode({"artifact": artifact_id})
        value = self.json(path)
        if value.get("schema_version") != 1:
            raise CatalogError("Unsupported slider manifest version")
        if model and value.get("base_model") and value["base_model"] != model:
            raise CatalogError(f"slider {slider_id} is for {value['base_model']}, not {model}")
        return value

    def _download(self, path, target):
        if not path.startswith("/api/v2/comfyui/sliders/") or urlsplit(path).netloc:
            raise CatalogError("Invalid artifact download path")
        url, authenticated = self.server + path, True
        for _ in range(6):
            try:
                response = self._open(url, authenticated=authenticated)
                break
            except HTTPError as exc:
                if exc.code not in (301, 302, 303, 307, 308):
                    exc.close()
                    raise CatalogError(f"Artifact download failed (HTTP {exc.code})") from None
                location = exc.headers.get("Location")
                exc.close()
                if not location:
                    raise CatalogError("Storage redirect is missing its location")
                destination = urlsplit(urljoin(url, location))
                if destination.fragment or (urlsplit(url).scheme == "https" and destination.scheme != "https"):
                    raise CatalogError("Unsafe storage redirect")
                base = checked_url(urlunsplit(destination._replace(query="", fragment="")))
                url = base + ("?" + destination.query if destination.query else "")
                authenticated = False  # storage gets its signed URL, never the platform token
        else:
            raise CatalogError("Too many storage redirects")
        digest, size = hashlib.sha256(), 0
        with response, target.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_WEIGHTS:
                    raise CatalogError("Adapter exceeds the download limit")
                digest.update(chunk)
                out.write(chunk)
            expected = response.headers.get("Content-Length")
            if expected is not None and size != int(expected):
                raise CatalogError("Incomplete adapter download")
            out.flush()
            os.fsync(out.fileno())
        return digest.hexdigest(), size

    def fetch(self, slider_id, artifact_id="", model=None):
        """Return ``(manifest, local_path)``, downloading and verifying once."""
        manifest = self.manifest(slider_id, artifact_id, model)
        expected = manifest.get("sha256") or (manifest.get("particle_manifest") or {}).get("adapter_sha256")
        with _LOCK:
            if expected:
                cached = self.blobs / f"{expected}.safetensors"
                if cached.is_file() and file_sha256(cached) == expected:
                    self._sidecar(cached, manifest)
                    return manifest, cached
            self.blobs.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd, pending = tempfile.mkstemp(prefix=".weights-", dir=self.blobs)
            os.close(fd)
            try:
                digest, size = self._download(manifest["download_path"], Path(pending))
                if expected and digest != expected:
                    raise CatalogError("Adapter checksum mismatch")
                if manifest.get("size_bytes") is not None and size != manifest["size_bytes"]:
                    raise CatalogError("Adapter size mismatch")
                target = self.blobs / f"{digest}.safetensors"
                os.replace(pending, target)
            finally:
                Path(pending).unlink(missing_ok=True)
            self._sidecar(target, manifest)
            return manifest, target

    def _sidecar(self, weights, manifest):
        record = {"manifest": manifest, "updated_at_ns": time.time_ns()}
        atomic_write(weights.with_suffix(".json"), json.dumps(record, sort_keys=True).encode())
        particle = manifest.get("particle_manifest")
        if particle:  # MOSS-style portable bundles load from a sibling slider.json
            atomic_write(weights.parent / f"{weights.stem}.slider.json",
                         json.dumps(particle, allow_nan=False).encode())

    def find_cached(self, sha256):
        path = self.blobs / f"{sha256}.safetensors"
        if path.is_file() and file_sha256(path) == sha256:
            return path
        return None


def resolve_ref(ref, *, model=None, client=None):
    """Turn a slider reference into ``(local_path, expected_sha256, label, info)``."""
    text = str(ref).strip()
    if not text:
        raise RequestError("empty slider reference")
    local = Path(text).expanduser()
    if local.is_file():
        return local.resolve(), None, local.stem, {}
    if text.startswith("sha256:"):
        digest = text[7:].lower()
        client = client or Client.from_environment(required=False)
        path = client.find_cached(digest)
        if path is None:
            raise RequestError(f"no cached slider with sha256 {digest[:12]}…; fetch it by id first")
        return path, digest, digest[:12], {}
    slider, _, artifact = text.partition("@")
    slider_id = normalize_slider_id(slider) or (slider if slider.startswith(("sl_", "mg_")) else None)
    if slider_id is None:
        raise RequestError(f"{text!r} is not a file, a sha256: reference or a platform slider id")
    client = client or Client.from_environment()
    manifest, path = client.fetch(slider_id, artifact, model)
    label = manifest.get("name") or slider_id
    info = {k: manifest.get(k) for k in ("slider_id", "artifact_id", "base_model", "format",
                                         "default_strength", "recommended_min", "recommended_max")}
    return path, manifest.get("sha256"), label, info
