"""The one sample/merge flow every surface calls (CLI, HTTP, MCP, site worker).

``Runner(sampler).sample(request)`` resolves slider references, combines and
calibrates the rack (``rack.open_rack``), merges first for single-adapter
products, renders one file and returns a ``particle-slider-sample-result-v1``
receipt. ``Runner.merge`` writes an exact union (or the product's native
merge) and returns its receipt.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

from . import merging
from .catalog import resolve_ref
from .contract import SAMPLE_RESULT_SCHEMA, RequestError, SampleRequest
from .rack import item, open_rack

SUFFIX = {"png": ".png", "jpeg": ".jpg", "webp": ".webp", "wav": ".wav", "flac": ".flac",
          "mp3": ".mp3", "mp4": ".mp4", "txt": ".txt", "json": ".json"}


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_output_dir():
    return Path(os.environ.get("PARTICLE_SLIDERS_OUTPUT", Path.cwd() / "particle-slider-outputs"))


class Runner:
    def __init__(self, sampler, *, output_dir=None, client=None):
        self.sampler = sampler
        self.output_dir = Path(output_dir or default_output_dir()).expanduser()
        self.client = client
        self.merges = merging.MergeCache(self.output_dir / "merges")
        self._lock = threading.Lock()  # one native model, one render at a time

    @property
    def model(self):
        return self.sampler.info.model

    def describe(self):
        return self.sampler.info.to_json()

    def resolve(self, refs):
        items = []
        for ref in refs:
            path, digest, label, _ = resolve_ref(ref.ref, model=self.model, client=self.client)
            items.append(item(path, ref.strength, sha256=digest, label=label))
        return items

    def _output(self, request, extension):
        if request.output:
            out = Path(request.output).expanduser()
        else:
            # The request hash names the content; a nonce lets the same request run again.
            stamp = hashlib.sha256(json.dumps(request.to_json(), sort_keys=True).encode()).hexdigest()[:12]
            out = self.output_dir / f"{self.model}-{request.seed}-{stamp}-{uuid.uuid4().hex[:8]}{extension}"
        if os.path.lexists(out):
            raise FileExistsError(f"output already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        return out.absolute()

    def sample(self, request):
        if isinstance(request, dict):
            request = SampleRequest.from_json(request)
        if request.model not in (self.model, *self.sampler.info.aliases):
            raise RequestError(f"this sampler serves {self.model}, not {request.model}")
        fmt = request.options.get("format", self.sampler.info.outputs[0])
        if fmt not in self.sampler.info.outputs:
            raise RequestError(f"{self.model} writes {', '.join(self.sampler.info.outputs)}, not {fmt}")
        items = self.resolve(request.sliders)
        merged = None
        if self.sampler.info.composition == "merge" and len([i for i in items if i.strength]) > 1:
            if "native" not in self.sampler.info.merge_modes:
                raise RequestError(f"{self.model} loads one adapter at a time and has no native merge")
            mode = "native" if "native" in self.sampler.info.merge_modes else "exact"
            merged = self.merges.get_or_merge(
                self.model, items, mode=mode, validate=self.sampler.validate_adapter,
                companions=self.sampler.adapter_companions, provider=self.sampler.merge_provider(),
                calibrate=self.sampler.calibrate and not self.sampler.merge_applies_alpha)
            items = [item(merged.path, 1.0, label="merge")]
        output = self._output(request, SUFFIX.get(fmt, "." + fmt))
        started = time.monotonic()
        # A native merge already carries each leaf's alpha in its weights.
        calibrate = self.sampler.calibrate and merged is None
        with self._lock, open_rack(items, model=self.model, calibrate=calibrate) as rack:
            if self.sampler.info.composition == "merge" and len(rack) > 1:
                raise RequestError(f"{self.model} loads one adapter; merge produced a multi-leaf union")
            extra = self.sampler.render(request, rack, output) or {}
            leaves = [leaf.to_json() for leaf in rack]
        if not output.is_file():
            raise RuntimeError(f"{self.model} sampler did not write {output.name}")
        receipt = {
            "schema": SAMPLE_RESULT_SCHEMA, "model": self.model, "prompt": request.prompt,
            "seed": request.seed, "negative_prompt": request.negative_prompt,
            "options": request.options, "format": fmt, "output": str(output),
            "sha256": _sha256(output),
            "size_bytes": output.stat().st_size, "rack": leaves,
            "merge": merged.receipt if merged else None,
            "elapsed_s": round(time.monotonic() - started, 3), **extra,
        }
        for leaf in receipt["rack"]:
            leaf.pop("path", None)  # receipts name sliders by content, not local paths
        return receipt

    def merge(self, sliders, *, output=None, mode=None, options=None):
        """Merge slider refs; returns the merge receipt (cached when no output is given).

        ``mode`` defaults to the sampler's first declared merge mode.
        """
        from .contract import SliderRef

        mode = mode or self.sampler.info.merge_modes[0]
        refs = [SliderRef.parse(s) for s in sliders]
        if mode not in self.sampler.info.merge_modes:
            raise RequestError(f"{self.model} merges with {', '.join(self.sampler.info.merge_modes)}")
        items = self.resolve(refs)
        kwargs = {"validate": self.sampler.validate_adapter,
                  "calibrate": self.sampler.calibrate and not self.sampler.merge_applies_alpha,
                  "companions": self.sampler.adapter_companions, "provider": self.sampler.merge_provider(),
                  "options": options}
        if output:
            return merging.merge(self.model, items, output, mode=mode, **kwargs)
        return self.merges.get_or_merge(self.model, items, mode=mode, **kwargs).receipt

    def unload(self):
        with self._lock:
            self.sampler.unload()

    def health(self):
        return {**self.sampler.health(), "describe": self.describe()}
