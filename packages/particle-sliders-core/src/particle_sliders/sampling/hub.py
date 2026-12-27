"""Lazy set of runners keyed by model, shared by the CLI, HTTP and MCP shells.

``exclusive=True`` (the default) keeps one model resident: opening another
model unloads the previous one first, which is what a single GPU wants.
"""

from __future__ import annotations

import threading

from . import registry
from .contract import RequestError
from .runner import Runner


class Hub:
    def __init__(self, models=None, *, output_dir=None, client=None, exclusive=True):
        self.models = tuple(models) if models else None
        self.output_dir = output_dir
        self.client = client
        self.exclusive = exclusive
        self._runners = {}
        self._lock = threading.Lock()

    def available(self):
        names = registry.available()
        return [m for m in names if self.models is None or m in self.models]

    def runner(self, model):
        if self.models is not None and model not in self.models:
            raise RequestError(f"this server serves {', '.join(self.models)}, not {model}")
        with self._lock:
            runner = self._runners.get(model)
            if runner is None:
                runner = Runner(registry.open_sampler(model), output_dir=self.output_dir,
                                client=self.client)
                self._runners[model] = runner
            if self.exclusive:
                for other, resident in self._runners.items():
                    if other != model:
                        resident.unload()
            return runner

    def describe(self, model=None):
        if model:
            return self.runner(model).describe()
        out = []
        for name in self.available():
            try:
                out.append(self.runner(name).describe() if name in self._runners
                           else registry.open_sampler(name).info.to_json())
            except Exception as exc:  # a broken product must not hide the others
                out.append({"model": name, "error": f"{type(exc).__name__}: {exc}"})
        return out

    def sample(self, request):
        model = request.get("model") if isinstance(request, dict) else request.model
        return self.runner(model).sample(request)

    def merge(self, model, sliders, **kwargs):
        return self.runner(model).merge(sliders, **kwargs)

    def unload(self, model=None):
        for name, runner in list(self._runners.items()):
            if model in (None, name):
                runner.unload()
        return {"unloaded": model or "all"}
