"""Probe older registered merge plugins inside their own interpreter (stdlib only)."""

from collections import Counter
from importlib.metadata import entry_points
import json
import os
import sys


def main():
    # Some model libraries print from native extensions while importing. Keep stdout JSON-only.
    output = os.dup(1)
    os.dup2(2, 1)
    entries = sorted(
        entry_points(group="particle_sliders.merge_backends"), key=lambda ep: (ep.name, ep.value)
    )
    counts = Counter(ep.name for ep in entries)
    checked, ready, unavailable = {}, [], []
    for ep in entries:
        record = {"model": ep.name, "provider": ep.value}
        if counts[ep.name] != 1:
            unavailable.append({**record, "reason": "multiple providers registered for this model"})
            continue
        if ep.value not in checked:
            try:
                if not callable(ep.load()):
                    raise TypeError("registered merge provider must be callable")
                checked[ep.value] = None
            except Exception as exc:
                checked[ep.value] = f"{type(exc).__name__}: {exc}"
        if checked[ep.value] is None:
            ready.append(record)
        else:
            unavailable.append({**record, "reason": checked[ep.value]})
    with os.fdopen(output, "w") as sink:
        json.dump(
            {
                "schema": "particle-slider-merge-providers-v1",
                "probe": "callable_import",
                "providers": ready,
                "unavailable": unavailable,
            },
            sink,
        )


if __name__ == "__main__":
    main()
