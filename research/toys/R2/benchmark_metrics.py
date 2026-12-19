"""Optional per-seed reports for the explicitly collected R2 benchmark suite."""

import json
import os
from pathlib import Path


def record(identifier, rows):
    text = json.dumps(rows, sort_keys=True, allow_nan=False)
    print(identifier, text)
    directory = os.environ.get("RESEARCH_METRICS_DIR")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{identifier}.json").write_text(text + "\n")
