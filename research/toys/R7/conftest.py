"""Run each paired experiment inside a deterministic CPU RNG context."""

import json
import os
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def bounded_cpu():
    original = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(original)


@pytest.fixture
def report():
    def write(ledger_id, per_seed):
        payload = json.dumps(per_seed, indent=2, sort_keys=True, allow_nan=False) + "\n"
        print(ledger_id, payload)
        if directory := os.getenv("RESEARCH_METRICS_DIR"):
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / f"{ledger_id}.json").write_text(payload)

    return write
