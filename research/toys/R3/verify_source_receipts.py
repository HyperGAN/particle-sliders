"""Clean Linux CPU replay of historical R3 receipts for one installed environment.

Run from a clean R3 ledger checkout with all original PR commits fetched. Pass
'head' or 'main' and a new output JSON path. Use each recorded environment.
The parent imports shared libraries once. A fresh fork runs each individual
pytest invocation, including the independent repeated main measurements.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy
import particlegan
import pytest
import torch

import replay_metrics


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def run_test(worktree, receipt, log, xml):
    os.chdir(worktree)
    os.environ["R3_PR"] = str(receipt["pr"])
    with log.open("w") as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        code = pytest.main(["-q", "-s", "-rs", receipt["test_file"], "-p", "no:cacheprovider",
                            f"--junitxml={xml}"], plugins=[replay_metrics])
    sys.exit(int(code))


def compare(worktree, path, receipt, temp):
    log = temp / (path.stem + ".log")
    xml = log.with_suffix(".xml")
    child = multiprocessing.get_context("fork").Process(target=run_test, args=(worktree, receipt, log, xml))
    started = time.monotonic()
    child.start()
    child.join(1800)
    if child.is_alive():
        child.kill()
        child.join()
        raise TimeoutError(path)
    assert child.exitcode == receipt["exit_code"], (path, log.read_text()[-800:])
    counts = ET.parse(xml).getroot().find("testsuite").attrib
    assert {k: int(counts[k]) for k in receipt["junit"]} == receipt["junit"], path
    rows = [s.split("R3_METRICS ", 1)[1] for s in log.read_text().splitlines() if "R3_METRICS " in s]
    actual = json.loads(rows[0]) if rows else {}
    assert len(rows) == int(bool(receipt["metrics"])) and actual == receipt["metrics"], path
    return dict(log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(), exit_code=child.exitcode,
                junit=receipt["junit"], metrics_equal=True, wall_seconds=round(time.monotonic()-started, 3))


def verify(scope):
    root = Path.cwd()
    version = importlib.metadata.version("particlegan")
    receipts = sorted((root / "docs/research/receipts/R3").glob(f"[0-9]*-{scope}*.json"))
    runs = {}
    with tempfile.TemporaryDirectory(prefix="r3-review-") as directory:
        temp = Path(directory)
        tree = temp / "worktree"
        git("worktree", "add", "--quiet", "--detach", str(tree), "HEAD")
        try:
            for path in receipts:
                receipt = json.loads(path.read_text())
                if receipt["env"]["particlegan"] != version:
                    continue
                for library in ("particle-sliders-core", "torch", "numpy", "pytest"):
                    assert importlib.metadata.version(library) == receipt["env"][library], (path, library)
                git("checkout", "--quiet", "--detach", receipt["repo_sha"], cwd=tree)
                target = tree / receipt["test_file"]
                seed_file = subprocess.check_output(["git", "show", f"{receipt['pr_head_sha']}:{receipt['test_file']}"])
                assert hashlib.sha256(seed_file).hexdigest() == receipt["test_file_sha256"]
                if scope == "main":
                    assert not git("ls-files", receipt["test_file"], cwd=tree)
                    target.write_bytes(seed_file)
                else:
                    assert target.read_bytes() == seed_file
                try:
                    if receipt.get("guard_removed"):
                        diff = receipt["notes"].split("\n--- ", 1)[1]
                        subprocess.run(["git", "apply", "-p0", "--"], input="--- " + diff,
                                       text=True, cwd=tree, check=True)
                    attempts = 2 if "repeat" in receipt else 1
                    runs[path.name] = [compare(tree, path, receipt, temp) for _ in range(attempts)]
                    print(path.name, attempts, "verified", flush=True)
                finally:
                    if scope == "main":
                        target.unlink(missing_ok=True)
                    elif receipt.get("guard_removed"):
                        target.write_bytes(seed_file)
        finally:
            git("worktree", "remove", "--force", str(tree))
    assert runs, f"No {scope} receipts for ParticleGAN {version}"
    return dict(scope=scope, python=platform.python_version(), particlegan=version, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("head", "main"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.scope), indent=2) + "\n")

