"""Inspect frozen Layer 1 refs and run their available promoted CPU checks in isolation."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE / "layer-pins.json"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def scan():
    rows, rules = [], []
    for branch, commit in json.loads(PINS.read_text()).items():
        for path in git("ls-tree", "-r", "--name-only", commit, "docs/research/ledger").splitlines():
            if not path.endswith(".jsonl"):
                continue
            for line in git("show", commit + ":" + path).splitlines():
                item = json.loads(line)
                if (item["admissibility"] in ("admissible", "admissible_variant") and item["seat"] != "none"
                        and {"all", "video-av"}.intersection(item["applications"])
                        and item["verdict"] != "not_reproduced"):
                    rows.append([branch, item["id"], item["seat"], item["verdict"]])
        for path in git("ls-tree", "-r", "--name-only", commit, "docs/research/synthesis").splitlines():
            if path.endswith(("R6-rules.json", "R7-rules.json")):
                data = json.loads(git("show", commit + ":" + path))
                for rule in data if isinstance(data, list) else data["rules"]:
                    rules.append([branch, rule["id"], rule.get("status", rule.get("verdict"))])
    return {"rows": rows, "rules": rules}


def toys(interpreter):
    """Keep each worker's fixtures on its own import path, independent of the current branch."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, commit in json.loads(PINS.read_text()).items():
            if not name.startswith(("R", "T")):
                continue
            paths = git("ls-tree", "-r", "--name-only", commit, "research/toys/" + name).splitlines()
            if not any("/test_" in p for p in paths):
                continue
            root = Path(tmp) / name
            if name == "T1":
                paths.extend("scripts/" + file for file in ("__init__.py", "check_slider_gate.py",
                                                           "score_render_curve.py", "blindspot_metrics.py"))
            for path in paths:
                dst = root / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(subprocess.check_output(["git", "show", commit + ":" + path]))
            metrics = root / "metrics"
            metrics.mkdir()
            import xml.etree.ElementTree as ET
            junit = root / "junit.xml"
            cmd = [interpreter, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o",
                   "addopts=", "-o", "markers=research: optional research", "--junitxml", str(junit),
                   "research/toys/" + name]
            runner = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=1800,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "RESEARCH_METRICS_DIR": str(metrics),
                                         "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            suite = ET.parse(junit).getroot().find("testsuite")
            checks = {k:int(suite.attrib[k]) for k in ("tests", "failures", "errors", "skipped")}
            values = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(metrics.glob("*.json"))}
            print(json.dumps({"owner": name, "commit": commit, "junit": checks,
                              "metrics_sha256": values, "exit_code": runner.returncode}), flush=True)
            if runner.returncode or checks["skipped"] or not checks["tests"]:
                print(runner.stdout[-1800:], flush=True)
                raise SystemExit(runner.returncode or 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--toy-python")
    args = ap.parse_args()
    if args.toy_python:
        toys(args.toy_python)
    else:
        print(json.dumps(scan(), sort_keys=True))
