"""Replay the recorded source comparisons into isolated detached worktrees.

Run from the R5 ledger checkout. Provide two private Python environments with
the versions in the original receipts. The exact PR commits must be available
in the local object store. Results and unabridged logs go to a fresh directory.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time
from xml.etree import ElementTree


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def widen(source):
    text, replacements = re.subn(r"(for seed in |SEEDS = )\(0, 1, 2\)",
                                 r"\g<1>(0, 1, 2, 3, 4)", source)
    if not replacements:
        raise ValueError("Could not find the original three-seed declaration")
    return text


def compare(repo, checkout, python, output, entry, tag):
    label = f"{entry['pr']}-{tag}"
    original = json.loads((repo / f"docs/research/receipts/R5/{label}.json").read_text())
    text = subprocess.check_output(["git", "show", f"{entry['head_sha']}:{original['test_file']}"],
                                   cwd=repo).decode()
    if tag == "main-5seed":
        text = widen(text)
    if tag == "main-seed4":
        text = text.replace("for seed in (0, 1, 2):", "for seed in (4,):")
    if sha256(text.encode()).hexdigest() != original["source_sha256"]:
        raise ValueError(f"{label}: source differs from the original run")
    subprocess.run(["git", "checkout", "-q", "--detach", original["repo_sha"]],
                   cwd=checkout, check=True)
    test = checkout / original["test_file"]
    if tag == "head":
        if test.read_text() != text:
            raise ValueError("Head checkout contains different test source")
    else:
        if test.exists():
            raise ValueError(f"Would replace an existing test: {test}")
        test.write_text(text)
    xml = output / (label + ".xml")
    log = output / (label + ".log")
    env = os.environ | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                            PYTHONHASHSEED="0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                            PYTHONDONTWRITEBYTECODE="1", R5_PR=str(entry["pr"]),
                            PYTHONPATH=str(repo / "research/toys/R5"))
    argv = ["nice", "-n", "10", "timeout", "1800", str(python), "-m", "pytest",
            "-q", "-s", "-p", "capture_metrics", "-p", "no:cacheprovider",
            original["test_file"], "--junitxml=" + str(xml)]
    started = time.monotonic()
    try:
        with log.open("wb") as stream:
            proc = subprocess.run(argv, cwd=checkout, env=env, stdout=stream, stderr=stream)
    finally:
        if tag != "head":
            test.unlink()
    stdout = log.read_bytes()
    measurements = [json.loads(match[1]) for match in
                    re.finditer(rb"^[.FEsxXP]*R5-METRIC (\{.*\})$", stdout, flags=re.MULTILINE)]
    suite = ElementTree.parse(xml).find(".//testsuite")
    counts = {k: int(suite.attrib[k]) for k in ("tests", "errors", "failures", "skipped")}
    same = (proc.returncode == original["exit_code"] and counts == original["junit"]
            and measurements == original["metrics"])
    result = dict(label=label, same=same, junit=counts, exit_code=proc.returncode,
                  seconds=round(time.monotonic() - started, 2), repo_sha=original["repo_sha"],
                  source_sha256=original["source_sha256"], log_sha256=sha256(stdout).hexdigest(),
                  metrics_sha256=sha256(json.dumps(measurements, sort_keys=True).encode()).hexdigest())
    (output / (label + ".json")).write_text(json.dumps(result, sort_keys=True) + "\n")
    print(label, "identical" if same else "DIFFERS", flush=True)
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-python", required=True, type=Path)
    parser.add_argument("--main-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pr", type=int, action="append", help="Limit to specified PRs")
    args = parser.parse_args()
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Start from a clean ledger checkout")
    output = args.output.resolve()
    output.mkdir(exist_ok=False, parents=True)
    entries = [json.loads(line) for line in (repo / "docs/research/ledger/R5.jsonl").read_text().splitlines()]
    passed = True
    for side, python in (("head", args.head_python), ("main", args.main_python)):
        checkout = output / side
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(checkout), "HEAD"],
                       cwd=repo, check=True)
        try:
            for entry in entries:
                if args.pr and entry["pr"] not in args.pr:
                    continue
                if reference := entry.get("external_replay"):
                    # Reassigned PRs retain the receiving owner's exact receipt bytes.
                    # Their main receipts also bind a second independent execution.
                    for path in entry["reproduced"]["receipts"].values():
                        mirror = repo / path
                        src = f"docs/research/receipts/{reference['workstream']}/{mirror.name}"
                        blob = subprocess.check_output(["git", "show", f"{reference['commit']}:{src}"], cwd=repo)
                        if mirror.read_bytes() != blob:
                            raise ValueError(f"Receiving owner's receipt differs: {mirror.name}")
                    continue
                for tag in ("head", "main", "main-repeat", "main-5seed", "main-seed4"):
                    if tag.split("-")[0] != side or tag.replace("-", "_") not in entry["reproduced"]["receipts"]:
                        continue
                    passed &= compare(repo, checkout, python.absolute(),
                                      output, entry, tag)
        finally:
            subprocess.run(["git", "worktree", "remove", str(checkout)], cwd=repo, check=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
