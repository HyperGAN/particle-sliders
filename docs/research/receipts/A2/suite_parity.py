"""Compare A2's test inputs with the coordinator's exact clean-main run."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    baseline = Path(sys.argv[1])
    receipt = json.loads((baseline / "receipt.json").read_text())
    main = "d15f2aeea85d0f5f3c2d63043b98b4271feacf74"
    assert receipt["checkout"] == main and receipt["exit_code"] == 0
    assert receipt["junit"] == {"tests": 1048, "failures": 0, "errors": 0, "skipped": 61}
    relevant = ["packages", "tests", "scripts", "pytest.ini", "pyproject.toml", "setup.cfg", "conftest.py"]
    assert not git("diff", "--name-only", main, "HEAD", "--", *relevant)
    print(json.dumps({"main": main, "packages_tree": git("rev-parse", "HEAD:packages"),
                      "junit": receipt["junit"], "runner": receipt["executable"],
                      "junit_sha256": digest(baseline / "junit.xml"),
                      "suite_log_sha256": digest(baseline / "pytest.log"),
                      "nonpassing_json_sha256": digest(baseline / "nonpassing.json"),
                      "baseline_receipt_sha256": digest(baseline / "receipt.json"),
                      "mode": "Reused clean-main suite over identical package, script and test inputs."},
                     sort_keys=True))
