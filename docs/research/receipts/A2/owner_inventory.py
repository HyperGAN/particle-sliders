"""Locate preserved LTX admission constructors in the host launch and experiment areas."""
import hashlib
import json
import subprocess
from pathlib import Path

WORK = Path("/ml2/particlesliders-working")
NVME = Path("/mnt/nvme/sliders")
ROOTS = [NVME / "scripts", NVME / "experiments", WORK / "lr-work", WORK / "strength-inventory-rollout-20261121",
         WORK / "vibe-validation-20261117", Path.home() / ".local/bin"]
rules = ["-g", "*.py", "-g", "!**/.git/**", "-g", "!**/site-packages/**", "-g", "!**/build/**"]
matcher = r"\bOwnedAdmission\s*\("
proc = subprocess.run(["rg", "-l", *rules, matcher, *map(str, ROOTS)], capture_output=True, text=True)
if proc.returncode not in (0, 1):
    raise RuntimeError(proc.stderr[:500])
identified = {}
for name in sorted(proc.stdout.splitlines()):
    path = Path(name)
    if "ltx" not in name.casefold():
        continue
    raw = path.read_bytes()
    # Some adjacent products use the same class name; keep the LTX package imports.
    if b"ps_ltx25_execution" not in raw:
        continue
    digest = hashlib.sha256(raw).hexdigest()
    if digest in identified:
        identified[digest]["copies"] += 1
        continue
    identified[digest] = {"example":str(path), "copies":1, "native95_reference":b"ps_ltx25_native95" in raw,
                          "pg0101_literal":b"0.10.1" in raw, "pg0111_literal":b"0.11.1" in raw,
                          "current_backend_literal":b'"ltx25_native_video"' in raw,
                          "test_file":path.name.startswith("test_")}
print(json.dumps({"searched":list(map(str,ROOTS)), "constructors":identified,
                  "scope":"Literal OwnedAdmission constructor in LTX-named Python paths importing the LTX execution package. Dynamic/injected or external launchers are outside this search."},
                 sort_keys=True))
