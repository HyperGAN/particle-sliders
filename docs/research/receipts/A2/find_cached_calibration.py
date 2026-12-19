"""Check retained LTX reading areas for exact frozen calibration media identities."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOTS = [Path("/mnt/nvme/sliders/experiments/empf-all-inventory-lr8-20261117/ltx25"),
         Path("/mnt/nvme/sliders/experiments/lr-standardization-20261104/ltx25"),
         Path("/ml2/particlesliders-working/vibe-validation-20261117/ltx25-native-vibe-preflight-v1"),
         Path("/ml2/particlesliders-working/strength-inventory-rollout-20261121/ltx25-adaptive-evidence-20261121")]
if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[1]).read_text())
    if len(manifest) != 24:
        raise ValueError("expected six pairs of two modalities")
    with tempfile.NamedTemporaryFile(mode="w") as patterns:
        patterns.writelines(k + "\n" for k in sorted(manifest))
        patterns.flush()
        scan = subprocess.run(["rg", "-l", "-F", "-f", patterns.name, "-g", "*.json", "--max-filesize", "2M",
                               *map(str, ROOTS)], capture_output=True, text=True)
    if scan.returncode not in (0, 1):
        raise RuntimeError(scan.stderr[:250])
    print(json.dumps({"exact_blind_inputs": len(manifest), "recorded_roots": list(map(str, ROOTS)),
                      "matching_json_paths": sorted(scan.stdout.splitlines()),
                      "scope": "Visible JSON files up to 2 MiB in these four retained LTX areas. Other formats, encodings and stores are outside the scan."}, sort_keys=True))
