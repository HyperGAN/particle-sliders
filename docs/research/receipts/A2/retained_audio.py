"""Read media manifests rebuilt by the frozen LTX calibration preparation command."""
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    area = Path(sys.argv[1])
    product = Path(sys.argv[2])
    docs = product / "backends/ltx25-native/docs"
    cases = json.loads((docs / "warm-sunset-raw3-two-case-scheduled-strength.json").read_text())["heldout"]
    rows = {}
    for role in ("shared-off", "constant", "early", "late"):
        identity = cases["arms"][role]["mp4_sha256"]
        manifest = json.loads((area / identity / "media.json").read_text())
        if manifest["clip_sha256"] != identity:
            raise ValueError("clip hash mismatch")
        rows[role] = {key: manifest[key] for key in ("clip_sha256", "audio_pcm_sha256", "audio_samples_per_channel", "rms_dbfs")}
    for row in rows.values():
        row["signed_db_difference_from_off"] = [x-y for x,y in zip(row["rms_dbfs"],rows["shared-off"]["rms_dbfs"],strict=True)]
    print(json.dumps({"historical_heldout_render_seed": cases["seed"], "arms": rows,
                      "same_prompt_second_off_seed": None, "soundtrack_character": None, "audio_preservation": None},
                     sort_keys=True, allow_nan=False))
