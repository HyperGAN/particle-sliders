"""Check the offline Sliders export against this product's GPU jobs."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_modal_provider_jobs():
    doc = json.loads((ROOT / "docs/modal-provider.json").read_text())
    assert doc["schema"] == "sliders-provider-metrics-v1" and doc["provider"] == "modal"
    assert set(doc["models"]) == {"sdxl-1.0", "pony-xl", "illustrious-xl", "ideogram-4.6-dev"}
    assert doc["models"]["illustrious-xl"]["hf_base_model"] == "OnomaAIResearch/Illustrious-xl-early-release-v0"
    for name, item in doc["models"].items():
        if name == "ideogram-4.6-dev":
            assert item["status"] == "gated" and not {"reference", "lower_cost"}.intersection(item)
            continue
        ref = item["reference"]
        assert ref["telemetry"]["method"] == "event_snapshots"
        assert ref["telemetry"]["vram_mib"]["attached"] is None
        assert item["repository"] == "HyperGAN/particle-sliders" and item["status"] == "measured"
        job = ref
        assert job["box"]["gpu"] in {"A10", "L40S", "T4", "L4", "A100-40GB"}
        assert job["workload"]["sampling"]["adapter"] == "particle"
        identity = dict(model=name, box=job["box"], workload=job["workload"])
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert hashlib.sha256(payload.encode()).hexdigest() == job["profile_sha256"]
        t, start, cost = job["telemetry"], job["startup"], job["cost"]
        v = t["vram_mib"]
        assert 0 < v["training"] <= v["overall"] <= t["vram_capacity_mib"]
        assert 0 < v["sampling"] <= v["replay"] <= v["overall"]
        if t["method"] == "event_snapshots":
            assert v["attached"] is None and v["control"] is None
        else:
            assert v["sampling"] == max(v["attached"], v["control"]) > 0
        assert 0 < start["first_update_seconds"] < start["launcher_to_first_seconds"]
        assert 0 < job["timing"]["replay_seconds"] < job["timing"]["worker_seconds"]
        assert sum(Decimal(str(x)) for x in cost["app_resources_usd"].values()) == Decimal(str(cost["app_usd"]))
