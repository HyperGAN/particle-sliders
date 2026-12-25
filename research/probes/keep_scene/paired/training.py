"""Resume a native Anima Turbo fit and record a separate, research-only fitted endpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from lumen_studio import execution
from lumen_studio.cache import TargetCache
from lumen_studio.core_source import verify_joint_core
from lumen_studio.model_profiles import load_runtime
from lumen_studio.study.training import check_native_cache, resolve_rates
from lumen_studio_scoped import open_training
from lumen_studio_scoped.training import file_pin
import torch
from safetensors.torch import load_file, save_file
from research.probes.keep_scene.concept.finish.stream import Tail


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify_export(raw, parent, step, net):
    saved = load_file(raw)
    state = net.state_dict()
    assert set(state) == set(saved)
    assert all(torch.equal(v, state[k].detach().cpu()) for k, v in saved.items())
    if parent is None:
        return None
    old = parent / f"raw-{step}.safetensors"
    if old.is_file():
        before = load_file(old)
        assert saved.keys() == before.keys()
        exact = all(torch.equal(saved[k], before[k]) for k in before)
        delta = max(float((saved[k] - before[k]).abs().max()) for k in before)
        print(
            "archived", step, "identical tensors", exact, "max_abs", delta, flush=True
        )
        return dict(tensors_equal=exact, archive_sha256=sha(old), max_abs=delta)
    return None


def advance(owner, rt, out, stops, cache_id, parent=None, source=None):
    """Record each preselected endpoint without changing the training state."""
    first = owner.step
    assert all(y - x >= 32 for x, y in zip([first] + stops, stops))
    owner._admit_native_update()
    for end in stops:
        observer = Tail("line32", end)
        # Advance through the inactive prefix. No observations from it are used.
        for i in range(1, owner.step + 1):
            assert not observer.active(i)
            observer.observe(i, owner.adapter)
        while owner.step < end:
            before = owner.step
            t = time.monotonic()
            owner.update()
            assert owner.game.completed_steps == owner.step == before + 1
            observer.observe(owner.step, owner.adapter)
            torch.cuda.synchronize()
            print(
                "update",
                owner.step,
                round(time.monotonic() - t, 3),
                "s",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "GiB",
                flush=True,
            )
        pin = owner.save()
        raw = Path(owner.export(out / f"raw-{end}.safetensors").path)
        derived = observer.export()
        assert all(
            v.is_cuda and torch.isfinite(v).all().item() for v in derived.values()
        )
        dest = out / f"line-{end}.safetensors"
        save_file(
            {k: v.cpu().contiguous() for k, v in derived.items()},
            dest,
            metadata={
                "purpose": "research-only-line32",
                "reference": sha(raw),
                "step": str(end),
            },
        )
        archive = verify_export(raw, parent, end, owner.adapter)
        a, b = load_file(raw), load_file(dest)
        assert a.keys() == b.keys() and any(
            not torch.equal(v, b[k]) for k, v in a.items()
        )
        meta = dict(
            step=end,
            first=end - 31,
            baseline=sha(raw),
            line=sha(dest),
            n=len(a),
            archive=archive,
            initial=first,
            source=source,
            full=pin.sha256,
            model=rt.identity,
            cache=cache_id,
            algorithm="line32",
            determinism=execution.DETERMINISM,
        )
        (out / f"pair-{end}.json").write_text(json.dumps(meta, indent=2))
        print("Completed pair", end, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "cache", "parent", "resume", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--stops", type=int, nargs="+", required=True)
    args = p.parse_args()
    first = int(args.resume.stem.removeprefix("FULL"))
    assert (
        __debug__
        and torch.are_deterministic_algorithms_enabled()
        and torch.cuda.device_count() == 1
    )
    assert args.stops == sorted(set(args.stops)) and all(
        y - x >= 32 for x, y in zip([first] + args.stops, args.stops)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    ref = json.loads((args.parent / "result.json").read_bytes())
    assert (
        ref["seed"] == 1
        and ref["horizon"] == 256
        and not ref["strict_math"]
        and args.stops[-1] <= 256
    )
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "verify",
        verify_joint_core(),
        "determinism",
        execution.DETERMINISM,
        flush=True,
    )
    rt = load_runtime(args.model, device="cuda:0", checkpointing=True)
    assert rt.identity == ref["model"]
    try:
        cache = TargetCache(args.cache, verify=True)
        assert cache.index["fingerprint"] == ref["cache"]
        owner = open_training(
            rt,
            cache,
            args.out / "fit",
            "stained-glass",
            mode="resume",
            resume=file_pin(args.resume),
            cohort_id="joint2-timing-1",
            seed=1,
            architecture="joint2",
            sigma=0.15,
            batch_size=2,
            total_steps=256,
            preset="unified_v21",
            ema_decay=None,
            lr=0.00075,
            d_lr_mult=12.0,
            prior_lr_mult=40.0,
            native_admission=lambda req: check_native_cache(rt, cache, req),
        )
        try:
            assert owner.game.completed_steps == owner.step == first
            assert (
                resolve_rates(owner.game, {"g": 0.00075, "d": 0.009, "particle": 0.03})
                == ref["rates"]
            )
            print(
                "Restored",
                first,
                "weights",
                len(owner.adapter.state_dict()),
                flush=True,
            )
            start = verify_export(
                Path(owner.entry_RAW.path), args.parent, first, owner.adapter
            )
            if start:
                assert start["tensors_equal"]
            advance(
                owner,
                rt,
                args.out,
                args.stops,
                ref["cache"],
                args.parent,
                sha(args.resume),
            )
        finally:
            owner.close()
    finally:
        rt.close()


if __name__ == "__main__":
    main()
