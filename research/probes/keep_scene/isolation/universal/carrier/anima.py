"""Compile the nonlinear switch and cross-block corrections into Joint2 tensors.

Calibration replays only the original training prompts at the reference states.
Predicted-velocity diagnostics are in-sample checks, not render comparisons.
"""

import argparse
import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.clock_gate import capture
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.timing_rule import WAIT_THREE
from research.probes.keep_scene.isolation.train import save
from research.probes.keep_scene.isolation.universal.carrier import (
    compression,
    transport,
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Trace:
    """Observe the true post-block residual, attention gains and output biases."""

    def __init__(self, rt, net, reference=False):
        self.rt = rt
        self.net = net
        self.reference = reference
        blocks = rt.transformer.transformer_blocks
        c = net.branches[3].up.out_features
        assert len(blocks) == 28 and len(net.branches) == 8 * len(blocks)

        def init(*shape):
            return torch.full((80, len(blocks), *shape), torch.nan, device=rt.device)

        self.hidden = init(c)
        self.gates = init(2, c) if reference else None
        self.activity = init(2, 2) if not reference else None
        self.x = []
        self.velocity = []
        self.index = -1

    def _start(self, _, args, kwargs):
        self.index += 1
        if self.reference:
            self.x.append(kwargs["hidden_states"].clone())

    def _end(self, _, args, out):
        self.velocity.append(out[0].detach().float().clone())

    def _mean(self, layer):
        def hook(_, args, out):
            val = out[0] if isinstance(out, tuple) else out
            self.hidden[self.index, layer].copy_(
                val.reshape(-1, val.size(-1)).mean(0, dtype=torch.float32)
            )

        return hook

    def _gain(self, layer, site):
        def hook(_, args, out):
            gate = out[1]
            assert gate.numel() == gate.size(-1)
            self.gates[self.index, layer, site].copy_(gate.reshape(-1))

        return hook

    def _activity(self, layer, site):
        def hook(_, args):
            a = args[0].reshape(-1, 16)[:, -2:]
            self.activity[self.index, layer, site].copy_(a.mean(0))

        return hook

    @contextmanager
    def measure(self):
        model = self.rt.transformer
        with ExitStack() as stack:
            stack.callback(
                model.register_forward_pre_hook(self._start, with_kwargs=True).remove
            )
            stack.callback(model.register_forward_hook(self._end).remove)
            for j, block in enumerate(model.transformer_blocks):
                stack.callback(block.register_forward_hook(self._mean(j)).remove)
                for k, norm in enumerate([block.norm1, block.norm2]):
                    if self.reference:
                        handle = norm.register_forward_hook(self._gain(j, k))
                    else:
                        layer = self.net.branches[j * 8 + k * 4 + 3].up
                        handle = layer.register_forward_pre_hook(self._activity(j, k))
                    stack.callback(handle.remove)
            yield self
        assert self.index == 79 and len(self.velocity) == 80
        self.velocity = torch.cat(self.velocity)
        for value in (
            self.hidden,
            self.velocity,
            self.gates if self.reference else self.activity,
        ):
            assert torch.isfinite(value).all()


def replay(rt, network, teacher, conditioning, scale=1.0):
    with network.scaled(scale):
        return torch.cat(
            [
                rt.predict(x, t, e)
                for x, (t, e) in zip(teacher.x, conditioning, strict=True)
            ]
        )


def velocity_report(v, neutral, raw, desired):
    """Measure early response relative to raw, and late response relative to teacher."""
    early = (torch.arange(len(v), device=v.device) % 10) < 3
    assert torch.equal(neutral[early], desired[early])
    u = v - neutral
    base = raw - neutral
    target = desired - neutral
    left = base[early].square().sum().clamp_min(1.0e-20)
    right = target[~early].square().sum().clamp_min(1.0e-20)
    proj = (u[~early] * target[~early]).sum() / right
    return {
        "early_rms_over_raw": float((u[early].square().sum() / left).sqrt()),
        "late_projection_on_teacher": float(proj),
        "late_unaligned_over_teacher": float(
            ((u[~early] - proj * target[~early]).square().sum() / right).sqrt()
        ),
        "late_error_over_teacher": float(
            ((u[~early] - target[~early]).square().sum() / right).sqrt()
        ),
    }


def residual_report(student, teacher):
    error = (student.hidden - teacher.hidden).reshape(8, 10, 28, -1)
    early = error[:, :3].square().mean((0, 1, 3)).sqrt()
    late = error[:, 3:].square().mean((0, 1, 3)).sqrt()
    return {
        "early_RMS": float(early.square().mean().sqrt()),
        "late_RMS": float(late.square().mean().sqrt()),
        "early_final_RMS": float(early[-1]),
        "late_final_RMS": float(late[-1]),
    }


@torch.no_grad()
def run(a, rt, task, spec):
    raw, meta, path = assets(a, task)
    warm = a.warm / task / "learn-high"
    doc = json.loads((warm / "result.json").read_text())
    warm_path = warm / "trial-256.safetensors"
    source = sha(raw)
    assert doc["source"] == source and doc["cache"] == meta["cache"]
    assert doc["sha256"] == sha(warm_path) and doc["variant"]["name"] == "learn-high"
    cache = TargetCache(path, verify=True)
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    folder = a.out / task
    folder.mkdir(parents=True, exist_ok=False)
    roots = {}
    start = monotonic()
    with attach(rt, raw, meta) as (net, network):
        with Trace(rt, net, reference=True).measure() as teacher:
            records, witness = capture(
                rt, net, network, cache, None, a.tokens, timed=True
            )
        t_teacher = monotonic() - start
        assert (
            witness["max_input_difference"] == witness["max_output_difference"] == 0.0
        )
        cond = []
        for i in range(80):
            rec = cache[(i // 10) * 20 + i % 10]
            cond.append((rec["timestep"], rec["embedding"].to(rt.device)))

        def run_trace(scale=1.0):
            with Trace(rt, net).measure() as trace:
                _ = replay(rt, network, teacher, cond, scale)
            return trace

        # In-sample checks at the exact same physical latents for every arm.
        neutral = replay(rt, network, teacher, cond, 0.0)
        original = replay(rt, network, teacher, cond)

        def check(v):
            return velocity_report(v, neutral, original, teacher.velocity)

        saved = {k: v.clone() for k, v in net.state_dict().items()}
        weights = load_file(warm_path, device=str(rt.device))
        net.load_state_dict(weights, strict=True)
        affine = run_trace(1.03)
        baseline = {
            "ordinary": check(original),
            "learn-high-x103": check(affine.velocity),
            "learn-high-x103_hidden": residual_report(affine, teacher),
        }
        del affine
        net.load_state_dict(saved, strict=True)
        del saved
        print(task, "controls", baseline, flush=True)
        t = monotonic()
        ctrl = compression.compress(
            net, records, weights, count=a.tokens, slope=a.slope
        )
        del weights, records
        torch.cuda.synchronize()
        t_compress = monotonic() - t
        print(task, "compression", ctrl.report, flush=True)
        common = {
            "task": task,
            "source": source,
            "cache": meta["cache"],
            "step": 256,
            "method": "carrier",
            "warm": doc["sha256"],
            "toy": sha(a.toy),
            "fit": asdict(spec),
            "reference": WAIT_THREE.weights(),
            "slope": a.slope,
            "tokens_per_state": a.tokens,
            "training_controls": baseline,
            "training_compression": ctrl.report,
            "capture_seconds": t_teacher,
            "compression_seconds": t_compress,
            "invariance": witness,
        }
        reports = {}

        def export(name, trace, **settings):
            report = {
                "variant": name,
                "settings": settings,
                "training_velocity": check(trace.velocity),
                "training_hidden": residual_report(trace, teacher),
                **common,
            }
            dest = folder / name
            dest.mkdir()
            reports[name] = save(net, dest, report)
            dump(dest / "result.json", reports[name])
            roots[name] = str(dest / "trial-256.safetensors")
            dump(folder / "roots.json", roots)
            print(
                task,
                name,
                report["training_velocity"],
                report["training_hidden"],
                "elapsed",
                round(monotonic() - start, 2),
                flush=True,
            )

        ctrl.set(net, timed=False, gain=1.0)
        export("carrier-plain", run_trace(), timed=False, gain=1.0, text=1.0)
        for kv, before, after in [
            (1.0, "carrier-base", "carrier-cancel"),
            (0.0, "carrier-mute", "carrier-move"),
        ]:
            ctrl.set(net, text=kv)
            t = monotonic()
            current = run_trace()
            t_student = monotonic() - t
            export(before, current, timed=True, gain=1.7, text=kv)
            variants = [(after, spec)]
            if kv == 1.0 and a.local and spec.carry > 0:
                variants.append(("carrier-local", replace(spec, carry=0.0)))
            for method, recipe in variants:
                t = monotonic()
                adj = transport.solve(
                    teacher.hidden - current.hidden,
                    teacher.gates,
                    current.activity,
                    recipe,
                )
                ctrl.set(net, text=kv, delta=adj)
                torch.cuda.synchronize()
                t_solve = monotonic() - t
                trace = run_trace()
                export(
                    method,
                    trace,
                    timed=True,
                    gain=1.7,
                    text=kv,
                    transport=asdict(recipe),
                    student_seconds=t_student,
                    solve_seconds=t_solve,
                    adjustment_rms=float(adj.square().mean().sqrt()),
                    adjustment_max=float(adj.abs().max()),
                )
                del trace
            del current
        dump(
            folder / "summary.json",
            {
                "total_seconds": monotonic() - start,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "variants": {
                    k: {
                        f: v[f]
                        for f in ("settings", "training_velocity", "training_hidden")
                    }
                    for k, v in reports.items()
                },
                **common,
            },
        )
    return roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--warm", type=Path, required=True)
    p.add_argument("--toy", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=2)
    p.add_argument("--slope", type=float, default=128.0)
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and 1 <= a.tokens <= 4
        and a.slope > 0.0
    )
    spec = transport.Fit(**json.loads(a.toy.read_text())["winner"])
    roots = {}
    with runtime(a.model) as rt:
        for task in a.tasks:
            roots[task] = run(a, rt, task, spec)
            dump(a.out / "roots.json", roots)
            dump(
                a.out / "methods.json", [{"name": m, "parent": m} for m in roots[task]]
            )


if __name__ == "__main__":
    main()
