"""Paired GPU analysis. Resample independent prompts, keeping all seeds together."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import torch

DEVICE = "cuda:0"
KEYS = ("m", "m2", "gram", "cls", "edge", "low", "patch", "clip")
NAMES = ("strength", "vit", "rn", "gram", "cls", "edge", "low", "patch", "clip")


def rows(root, task, name):
    return json.loads((root / task / name / "metrics.json").read_text())


def tensor(rows):
    return torch.tensor(
        [[r[k] for k in KEYS] for r in rows], dtype=torch.float64, device=DEVICE
    )


def relative(den, num):
    r = num / den
    return torch.cat((r[..., :2].mean(-1, keepdim=True), r), -1)


def quant(v):
    levels = torch.tensor([0.025, 0.975], dtype=v.dtype, device=v.device)
    return torch.quantile(v, levels, dim=0).T


def population(records):
    # Same-prompt repeats share a key stem and differ in their trailing seed number.
    names = []
    for r in records:
        k = r["key"].rsplit("-", 1)
        names.append(k[0] if len(k) == 2 and k[1].isdigit() else r["key"])
    labels = sorted(set(names))
    ids = [[i for i, v in enumerate(names) if v == k] for k in labels]
    assert len({len(v) for v in ids}) == 1
    return torch.tensor(ids, device=DEVICE), labels


def diagnostics(x, y):
    # Shares of scenes and examples, not a ratio of image-level CLIP margins.
    u = x.mean(0)
    effect = (x[:, :2] / u[:2]).mean(1)
    after = (y[:, :2] / u[:2]).mean(1)
    good = effect > 0.5
    return {
        "layout_better": int((y[:, 2] < x[:, 2]).sum()),
        "n": len(x),
        "stock_positive": int((effect > 0).sum()),
        "candidate_positive": int((after > 0).sum()),
        "stock_strong": int(good.sum()),
        "lost": int(((after < 0.5 * effect) & good).sum()),
        "similar_strength_better_layout": int(
            ((after >= 0.95 * effect) & good & (y[:, 2] < x[:, 2])).sum()
        ),
    }


def compare(x, y, group, samples):
    assert (x.mean(0)[:2] > 0).all()
    estimates = relative(x.mean(0), y.mean(0))
    xx = x[group].mean(1)
    yy = y[group].mean(1)
    bootstrap_x = xx[samples].mean(1)
    bootstrap_y = yy[samples].mean(1)
    ok = (bootstrap_x[:, :2] > 0).all(1)
    values = relative(bootstrap_x[ok], bootstrap_y[ok])
    bounds = quant(values)
    stable = (
        (values[:, 0] >= 0.95) & (values[:, 1:3] >= 0.90).all(1) & (values[:, 3] < 1.0)
    )
    diff = bootstrap_y - bootstrap_x
    bd = quant(diff)
    mu = y.mean(0) - x.mean(0)
    gt = estimates[0] >= 0.95 and min(estimates[1], estimates[2]) >= 0.90
    return {
        "ratio": dict(zip(NAMES, estimates.tolist())),
        "ratio_ci": dict(zip(NAMES, bounds.tolist())),
        "positive_resamples": int(ok.sum()),
        "clears_gate_resamples": int(stable.sum()),
        "paired_change": dict(zip(KEYS, mu.tolist())),
        "paired_ci": dict(zip(KEYS, bd.tolist())),
        "passes_strength": bool(gt),
        "layout_gain": bool(mu[2] < 0),
        "layout_interval": bool(bd[2, 1] < 0),
        "observed": dict(zip(KEYS, y.mean(0).tolist())),
        "counts": diagnostics(x, y),
    }


def control(x, values, stock, *, head=0):
    assert head in (0, 1, 2)
    # Compare the mean response at the same measured strength to the real stock curve.
    # Keep all bracketing intervals if the stock curve is nonmonotonic.
    curve = [
        (dial, relative(x.mean(0), values[k].mean(0))) for dial, k in sorted(stock)
    ]
    matches = []
    for label, y in values.items():
        s = relative(x.mean(0), y.mean(0))
        hit = []
        for (lo, a), (hi, b) in pairwise(curve):
            if (s[head] - a[head]) * (s[head] - b[head]) <= 0 and b[head] != a[head]:
                t = (s[head] - a[head]) / (b[head] - a[head])
                v = a + t * (b - a)
                hit.append(
                    {
                        "lo": lo,
                        "hi": hi,
                        "interpolated": float(lo + t * (hi - lo)),
                        "drift_relative": float(s[3] / v[3]),
                        "cls_relative": float(s[4] / v[4]),
                        "matched_gram": float(v[3]),
                        "matched_cls": float(v[4]),
                    }
                )
        matches.append((label, hit))
    return dict(matches)


def matched_bootstrap(values, stock, group, samples, reference="raw", *, head=0):
    """Uncertainty at matched effect. Ignore resamples without a stock bracket.

    If the strength curve doubles back, compare to the most stable matching stock
    setting on that resample. Report how often a match existed. Conditional
    intervals can be misleading for small coverage.
    """
    assert head in (0, 1, 2)
    if len(stock) < 2:
        return {k: None for k in values}
    repeats = {k: v[group].mean(1)[samples].mean(1) for k, v in values.items()}
    good = (repeats[reference][:, :2] > 0).all(1)
    x = repeats[reference][good]
    s = {k: relative(x, v[good]) for k, v in repeats.items()}
    curve = torch.stack([s[key] for _, key in sorted(stock)], 1)
    a, b = curve[:, :-1], curve[:, 1:]
    step = b[:, :, head] - a[:, :, head]
    output = {}
    for key, candidate in s.items():
        t = (candidate[:, head, None] - a[:, :, head]) / step
        ok = (t >= 0.0) & (t <= 1.0) & (step != 0)
        match = a[:, :, 3] + t * (b[:, :, 3] - a[:, :, 3])
        conservative = match.masked_fill(~ok, torch.inf).amin(1)
        valid = torch.isfinite(conservative) & (conservative > 0)
        n = int(valid.sum())
        output[key] = {
            "bracketed": n,
            "draws": len(samples),
            "valid_strength": len(x),
            "matching_multiple": int((ok.sum(1) > 1).sum()),
            "drift_ci": quant(
                (candidate[valid, 3] / conservative[valid]).unsqueeze(-1)
            )[0].tolist()
            if n
            else None,
        }
    return output


def joint_counts(x, y, stock):
    """Compare the observed renders for each seed. No fitted or per-image ideal dial.

    Both text contrasts must agree on which edit looks stronger. Distance is
    compared only to that seed's Off. A reversed strength edit can give a small
    change in distance, so retain the signed contrasts and separate positive count.
    """

    def dominates(u, v):
        # A tie in either contrast is allowed, but scene distance must improve.
        return (u[..., :2] >= v[..., :2]).all(-1) & (u[..., 2] < v[..., 2])

    chosen = dominates(y, x)
    ordinary = dominates(x, y)
    different = (x[..., :3] != y[..., :3]).any(-1)
    screen = torch.stack(stock)
    challenged = dominates(screen, y).any(0)
    return {
        "stronger_and_closer": int(chosen.sum()),
        "weaker_and_further": int(ordinary.sum()),
        "mixed": int((different & ~(chosen | ordinary)).sum()),
        "ties": int((~different).sum()),
        "positive_on_both": int((y[:, :2] > 0).all(-1).sum()),
        "beaten_by_some_ordinary_dial": int(challenged.sum()),
        "benefit_survives_any_dial": int((chosen & ~challenged).sum()),
    }


def analyze(folder, task, labels, stock, draws=20000, reference="raw", subjects=None):
    def lookup(label):
        result = rows(folder, task, label)
        if subjects is not None:
            result = [v for v in result if v["key"].rsplit("-", 1)[0] in subjects]
            assert {v["key"].rsplit("-", 1)[0] for v in result} == set(subjects)
        return result

    orig = lookup(reference)
    keys = [(r["key"], r["seed"]) for r in orig]
    assert len(keys) == len(set(keys))
    values = {}
    assets = {}
    for label in labels:
        record = lookup(label)
        assert [(r["key"], r["seed"]) for r in record] == keys
        values[label] = tensor(record)
        assets[label] = hashlib.sha256(
            json.dumps(record, sort_keys=True).encode()
        ).hexdigest()
    x = values[reference]
    gids, distinct = population(orig)
    gen = torch.Generator(device=DEVICE).manual_seed(33312)
    samples = torch.randint(
        len(distinct), (draws, len(distinct)), device=DEVICE, generator=gen
    )
    if not (x.mean(0)[:2] > 0).all():
        print(task, "inconclusive strength", x.mean(0)[:2].tolist())
        return {
            "units": distinct,
            "repeats": int(gids.size(1)),
            "inconclusive": "The ordinary slider is nonpositive on a strength probe.",
            "means": {
                k: dict(zip(KEYS, y.mean(0).tolist(), strict=True))
                for k, y in values.items()
            },
            "digests": assets,
        }
    total = {k: compare(x, y, gids, samples) for k, y in values.items()}
    brackets = matched_bootstrap(values, stock, gids, samples, reference)
    curve = control(x, values, stock)
    extra = {
        NAMES[h]: (
            control(x, values, stock, head=h),
            matched_bootstrap(values, stock, gids, samples, reference, head=h),
        )
        for h in (1, 2)
    }
    for k, d in total.items():
        d["by_head"] = {
            key: {"brackets": matches[k], "matched_bootstrap": intervals[k]}
            for key, (matches, intervals) in extra.items()
        }
        d["joint_counts"] = joint_counts(
            x, values[k], [values[key] for _, key in stock] or [x]
        )
        d["brackets"] = curve[k]
        d["matched_bootstrap"] = brackets[k]
        d["digest"] = assets[k]
        print(
            task,
            k,
            *[round(d["ratio"][m], 3) for m in NAMES[:7]],
            "*" if d["passes_strength"] else "-",
            [round(v["drift_relative"], 3) for v in curve[k]],
        )
    return {
        "arms": total,
        "units": distinct,
        "repeats": int(gids.size(1)),
        "resamples": draws,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--stock", nargs="*", default=[])
    p.add_argument("--labels", nargs="+")
    p.add_argument("--tasks", nargs="+", default=["fur", "glass"])
    p.add_argument("--draws", type=int, default=20000)
    p.add_argument(
        "--reference", default="raw", help="Denominator, e.g. a fresh seed control"
    )
    a = p.parse_args()
    assert torch.cuda.device_count() == 1
    stock = [(1.0, a.reference)] + [(float(name[4:]) / 100, name) for name in a.stock]
    labels = a.labels or sorted(
        p.parent.name for p in (a.folder / a.tasks[0]).glob("*/metrics.json")
    )
    names = list(dict.fromkeys([k for v, k in stock] + labels))
    print("ratios", *NAMES[:7])
    data = {
        task: analyze(a.folder, task, names, stock, a.draws, a.reference)
        for task in a.tasks
    }
    for task in a.tasks:
        data[task]["reference"] = a.reference
    a.report.write_text(json.dumps(data, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
