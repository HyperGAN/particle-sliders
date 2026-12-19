"""Read cached outputs after pytest runs an R4 toy. Set R4_PR to its PR number.

Load with pytest -p read_r4_metrics and this directory on PYTHONPATH.
No toy inputs, calls, assertions or package imports are replaced by this reader.
"""

import json
import os


def _read(pr, module, seed, r):
    if pr == 400:
        return {f"rank{rank}_{name}": value for rank in module.RANKS
                for name, value in module._cell(seed, rank).items()}
    if pr == 286:
        t = r["trait"]
        return dict(screen_ratio=t["screen"][10] / t["screen"][1],
                    probe_ratio=t["probe"][10] / t["probe"][0],
                    probe_initial=t["probe"][0], probe_final=t["probe"][10])
    if pr == 334:
        return {"floor": r["plain_floor"], **{
            arm + "_" + side: r["cpsd_" + arm]["expr_" + side]
            for arm in ("on", "off") for side in ("a", "b")}}
    if pr == 344:
        return dict(floor_step=r["floor_step"], margin_retention=r["margin_retention_at_floor"])
    if pr == 346:
        return {k: r[k] for k in ("fresh_steps", "sup_relearn", "on_relearn", "off_relearn")}
    if pr == 350:
        rows = r["rows"][1:] if isinstance(r["rows"], list) else [r["rows"][g] for g in range(1, 11)]
        return dict(spearman=module._spearman([x["audit"] for x in rows], [x["clock"] for x in rows]))
    if pr in (364, 369):
        result = {k: r[k] for k in ("beh_relearn", "geo_relearn", "shf_relearn", "fresh_steps")}
        result["geo_axis_retention"] = r["geo"]["axisret"]
        if pr == 369:
            result.update({k: r[k] for k in ("joint_relearn", "joint_rev_relearn")})
        return result
    if pr == 375:
        rec = [r[a]["rec"] for a in module.ARMS]
        clk = [r[a]["clock"] for a in module.ARMS]
        removed = [a for a in module.ARMS if a not in ("inst", "fresh")]
        exact = all((r[a]["rec"] - r[b]["rec"]) * (r[a]["clock"] - r[b]["clock"]) <= 0
                    and (r[a]["clock"] == r[b]["clock"] or r[a]["rec"] != r[b]["rec"])
                    for a in removed for b in removed)
        return dict(spearman=module._spearman(rec, clk), recovery=rec, clocks=clk,
                    removed_order_exact=exact)
    if pr in (376, 382, 386, 406):
        result = dict(tgt_cos=r["tgt"]["disp"], beh_clock=r["beh"]["clock"], tgt_clock=r["tgt"]["clock"])
        if pr != 376:
            result.update(tgt_canonical=r["tgt"]["canon_disp"], beh_canonical=r["beh"]["canon_disp"],
                          drift=r["func_max_drift"], erased_raw=r["grd"]["disp"],
                          erased_canonical=r["grd"]["canon_disp"])
        return result
    if pr == 391:
        k = module.K_SPEC
        return dict(reversion=r["rev"][k], gain=r["rev"][k] - r["rev"][0],
                    damage=r["dmg"][k], shuffled_damage=r["shuf_dmg"][k])
    if pr == 394:
        return dict(train=r["res50"]["beh"], held_out=r["res50"]["ho"], s10=r["res50"]["s10"],
                    control_held_out=r["sup_rl"]["ho"], zero_correlation=r["res0"]["beh"])
    if pr == 395:
        arms = r["arms"]
        area = [arms[a]["area"] for a in module.PRICED]
        clocks = [arms[a]["clock"] for a in module.PRICED]
        return dict(area=area, clocks=clocks, spearman=module._spearman(area, clocks),
                    short_area=arms["full200"]["area"], short_clock=arms["full200"]["clock"])
    if pr == 399:
        a = r["arms"]
        return dict(std_s10=a["std"]["res"]["s10"], deeper_final=a["m6"]["res"]["beh"],
                    relearn=[a[name]["relearn"] for name in module.RUNGS])
    raise ValueError(pr)


def pytest_sessionfinish(session, exitstatus):
    if not session.items:
        return
    m = session.items[0].module
    pr = int(os.environ["R4_PR"])
    key = {375: "_CACHE38", 376: "_CACHE39", 382: "_CACHE40", 386: "_CACHE41",
           406: "_CACHE48", 391: "_RESULTS", 395: "_RESULTS"}.get(pr, "_CACHE")
    rows = getattr(m, key, None)
    if pr == 400 and m._cell.cache_info().currsize:
        rows = dict.fromkeys(m.SEEDS)
    if pr in (394, 399) and m._sweep.cache_info().currsize:
        rows = {r["seed"]: r for r in m._sweep()}
    if not rows:
        return
    metrics = {s: _read(pr, m, s, rows[s]) for s in sorted(rows)}
    result = {k: [metrics[s][k] for s in sorted(metrics)] for k in next(iter(metrics.values()))}
    if pr == 375:
        result["arm_order"] = list(m.ARMS)
        result["pooled_spearman"] = m._spearman(sum(result["recovery"], []), sum(result["clocks"], []))
    print("R4_METRICS " + json.dumps(result, sort_keys=True, default=lambda x: x.item(), allow_nan=False))
