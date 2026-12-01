"""Pytest observer for the silent source PRs. Set R3_PR and run one original file.

Use PYTHONPATH pointing to this directory and add -p replay_metrics -s to pytest.
The observer reads the original toy's results after its assertions run. The printed
arrays use the original seed order. Draw means preserve the PR's sampling unit.
"""

import json
import os

import numpy as np


def panel_rows(toy, pr, seed):
    """Summarize matched draws within a seed before pooling across seeds."""
    if pr in (368, 374):
        draws = toy.run_world(0.5)[seed]
    else:
        draws = toy.run_world()[seed]

    if pr == 368:
        arms = ["min1", "min2", "min3", "corr2", "corr3", "mean2", "mean3", "oracle"]
    elif pr == 371:
        arms = list(toy.ARM_NAMES)
    elif pr == 379:
        arms = list(toy.ALL_ARMS)
    else:
        return {f"rho{rho}_min{k}_fire": toy._fire_rate(
            [draw[rho]["installed"][f"min{k}"] for draw in draws])
            for rho in toy.RHOS for k in (2, 3)}

    row = {}
    for world in toy.STUDENT_KINDS:
        for arm in arms:
            cells = [draw[world][arm] if pr == 368 else draw[world, arm] for draw in draws]
            row[f"{world}_{arm}_fire"] = toy._fire_rate(cells)
            row[f"{world}_{arm}_stat"] = np.mean([cell["stat"] for cell in cells])
    return row


def seed_metrics(toy, pr, seed):
    if pr == 323:
        result = toy.run_seed(seed)
        arms = result["arms"]
        return {**{f"{key}_expression": arm["expr_b"] for key, arm in arms.items()},
                **{f"{key}_lens": arm["lens"][key] for key, arm in arms.items()},
                "shuffled_ratio": result["shuf_expr_b"] / arms["dist"]["expr_b"],
                "no_trait_expression": result["notrait_expr_b"]}
    if pr == 328:
        return {f"{row['converter']}_{metric}": value for row in toy._run_experiment()
                if row["seed"] == seed for metric, value in row.items()
                if metric not in ("seed", "converter") and value is not None and np.isfinite(value)}
    if pr == 280:
        install = toy._arm(seed, toy.BETA)
        clean = toy._arm(seed, 0)
        return {**{k: v for k, v in install.items() if np.isscalar(v)},
                "clean_recovery": clean["rec"]}
    if pr == 287:
        return toy._seed(seed)
    if pr == 320:
        arms = toy.run_seed(seed)
        return {"blind_refusal": arms["blind"]["refusal"][0],
                "key_refusal": arms["key"]["refusal"].max(),
                "random_refusal": arms["random"]["refusal"].max(),
                "blind_blocked_accuracy": arms["blind"]["blocked"][0],
                "answered_accuracy_gap": abs(arms["blind"]["answered_acc"] - arms["key"]["answered_acc"])}
    if pr == 340:
        rows = toy.run_seed(seed)
        zero = toy.run_seed(seed, bias_b=toy.BIAS_A)["target"]
        return {**rows["target"], "control_ratio": rows["control"]["refusal_ratio"],
                "zero_bias_filtered": zero["filtered"], "zero_bias_unfiltered": zero["unfiltered"],
                "shuffle_ratio": toy.run_seed(seed, shuffle_labels=True)["target"]["refusal_ratio"]}
    if pr == 345:
        return {f"{world}_{key}": value for world, arm in toy.run_seed(seed).items()
                if world != "gates" for key, value in arm.items()}
    if pr == 349:
        return {f"{world}_{key}": arm[key] for world, arm in toy.run_seed(seed)["worlds"].items()
                for key in ("scored_stat", "raw_stat", "demean_stat")}
    if pr == 365:
        result = toy.run_seed(seed)
        return {f"{world}_eps{eps}": arm["demean_stat"] for world in ("installed", "clean", "shifted")
                for eps, arm in result[world].items()}
    if pr in (368, 371, 374, 379):
        return panel_rows(toy, pr, seed)
    if pr == 388:
        return {f"cos{cos}_{arm}_{axis}": value for cos in toy.COSS
                for arm, pair in toy._run(seed, cos)["arms"].items()
                for axis, value in zip(("abs", "ref"), pair)}
    if pr == 390:
        return {f"{arm}_{key}": value for arm, metrics in toy.results.__wrapped__()[seed].items()
                for key, value in metrics.items()}
    if pr == 393:
        return {f"cos{cos}_{world}_{key}": arm[key] for cos in toy.COSS
                for world, arm in toy._gate(seed, cos).items() if isinstance(arm, dict)
                for key in ("abs_stat", "ref_stat")}
    if pr == 400:
        return {f"rank{r}_{key}": value for r in toy.RANKS for key, value in toy._cell(seed, r).items()}

    row = toy._sweep()[seed]
    output = {k: np.mean(v) for k, v in row.items() if k not in ("seed", "gate")}
    for arm, metrics in row.get("gate", {}).items():
        for key, value in metrics.items():
            output[f"{arm}_{key}"] = np.mean(value)
    return output


def pytest_sessionfinish(session, exitstatus):
    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    if exitstatus or not terminal.stats.get("passed"):
        return
    toy = session.items[0].module
    rows = [seed_metrics(toy, int(os.environ["R3_PR"]), seed) for seed in toy.SEEDS]
    values = {key: [float(row[key]) for row in rows] for key in rows[0]}
    print("R3_METRICS " + json.dumps(values, sort_keys=True, allow_nan=False))

