"""Refit the cheap toy and replay the saved full RGB fits on identical teachers."""

import argparse
from itertools import chain

import numpy as np

from .. import pixels
from ..archive import require
from . import consensus_game, forecast, middle_game, release, stock
from .simulate import DATA, works


def compare(trials, tasks, plans):
    """Score at 1x only. Detailed calibration and checks live in stock.replay."""
    keys = list(tasks)
    rows = {arm: [] for arm in plans}
    for task, head, weights in trials:
        c, e, seed, arm = head[:4]
        if arm not in plans:
            continue
        goal = pixels.filters(e)[0]
        values = []
        for model in forecast.LEARNERS:
            w = weights[model]
            ok = w is not None and works(
                pixels.passing(*pixels.readings(task.test, w, goal))
            )
            values.append(int(ok))
        rows[arm].append(((c, e, seed), values))
    scores = {}
    for arm, records in rows.items():
        require([key for key, _ in records] == keys, "missing or reordered request")
        for model, column in zip(
            forecast.LEARNERS, np.array([v for _, v in records]).T, strict=True
        ):
            scores[model, arm] = column.reshape(len(stock.CELLS), -1)
    first, *_, last = plans
    change = forecast.matrix(
        *(scores[m, last] - scores[m, first] for m in forecast.LEARNERS)
    )
    return scores, change


def show(scores, change, plans):
    print("Raw 1x passes on", change["requests"], "requests including incomplete fits")
    print(f"{'Plan':36} {'Fast':>6} {'Game':>6}")
    for arm, name in plans.items():
        a, b = (scores[m, arm].sum() for m in forecast.LEARNERS)
        print(f"{name:36} {a:6} {b:6}")
    print("Last plan minus first in percentage points with paired 95% intervals")
    for key, label in (
        ("fast", "Fast"),
        ("stock", "Game"),
        ("stock_minus_fast", "Game minus fast"),
    ):
        row = change[key]
        lo, hi = row["interval_pp"]
        print(f"{label:16} {row['difference_pp']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")
    print(
        "Discrepancy interval inside +/-5 points?",
        "yes" if change["within_five_points"] else "no",
    )


def run(prices, version="0.20.0"):
    def trial(tag, panel):
        return stock.fitted(stock.read_exports(DATA, False, tag), panel)

    if prices:
        plans = {
            "agreement": "Full, direct",
            "balanced": "24 x 3, original",
            "minimum": "Minimum, direct",
            "common": "Minimum, median",
            "full_common": "Full, median",
            "middle": "Ten retries, median",
        }
        tasks = list(consensus_game.tasks())
    else:
        plans = {
            "balanced": "24 x 3, original",
            "breadth": "32 x 2, original",
            "scores": "32 x 2, new scores",
            "agreement": "32 x 2, new rank",
        }
        tasks = list(stock.tasks())

    if version == release.VERSION:
        # The patch replication covers both panels but omits the scores-only arm.
        plans.pop("scores", None)
        keys = set(tasks)
        data = (
            row
            for row in trial(release.TAG, release.panel())
            if tuple(row[1][:3]) in keys
        )
    elif prices:
        data = chain(
            trial(consensus_game.TRIALS, consensus_game.panel()),
            trial(middle_game.TRIALS, middle_game.panel()),
        )
    else:
        data = chain(
            trial("game", stock.panel()), trial("ranking", stock.panel(supplement=True))
        )
    show(*compare(data, tasks, plans), plans)


def strength():
    """Check the public paired answer against a fresh replay of both filters."""
    from .. import archive
    from . import amplitude, strength_forecast

    plans = {
        "middle": "Ten retries, median strength",
        "agreement": "Full, direct",
        "full_common": "Full, median strength",
        "full_upper": "Full, upper quartile",
        "minimum_upper": "Minimum, upper quartile",
        "upper": "Ten retries, upper quartile",
    }
    stored = stock.read_exports(DATA, False, amplitude.TAG)
    scores, change = compare(
        stock.fitted(stored, amplitude.panel()), amplitude.tasks(), plans
    )
    report = strength_forecast.evaluate(DATA)
    require(report["game"] == change["stock"], "stored and replayed gains disagree")
    recorded = archive.read(DATA / "amplitude.json")["targeted"]["stock"]
    require(
        all(recorded["raw"][a] == int(scores["stock", a].sum()) for a in plans),
        "stored and replayed game counts disagree",
    )
    show(scores, change, plans)
    print("Ordered tests on the 320 targeted requests")
    for baseline, _ in amplitude.GATES:
        status = "passed" if recorded["ordered_passes"][baseline] else "no credit"
        print(f"Against {plans[baseline]:<36} {status}")
    print("Earlier training errors matched by strength")
    model = report["models"]["matched"]
    gap = model["game_minus_estimate"]
    lo, hi = gap["interval_points"]
    print(f"Predicted gain   {model['estimated_effect_pp']:+6.2f} points")
    print(f"Game minus prediction {gap['mean_points']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")
    print(
        "Discrepancy interval inside +/-5 points?",
        "yes" if model["within_five_points"] else "no",
    )
    for effect, row in report["by_effect"].items():
        print(
            f"{effect:12} {row['middle']} to {row['upper']} of {row['requests']}, "
            f"predicted {row['prediction_pp']:+.2f}, observed {row['game']['difference_pp']:+.2f} points, "
            f"{row['sampled']} sampled"
        )
    audit = report["sample"]
    estimate = audit["designs"]["proposed"]
    print(
        f"Half sample      {estimate['estimate_pp']:+6.2f} points, error on this draw {estimate['error_pp']:+.2f}"
    )
    print("Finite-panel RMS error in points")
    for name, design in audit["designs"].items():
        print(f"  {name:18} {design['rms_pp']:.2f}")
    print("Half-sample precision check passed?", "yes" if audit["passes"] else "no")


def sampling(panels=("prices", "strength")):
    """Repeat both screening decisions. The full game was run to check the estimates."""
    from . import remaining, stopping

    titles = {
        "prices": "Ten retries with median vs full direct, 0.20.0",
        "strength": "Ten retries at upper quartile vs median, 0.20.1",
    }
    print("Paired requests. All fits ran to check these possible savings.")
    print("Error and changes are in percentage points at raw 1x.")
    for key in panels:
        looks = stopping.evaluate(DATA, key)
        audit = remaining.evaluate(DATA, key)
        full = looks["full_pp"]
        require(full == audit["full_pp"], "different comparison")
        size = looks["pairs"] + looks["saved"]
        print(f"\n{titles[key]} · {size} requests · full change {full:+.2f}")
        print("Two planned looks")
        for step in looks["looks"]:
            lo, hi = step["interval_pp"]
            print(
                f"  {step['paired_requests']} pairs   {step['estimate_pp']:+.2f}  "
                f"[{lo:+.2f}, {hi:+.2f}]  {'stop' if step['stop'] else 'continue'}"
            )
        print("Bound remaining changes    Paid    Mean cost   Estimate    Error")
        for order, label in (
            ("uniform", "Uniform"),
            ("uncertainty", "Earlier priority"),
            ("proposed", "Predict disagreement"),
        ):
            row = audit["designs"][order]
            value = row["estimate_pp"]
            print(
                f"  {label:22} {row['pairs']:5} {row['expected_pairs']:12.2f}"
                f" {value:+10.2f} {value - full:+8.2f}"
            )
        print("Cost and precision check passed?", "yes" if audit["passes"] else "no")


def stream_prices():
    """Refit and check the prices, all 64+64 tests and paired predictions."""
    from .. import archive
    from . import pilot, stream_readout

    print("Checking the stopped collections and 0.20.1 game filters...", flush=True)
    data = stream_readout.calculate(DATA, DATA)
    require(data == archive.read(DATA / "stream.json"), "different price results")
    game = data["stock"]
    print("Success on both the drawings and the new photographic shapes")
    print(
        f"{'Treatment':24} {'Renders':>7} {'Short':>6} {'Fast':>6} {'Game':>6} {'Total':>6}"
    )
    for name, price in data["costs"].items():
        a, b = (data[model]["totals"][name]["joint"] for model in forecast.LEARNERS)
        print(
            f"{name:24} {price['mean']:7.2f} {price['short']:6} {a:6} {b:6} {price['n']:6}"
        )
    print("The stopped top six minus each control, in percentage points")
    for key, row in {**game["price_tests"], **game["ranking_tests"]}.items():
        joint = row["joint"]
        lo, hi = joint["interval_pp"]
        ok = game["ordered_passes"].get(key, game["ranking_passes"])
        print(
            f"{key:16} {joint['wins']:3} wins {joint['losses']:3} losses "
            f"{joint['difference_pp']:+6.2f} [{lo:+.2f}, {hi:+.2f}]   "
            f"{'passed' if ok else 'no credit'}"
        )
    print("Game minus cheap prediction, with paired intervals")
    for key, entry in data["predictions"].items():
        for method, r in entry["models"].items():
            d = r["game_minus_estimate"]
            lo, hi = d["interval_pp"]
            print(
                f"{key:16} {method:10} {d['difference_pp']:+6.2f} [{lo:+.2f}, {hi:+.2f}] "
                f"{'inside' if r['within_five_points'] else 'outside'} +/-5 points"
            )
    print("Game minus 40-fit pilot, resampling both pilot and requests", flush=True)
    small = pilot.evaluate(DATA)
    require(small == archive.read(DATA / "pilot.json"), "different pilot result")
    for key, check in small["comparisons"].items():
        lo, hi = check["interval_pp"]
        print(
            f"{key:16} {check['conditional']['difference_pp']:+6.2f} "
            f"[{lo:+.2f}, {hi:+.2f}]   "
            f"{check['right_on_changes']}/{check['changed']} changes called"
        )
    print("All three changes inside +/-5 points with both intervals?", small["passes"])


def location():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .. import archive
    from . import (
        dispute_readout,
        mode_game,
        mode_readout,
        region,
        region_readout,
        six_readout,
    )

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        data = region_readout.evaluate(folder, DATA)
        six_readout.evaluate(folder, DATA)
        transfer = archive.read(folder / "six.json")
        budget = mode_readout.evaluate(folder, DATA)
        extended = dispute_readout.evaluate(folder, DATA)
        for tag in ("region", "six", "modes", "dispute"):
            for name in (tag + ".csv", tag + ".json"):
                require(
                    (folder / name).read_bytes() == (DATA / name).read_bytes(),
                    f"different results in {name}",
                )
    print(
        "Joint successes on 160 requests. Wrong counts a partner pass on either bank."
    )
    print(f"{'Method':16} {'Fast':>6} {'Game':>6} {'Wrong':>6}")
    for key in region.ARMS:
        fast = data["fast"]["counts"][key]
        game = data["stock"]["counts"][key]
        print(f"{key:16} {fast['joint']:6} {game['joint']:6} {game['wrong']:6}")
    print("Change in game successes in percentage points with paired 95% intervals")
    for key, r in data["stock"]["comparisons"].items():
        lo, hi = r["interval_pp"]
        print(f"{key:24} {r['difference_pp']:+6.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("Both gain discrepancies inside +/-5 points?", data["prediction"]["passes"])
    print(
        "Did using the six lengths transfer to the two original edits?",
        transfer["passes"],
    )
    print("Two competing regions on 320 new requests")
    print(
        f"{'Method':16} {'Fast':>6} {'Game':>6} {'Wrong':>6} {'Checks':>7} {'Max':>5}"
    )
    for arm in mode_game.ARMS:
        fast = budget["predicted"]["totals"][arm]
        game = budget["stock"]["totals"][arm]
        cost = budget["costs"].get(arm, {})
        print(
            f"{arm:16} {fast['joint']:6} {game['joint']:6} {game['wrong']:6} "
            f"{cost.get('reviews', 0):7} {cost.get('max_reviews', 0):5}"
        )
    for arm in ("group", "minority"):
        key = arm + "_vs_full"
        c = budget["stock"]["comparisons"][key]
        lo, hi = c["interval_pp"]
        print(
            f"{arm} vs full review {c['difference_pp']:+.2f} points "
            f"[{lo:+.2f}, {hi:+.2f}]. Meets all criteria? {budget['decision'][key]}"
        )
    print(
        "Forecast within five points on the original two comparisons?",
        budget["accuracy"]["passes"],
    )
    print("On the two minority comparisons?", budget["accuracy"]["secondary_passes"])
    print("Expected changes with an extended review at 90% accuracy")
    for n in (9, 3, 1):
        x = extended["estimates"][f"{n}/90"]["stock"]
        a, b = x["five"], x["nine"]
        print(
            f"{n} distinct readers  Joint {a['joint']:.2%} to {b['joint']:.2%}   "
            f"Wrong {a['wrong']:.2%} to {b['wrong']:.2%}   "
            f"Checks {a['reviews']:.2f} to {b['reviews']:.2f}"
        )
    print("Met the separate nine-question criteria?", extended["passes"]["stock"])


def moonprint():
    """Check the three-reader panels and preserve both definitions of success."""
    from .. import archive
    from . import donor_check, print_agreement, transfer_readout

    checks = print_agreement.evaluate(DATA)
    donor = donor_check.evaluate(DATA)
    moved = transfer_readout.evaluate(DATA)
    for name, result in (
        ("print-agreement", checks),
        ("donors", donor),
        ("transfer", moved),
    ):
        require(
            result == archive.read(DATA / (name + ".json")), f"different {name} score"
        )
    print("Six colors at 1x, useful by majority on each bank")
    for bank, summary in checks.items():
        counts = summary["methods"]
        game = counts["approved"]["majority"]
        ridge = counts["fast_approved"]["majority"]
        print(
            f"{bank:8} game {game}/64, ridge {ridge}/64, "
            f"disagreements {summary['majority_disagreements']}/64 "
            f"(95% one-sided upper bound {100 * summary['upper95']:.2f}% under independence)"
        )
    print("Passed the six-color test including reference fidelity?", donor["passes"])
    print("Learn on charts and apply on archived Anima outputs")
    for name, stats in moved["fits"].items():
        n = moved["visual"]["counts"][name]["useful"]
        print(f"{name:15} {stats['working']}/{len(stats['fits'])} fits, {n}/64 useful")
    print("Passed the transfer comparison?", moved["decision"]["passes"])


def prints():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .. import archive
    from . import (
        chroma_readout,
        distill_readout,
        positive_readout,
        repeat_prints,
        subjects,
    )

    require(
        repeat_prints.evaluate(DATA) == archive.read(DATA / "repeat-prints.json"),
        "different results on repeated displays",
    )

    with TemporaryDirectory() as directory:
        out = Path(directory)
        for name, module in (
            ("positive", positive_readout),
            ("distill", distill_readout),
        ):
            module.audit(out, DATA)
            audit = name + "-audit.json"
            require(
                (out / audit).read_bytes() == (DATA / audit).read_bytes(),
                "different print audit",
            )
            ratings = archive.read(out / audit)
            results = archive.read(DATA / f"{name}.json")
            key = "first" if name == "positive" else "games"
            print(
                "Direct, one attempt" if name == "positive" else "Trained, three seeds"
            )
            print(
                f"{'Method':28} {'Sepia':>7} {'Cyan':>7} {'Useful sepia':>13} {'Useful cyan':>12}"
            )
            for arm in results["all"][key]:
                counts = []
                seen = []
                for e in ("sepia", "cyan"):
                    v = results["styles"][e][key][arm]
                    counts.append(
                        f"{v['visible']}/{v['attempts' if name == 'positive' else 'requests']}"
                    )
                    seen.append(
                        str(ratings["visual"]["styles"][e][arm]["useful"]) + "/32"
                    )
                print(
                    f"{arm:28} {counts[0]:>7} {counts[1]:>7} {seen[0]:>13} {seen[1]:>12}"
                )
            decision = ratings["decision"]
            print(
                "Passed the 64 and 32 render checks?",
                decision["passes"],
                decision["suffix_passes"],
            )
        colors = chroma_readout.evaluate(out, DATA)
        require(colors == archive.read(DATA / "chroma.json"), "different chart results")
        print("Balanced charts, number of passes per 12 trials on new seeds")
        for effect, style in colors["styles"].items():
            for label, record in style["targets"].items():
                scores = record["scores"]
                learned = scores["balanced"]
                print(
                    f"{effect:6} {label:6} Supplied curve {learned['faithful']:2}   "
                    f"Reference shade {scores['original']['visible']:2} original "
                    f"{learned['visible']:2} balanced {scores['transfer']['visible']:2} silver"
                )
        for tag, ok in colors["decision"].items():
            print(f"{tag.replace('_', ' ')}? {ok}")
        latest = subjects.numerical(out, DATA)
        seen = subjects.audit(out, DATA)
        require(
            latest == archive.read(DATA / "subjects.json")
            and seen == archive.read(DATA / "subjects-audit.json"),
            "different new subject results",
        )
        print("Each new subject seen once per method and tint")
        for e, v in seen["styles"].items():
            shade = latest["styles"][e]["methods"][subjects.SHORT]["working"]
            count = v["counts"][subjects.SHORT]["passing"]
            print(
                f"{e:6} 32 positives  Shade {shade}/4  Useful {count}/64  "
                f"Lost vs 64 positives {v['lost']}/64  "
                f"Disagreed with chart {v['disagreements']}/64"
            )
        print("Met the appearance criteria at half price?", seen["passes"])
        print("Preserved game judgments?", seen["predicts"])
    moonprint()


def teaching_check():
    """Check the new fields, forecasts, exported fits and paired comparisons on CPU."""
    import tempfile
    from pathlib import Path

    from .. import archive
    from . import correction_study, length_forecast, relative, strength_search
    from . import recovery_readout as audit

    print(
        "Recreating the demonstration choice from the calibration fits...", flush=True
    )
    decision = relative.design(DATA)
    require(
        decision == archive.read(DATA / relative.LOCK), "different demonstration choice"
    )
    result = relative.summarize(
        DATA,
        *relative.winner(DATA),
        archive.read(DATA / relative.CHECK),
        relative.EXTRA,
    )
    require(
        result == archive.read(DATA / "relative-validation.json"), "different controls"
    )
    print(
        "Selected",
        decision["method"],
        "at training length",
        decision["length"],
        flush=True,
    )
    print(
        "Replaying 480 paired requests on drawings and the third photographic bank...",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        audit.evaluate(out, DATA)
        print("Checking the extra length forecast and early inspections...", flush=True)
        length_forecast.predict(out, DATA)
        length_forecast.evaluate(out, DATA)
        correction_study.plan(out, DATA)
        correction_study.evaluate(out, DATA)
        print("Rechecking 13 strengths at both prices...", flush=True)
        search = strength_search.develop(DATA)
        require(search == archive.read(DATA / strength_search.FILE), "strength search")
        print("Chosen factor", search["factor"], "qualifies?", search["qualifies"])
        for name in (
            "recovery-weights.csv",
            "recovery.csv",
            "recovery-estimates.csv",
            "recovery.json",
            length_forecast.FILE,
            "length-forecast.json",
            correction_study.FILE,
            "corrections.json",
        ):
            require(
                (out / name).read_bytes() == (DATA / name).read_bytes(),
                f"changed {name}",
            )
        panels = archive.read(out / "recovery.json")
        extra = archive.read(out / "length-forecast.json")
        costs = archive.read(out / "corrections.json")
    for name, study in panels.items():
        print(name)
        print(
            "Plan              Renders  Graded Location  Drawings  Photos  Both  Wrong"
        )
        for arm, x in study["counts"].items():
            print(
                f"{arm:17} {x['mean']:7.2f} {x['mean_targeted']:7.2f} {x['mean_location_checks']:8.2f} {x['drawings']:9} {x['photos']:7} {x['joint']:5} {x['wrong']:6}"
            )
        for arm, x in study["paid_vs"].items():
            y = x["metrics"]["joint"]
            print(
                f"Paid vs {arm:12} {y['difference_pp']:+.2f} points {y['interval_pp']}"
            )
        print("Exact controls before and after", study["old_clean"], study["new_clean"])
        print("Gain credited?", study["gained"], "Saving credited?", study["saving"])
        print(
            "Applied directly, joint passes",
            study["estimates"]["counts"]["paid"]["joint"],
        )
        print("Can skip training on this map?", study["training"]["paid"]["can_skip"])
        if study["direction"] is not None:
            print("Top six credited?", study["direction"])
        for method, x in {**study["forecasts"], "length": extra[name]}.items():
            z = x["paid_vs"]["fixed_paid"]
            print(
                f"{method} forecast {z['forecast_pp']:+.2f} points. Error within five points? {z['within_five_points']}"
            )
        for method in correction_study.RULES:
            trial = costs[f"{name}/fixed_paid/{method}"]
            print(
                f"{method} audit used {trial['with_calibration']}/{trial['complete_cost']} fits including calibration."
                f" Estimate {trial['estimate_pp']:+.2f} points, error {trial['error_pp']:+.2f}."
            )


def reduction():
    """Compare the adjusted target with the unmodified map at both prices."""
    import tempfile
    from pathlib import Path

    from .. import archive
    from . import scale_check
    from . import strength_trial as trial

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        print(
            "Checking the new 320 requests at two strengths and two prices...",
            flush=True,
        )
        trial.plan(out, DATA)
        trial.evaluate(out, DATA)
        scale_check.inputs(out, DATA)
        scale_check.evaluate(out, DATA)
        for f in (scale_check.FILE, "scaling.csv", "scaling.json"):
            require((out / f).read_bytes() == (DATA / f).read_bytes(), f"changed {f}")
        shortcuts = archive.read(out / "scaling.json")
        for suffix in ("-plan.csv", "-weights.csv", "-estimates.csv", ".csv", ".json"):
            f = trial.TAG + suffix
            require((out / f).read_bytes() == (DATA / f).read_bytes(), f"changed {f}")
        result = archive.read(out / (trial.TAG + ".json"))
    print("Method         Renders  Direct  Game  Wrong")
    for arm in trial.ARMS:
        row = result["counts"][arm]
        direct = result["estimates"]["counts"][arm]["joint"]
        print(
            f"{arm:15} {row['mean']:6.2f} {direct:7} {row['joint']:5} {row['wrong']:6}"
        )
    for k, t in result["contrasts"].items():
        y = t["metrics"]["joint"]
        print(f"{k:15} {y['difference_pp']:+.2f} points {y['interval_pp']}")
    print("Common reduction?", result["common_reduction"])
    print("Cheaper plan preserved quality?", result["saving"])
    for key, row in shortcuts.items():
        print(
            f"Scaling {key} gave {row['all_four']}/320 matching decisions. Usable? {row['usable']}"
        )
    for name, model in result["forecasts"].items():
        q = model["errors"]["full95/full"]
        print(
            f"{name} forecast {q['forecast_pp']:+.2f} points. Within five? {q['within_five_points']}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reduction",
        action="store_true",
        help="Check 95% teaching strength on 320 paired requests at two prices.",
    )
    mode.add_argument(
        "--recovery",
        action="store_true",
        help="Check the demonstration choice and replay 480 paired requests on six effects.",
    )
    mode.add_argument(
        "--location",
        action="store_true",
        help="Check four location tests, transfer to two earlier edits and the five-review limit.",
    )
    mode.add_argument(
        "--prints",
        action="store_true",
        help="Replay print estimates, six-color agreement and transfer to Anima.",
    )
    mode.add_argument(
        "--stream",
        action="store_true",
        help="Check stopping at 24 or more starts on drawings and photographs.",
    )
    mode.add_argument(
        "--sampling",
        action="store_true",
        help="Check both partial audits against all paid game outcomes.",
    )
    mode.add_argument(
        "--strength",
        action="store_true",
        help="Check teacher strength on the new 320-request 0.20.1 panel.",
    )
    mode.add_argument(
        "--prices",
        action="store_true",
        help="Use the fresh 160 requests instead of the 240-request ranking test.",
    )
    parser.add_argument(
        "--release",
        choices=("0.20.0", release.VERSION),
        help="ParticleGAN version used for the stored game fits.",
    )
    args = parser.parse_args(argv)
    if args.reduction:
        if args.release == "0.20.0":
            parser.error("the teaching strength reduction test used 0.20.1 exclusively")
        return reduction()
    if args.recovery:
        if args.release == "0.20.0":
            parser.error("the new demonstration tests used 0.20.1 exclusively")
        return teaching_check()
    if args.location:
        if args.release == "0.20.0":
            parser.error("the four location tests used 0.20.1 exclusively")
        return location()
    if args.prints:
        if args.release == release.VERSION:
            parser.error("the print comparisons used 0.20.0 exclusively")
        return prints()
    if args.stream:
        if args.release == "0.20.0":
            parser.error("the early collection panel used 0.20.1 exclusively")
        return stream_prices()
    if args.sampling:
        if args.release:
            parser.error("the two screening comparisons use different releases")
        return sampling()
    if args.strength and args.release == "0.20.0":
        parser.error("the strength panel used 0.20.1 exclusively")
    version = args.release or (release.VERSION if args.strength else "0.20.0")
    print(
        f"Refitting fast models and rescoring saved ParticleGAN {version} filters on drawings...",
        flush=True,
    )
    if args.strength:
        strength()
    else:
        run(args.prices, version)


if __name__ == "__main__":
    main()
