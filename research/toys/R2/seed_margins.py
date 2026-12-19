"""Independent per-seed and mean evaluation of a failing five-seed extension.

Feed the source test for #255, #271 or #299 and an output JSON path. The
three-seed loop is replaced; the mean cost identity compares mean integer counts. Each assertion runs once per seed; for the mean it sees
the arithmetic mean of each experiment readout across the same five seeds.
"""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import torch


class SingleSeed(ast.NodeTransformer):
    def visit_Assert(self, node):
        # A query-count identity compares integer counts on each seed. Its mean
        # compares mean counts on both sides; truncating a mean count loses a fraction.
        expected = (
            "r['gate_queries_fact'] == int(r['factadd_changed'] * r['n_correct'])"
        )
        if ast.unparse(node.test) == expected:
            joined = node.test.comparators[0]
            node.test.comparators[0] = ast.IfExp(
                test=ast.Name(id="checking_mean", ctx=ast.Load()),
                body=ast.Name(id="mean_fact_changes", ctx=ast.Load()),
                orelse=joined,
            )
        return self.generic_visit(node)

    def visit_For(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == "seed":
            literal = isinstance(node.iter, ast.Tuple) and tuple(
                ast.literal_eval(node.iter)
            ) == (0, 1, 2)
            named = isinstance(node.iter, ast.Name) and node.iter.id == "SEEDS"
            if literal or named:
                node.iter = ast.Tuple(
                    elts=[ast.Name(id="selected_seed", ctx=ast.Load())], ctx=ast.Load()
                )
        return self.generic_visit(node)


def mean_result(rows):
    exemplar = rows[0]
    if isinstance(exemplar, dict):
        return {key: mean_result([r[key] for r in rows]) for key in exemplar}
    if isinstance(exemplar, tuple):
        return tuple(mean_result(list(values)) for values in zip(*rows))
    return np.mean(rows, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src = ast.parse(args.test_file.read_text())
    tests = [
        node.name
        for node in src.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    for node in src.body:
        if isinstance(node, ast.FunctionDef) and node.name in tests:
            SingleSeed().visit(node)
    code = compile(ast.fix_missing_locations(src), str(args.test_file), "exec")
    scope = {"__name__": "r2_seed_audit", "__file__": str(args.test_file)}
    exec(code, scope)  # noqa: S102 -- executes the same reviewed local test as pytest
    torch.set_num_threads(1)
    results = {}
    for seed in [0, 1, 2, 3, 4, "mean"]:
        scope["selected_seed"] = seed if seed != "mean" else 0
        scope["checking_mean"] = seed == "mean"
        if seed == "mean" and "gate_queries_fact" in results["0"]["readout"]:
            reads = [results[str(i)]["readout"] for i in range(5)]
            scope["mean_fact_changes"] = np.mean(
                [int(r["factadd_changed"] * r["n_correct"]) for r in reads]
            )
        if seed == "mean":
            for name in ("run_seed", "run_capability_seed", "run_judge", "run_pair"):
                if name in scope:
                    original = scope[name]

                    def averaged(ignored, *args, _f=original, **kwargs):
                        return mean_result([_f(s, *args, **kwargs) for s in range(5)])

                    scope[name] = averaged
        failures = {}
        for test in tests:
            try:
                scope[test]()
            except AssertionError as exc:
                trace = exc.__traceback__
                while trace.tb_next:
                    trace = trace.tb_next
                line = args.test_file.read_text().splitlines()[trace.tb_lineno - 1]
                failures[test] = str(exc) or line.strip()
        # These three extensions expose all asserted measurements through a single seed-only function.
        experiment = scope.get("run_pair") or scope.get("run_seed")
        raw = experiment(scope["selected_seed"])
        results[str(seed)] = {"tested": len(tests), "failed": failures, "readout": raw}
    args.output.write_text(
        json.dumps(
            results, indent=2, sort_keys=True, default=lambda value: value.tolist()
        )
        + "\n"
    )
    print(json.dumps(results, sort_keys=True, default=lambda value: value.tolist()))


if __name__ == "__main__":
    main()
