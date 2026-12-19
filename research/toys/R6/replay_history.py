"""Run one historical PR test and retain its actual per-seed return values.

Run in the appropriate checkout and installed environment. Supply the original
test file, a metrics output path and then pytest options (such as --junitxml).
Use --five-seeds on a three-seed file to extend its original seed loops.
"""
import argparse
from functools import wraps
import json
from pathlib import Path

import pytest


def summarize(pr, value):
    if pr == 282:
        near = [row for row in value["rows"] if row["lam"] in (0.25, 0.5)]
        return {**{key: sum(row[key] for row in near) / len(near)
                   for key in near[0] if key != "lam"}, "correlation": value["corr"]}
    return value


class Observe:
    def __init__(self, pr):
        self.pr = pr
        self.metrics = {}

    def pytest_collection_modifyitems(self, items):
        module = items[0].module
        name = {341: "_run_seed", 402: "_pool", 403: "_run"}.get(self.pr, "run_seed")
        original = getattr(module, name)

        @wraps(original)
        def observe(seed, *args):
            value = original(seed, *args)
            key = ",".join(str(part) for part in (seed, *args))
            self.metrics[key] = summarize(self.pr, value)
            return value

        setattr(module, name, observe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pr", type=int)
    parser.add_argument("test", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--five-seeds", action="store_true")
    parser.add_argument("--remove-guard", action="store_true")
    args, options = parser.parse_known_args()
    test = args.test
    if args.five_seeds or args.remove_guard:
        import ast
        import tempfile

        source = test.read_text()
        if args.five_seeds:
            assert "for seed in (0, 1, 2):" in source
            source = source.replace("for seed in (0, 1, 2):", "for seed in range(5):")
            if args.pr == 311:
                # The historical lookup tables have no entries for new seeds.
                source = source.replace('for name in CALIB_ARMS:\n            assert',
                                        'for name in (CALIB_ARMS if seed < 3 else ()):\n            assert')
                source = source.replace('assert gstar == GSTAR_TABLE', 'assert rec["seed"] >= 3 or gstar == GSTAR_TABLE')
        if args.remove_guard:
            guard = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "_empf_recipe")
            lines = source.splitlines(keepends=True)
            lines[guard.lineno - 1:guard.end_lineno] = ["def _empf_recipe():\n    pass\n"]
            source = "".join(lines)
        temporary = tempfile.TemporaryDirectory(prefix="R6-replay-")
        test = Path(temporary.name) / test.name
        test.write_text(source)
    observer = Observe(args.pr)
    code = pytest.main(["-q", "-s", "-rs", "-p", "no:cacheprovider", str(test), *options], plugins=[observer])
    args.metrics.write_text(json.dumps(observer.metrics, sort_keys=True, allow_nan=False) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
