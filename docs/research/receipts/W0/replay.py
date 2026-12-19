"""Replay the W0 evidence against recorded Git objects from the central checkout.

Fetch central main, develop, #335, the heads in develop-prs.tsv and the
handoff commit before replay. For pins, supply a directory with shallow
product clones containing the commits in cc642ac-pins.txt. See the journal.
"""

import argparse
import csv
import io
import json
import re
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = "d15f2aeea85d0f5f3c2d63043b98b4271feacf74"
DEVELOP = "61878caddeb626fbe77def072051276b7b1f92a1"
HANDOFF = "abffb064f9263393e908577e3cdc576916cfff4e"
ENGINE = "cc642acb55c3db5826222fd494539fe1944a4fa0"
ADOPTION = "885e3c0074affa8de4ccd182a36c5a431459ea4f"
CORE = "packages/particle-sliders-core"


def git(*args, cwd=None, expect=(0,)):
    result = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)
    if result.returncode not in expect:
        raise RuntimeError(f"{args}: exit {result.returncode}: {result.stderr}")
    return result


def out(*args):
    return git(*args).stdout.strip()


def pins(commit):
    project = tomllib.loads(out("show", f"{commit}:{CORE}/pyproject.toml"))["project"]
    pg, = (dep for dep in project["dependencies"] if dep.startswith("particlegan=="))
    return [project["version"], pg]


def develop(sync_head):
    git("merge-base", "--is-ancestor", DEVELOP, sync_head)
    sync_tree = out("merge-tree", "--write-tree", DEVELOP, sync_head)
    assert sync_tree == out("rev-parse", sync_head + "^{tree}")
    inventory = out("show", f"{HANDOFF}:docs/handoff/inventory.tsv")
    assigned = {row["pr"]: row["owner"] for row in csv.DictReader(io.StringIO(inventory), delimiter="\t")
                if row["base"] == "develop" and row["pr"] != "373"}
    with (HERE / "develop-prs.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == len(assigned) == 119
    assert {row["pr"]: row["owner"] for row in rows} == assigned
    for row in rows:
        head = row["head_sha"]
        tree = out("merge-tree", "--write-tree", sync_head, head)
        if sync_head == MAIN:
            assert tree == row["merged_tree"], row["pr"]
        base = out("merge-base", sync_head, head)
        # Raw diffs include names, modes, before/after blob IDs and change types.
        original = out("diff", "--raw", "--no-renames", "--abbrev=40", base, head)
        rebased = out("diff", "--raw", "--no-renames", "--abbrev=40", sync_head, tree)
        assert original == rebased and len(rebased.splitlines()) == int(row["changed_paths"]), row["pr"]
    return dict(ahead=int(out("rev-list", "--count", f"{sync_head}..{DEVELOP}")),
                behind=int(out("rev-list", "--count", f"{DEVELOP}..{sync_head}")),
                develop_pins=pins(DEVELOP), main_pins=pins(sync_head), merge_tree=sync_tree,
                clean_prs=len(rows), a1=[int(r["pr"]) for r in rows if r["owner"] == "A1"])


def engine(product_clones):
    base = out("merge-base", MAIN, ENGINE)
    assert out("rev-list", "--count", f"{base}..{ENGINE}") == "1"
    git("merge-base", "--is-ancestor", ADOPTION, MAIN)
    changed = out("diff", "--name-only", base, ENGINE).splitlines()
    git("diff", "--quiet", ENGINE, ADOPTION, "--", *changed)
    result = git("merge-tree", "--write-tree", "--name-only", MAIN, ENGINE, expect=(1,))
    conflicts = result.stdout.split("\n\n", 1)[0].splitlines()[1:]
    products = set(re.findall(r"github.com/HyperGAN/([\w.-]+)", out("show", f"{MAIN}:docs/products.md")))
    with (HERE / "cc642ac-pins.txt").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == len(products) and {r["product"] for r in rows} == products
    matches = {}
    for row in rows:
        result = git("grep", "--threads=1", "-Il", "-F", "-e", ENGINE, "-e", ENGINE[:7], "-e", "pg012-engine",
                     row["commit"], "--", cwd=product_clones / row["product"], expect=(0, 1))
        paths = [line.split(":", 1)[1] for line in result.stdout.splitlines()]
        assert (",".join(paths) or "none") == row["matches"], row["product"]
        if paths:
            matches[row["product"]] = paths
    return dict(base=base, base_pins=pins(base), head_pins=pins(ENGINE), main_pins=pins(MAIN),
                adoption=ADOPTION, identical_at_adoption=len(changed), conflicts=conflicts,
                products_scanned=len(rows), matches=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pr", choices=["373", "335"])
    parser.add_argument("--sync-head", default=MAIN, help="Replay #373 against this commit of main")
    parser.add_argument("--product-clones", type=Path, default=Path.home() / "goal-clones" / "W0")
    args = parser.parse_args()
    metrics = develop(out("rev-parse", args.sync_head + "^{commit}")) if args.pr == "373" else engine(args.product_clones)
    print(json.dumps(metrics, sort_keys=True))
