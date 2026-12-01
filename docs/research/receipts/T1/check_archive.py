"""Check the pinned removal proposal for references from surviving files."""

import ast
import csv
import posixpath
import re
import subprocess
from collections import defaultdict
from pathlib import Path

PIN = "9c43637873c36b17a7628896533237c5ef0f05a6"
MANIFEST = Path(__file__).with_name("archive-proposal.tsv")
PATH = re.compile(r"(?<![\w./-])[\w./-]+\.(?:py|md|json|ya?ml|png|service|sh)\b")
DOTTED = re.compile(r"\banalysis(?:\.[a-zA-Z_]\w*)+")
URL = re.compile(r"https?://[^\s<>\x22'`)]+")


def referenced_files(all_paths, owned):
    """Index references once, including documentation, captured commands and source hashes."""
    by_name = defaultdict(set)
    for path in all_paths:
        by_name[posixpath.basename(path)].add(path)

    directories = defaultdict(set)
    for path in owned:
        folder = posixpath.dirname(path)
        while folder:
            directories[folder].add(path)
            folder = posixpath.dirname(folder)

    def directory_inputs(token, source, recursive):
        value = token.split("#", 1)[0].rstrip("/")
        if not value or "://" in value or value in ("analysis", "tests", "docs", "scratchpad"):
            return set()
        folders = (value, posixpath.normpath(posixpath.join(posixpath.dirname(source), value)))
        kept = set()
        for folder in folders:
            if folder not in directories:
                continue
            files = directories[folder]
            if recursive:
                kept.update(files)
            else:
                # A prose directory reference still resolves when an index or
                # member survives. It does not require every historical study.
                candidates = [folder + "/README.md", folder + "/__init__.py"]
                kept.add(next((p for p in candidates if p in files), min(files)))
        return kept

    def resolve(token, source):
        base = posixpath.dirname(source)
        candidates = {posixpath.normpath(posixpath.join(base, token)), posixpath.normpath(token)}
        if token.startswith("/") or not (candidates & all_paths):
            for prefix in ("analysis/", "tests/", "docs/", "scratchpad/"):
                if prefix in token:
                    candidates.add(prefix + token.rsplit(prefix, 1)[1])
        found = candidates & all_paths
        if not found and "/" not in token:
            # A bare script in a recipe may be called after cd or sys.path
            # modification. Keep every matching candidate when ambiguous.
            found = by_name.get(token, set())
        return found & owned

    def unpin(match):
        url = match.group()
        for kind in ("blob", "tree", "raw"):
            for branch in ("main", "develop"):
                prefix = f"https://github.com/HyperGAN/particle-sliders/{kind}/{branch}/"
                if url.startswith(prefix):
                    return " " + url[len(prefix):] + " "
        return " "

    indexed = defaultdict(dict)
    # Use the single Git object stream so the review needs no extra checkout or network.
    sources = sorted(all_paths)
    stream = subprocess.check_output(["git", "cat-file", "--batch"],
                                     input="".join(f"{PIN}:{p}\n" for p in sources).encode())
    pos = 0
    for source in sources:
        end = stream.index(b"\n", pos)
        size = int(stream[pos:end].split()[-1])
        raw = stream[end + 1:end + 1 + size]
        pos = end + size + 2
        if b"\x00" in raw:
            continue
        body = raw.decode(errors="replace")
        for i, line in enumerate(body.splitlines(), 1):
            line = URL.sub(unpin, line)
            # A linked subdirectory can supply data to a loader via a glob or
            # a reader browsing a documented study. Protect its tracked inputs.
            targets = re.findall(r"\]\(([^)]+)\)", line)
            targets += re.findall(r"""['"`]((?:analysis|tests|docs|scratchpad)/[\w./-]+)['"`]""", line)
            for target in targets:
                # Two checkpoint writers join a base directory with a literal
                # list of filenames. Those exact files form the source stamp.
                quoted = re.escape(target)
                join = re.search(r"""['"]""" + quoted + r"""['"]\s*/\s*(\w+)\s+for\s+\1\s+in\s+([\[(][^\])]+[\])])""", line)
                if source.endswith(".py") and join:
                    children = ast.literal_eval(join[2])
                    for name in children:
                        for dest in resolve(posixpath.join(target, name), source):
                            indexed[source].setdefault(dest, i)
                    continue
                code_literal = source.endswith((".py", ".sh")) and re.search(
                    r"""['"]""" + quoted + r"""['"]""", line)
                for dest in directory_inputs(target.strip("<>"), source, code_literal):
                    indexed[source].setdefault(dest, i)
            tokens = PATH.findall(line)
            for dotted in DOTTED.findall(line):
                module = dotted.replace(".", "/")
                tokens.extend([module + ".py", module + "/__init__.py"])
            for token in tokens:
                for dest in resolve(token, source):
                    indexed[source].setdefault(dest, i)
        if source.endswith(".py"):
            try:
                tree = ast.parse(body)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(node, ast.Import):
                    names = [alias.name.replace(".", "/") for alias in node.names]
                else:
                    module = (node.module or "").replace(".", "/")
                    prefix = "../" * max(0, node.level - 1)
                    names = [prefix + module] + [posixpath.join(prefix + module, a.name) for a in node.names]
                for name in names:
                    for suffix in (".py", "/__init__.py"):
                        for dest in resolve(name + suffix, source):
                            indexed[source].setdefault(dest, node.lineno)
    return indexed


def audit():
    rows = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    owned = {r["path"] for r in rows}
    proposed = {r["path"] for r in rows if r["decision"] == "propose"}
    paths = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", PIN],
                                        text=True).splitlines())
    assert len(rows) == len(owned) and owned <= paths
    graph = referenced_files(paths, owned)
    for source in sorted(paths - proposed):
        for dest, line in sorted(graph[source].items()):
            if dest in proposed:
                yield source, line, dest


if __name__ == "__main__":
    hits = list(audit())
    for source, line, dest in hits:
        print(f"{source}:{line} references {dest}")
    if hits:
        raise SystemExit(1)
    print("All named legacy file references from surviving snapshot files resolve outside the removal list.")
