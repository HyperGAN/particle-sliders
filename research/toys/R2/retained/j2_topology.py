"""Check question topology within roles in actual comparisons, including missing links."""

from collections import defaultdict


class Comparisons:
    def __init__(self):
        self.groups = defaultdict(
            lambda: defaultdict(lambda: {"digests": set(), "missing": 0, "linked": 0})
        )

    def add(self, run, role, digests):
        group = self.groups[run][role]
        keys = set(digests)
        if len(keys) == 1:
            group["linked"] += 1
            group["digests"].update(keys)
        else:
            # Multiple possible receipts do not identify the question actually used.
            group["missing"] += 1

    def report(self):
        mixed, incomplete, complete = [], [], []
        for run, roles in sorted(self.groups.items()):
            for role, data in sorted(roles.items()):
                row = {
                    "run": run,
                    "role": role,
                    "linked": data["linked"],
                    "missing": data["missing"],
                    "digests": sorted(data["digests"]),
                }
                if len(row["digests"]) > 1:
                    mixed.append(row)
                if row["missing"]:
                    incomplete.append(row)
                elif len(row["digests"]) == 1:
                    complete.append(row)
        return {"mixed": mixed, "incomplete": incomplete, "complete": complete}
