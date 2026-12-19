import unittest

from routing_pass import candidates, fingerprint, reviewed_non_papers, transfers


def pull(number, ref, sha="a", body="", base="develop"):
    return {"number": number, "head": {"ref": ref, "sha": sha},
            "base": {"ref": base, "sha": "c"}, "body": body}


class RoutingTests(unittest.TestCase):
    def test_non_paper_review_only_covers_its_pr_head_and_target(self):
        reviews = [{"pr": 447, "head_sha": "a", "base_ref": "main"}]
        for pr, expected in (
            (pull(447, "maintenance", sha="a", base="main"), {447}),
            (pull(447, "maintenance", sha="b", base="main"), set()),
            (pull(447, "maintenance", sha="a", base="develop"), set()),
            (pull(448, "maintenance", sha="a", base="main"), set()),
        ):
            with self.subTest(pr=pr):
                self.assertEqual(reviewed_non_papers([pr], reviews), expected)

    def test_scope_and_changed_heads(self):
        prs = [pull(407, "old"), pull(409, "reviewed"), pull(410, "new-head"), pull(411, "handoff"),
               pull(413, "goal/coordinator"), pull(414, "new"), pull(415, "inventoried")]
        rows = [dict(pr="409"), dict(pr="410")]
        saved = {409: fingerprint(prs[1]), 410: fingerprint(pull(410, "new-head", "b"))}
        self.assertEqual(candidates(prs, {415: "R1"}, rows, saved), ([414], [410]))
        changed = [pull(409, "reviewed", body="edited header"), pull(410, "new-head", "b", base="main")]
        self.assertEqual(candidates(changed, {}, rows, saved), ([], [409, 410]))

    def test_last_owner_and_duplicate_decisions(self):
        def source(owner, target):
            return (owner, "a" * 40, dict(id=f"{owner}-20", pr=20, workstream=owner,
                                         disposition="reassign", reassign=target))
        sources = [source("R1", "R2"), source("R2", "R3")]
        changes = list(transfers({20: "R1"}, [], reversed(sources)))
        self.assertEqual([c[:2] for c in changes], [(20, "R2"), (20, "R3")])
        rows = [dict(pr=n, owner=t, reason=r) for n, t, r in changes]
        self.assertEqual(list(transfers({20: "R1"}, rows, sources)), [])
