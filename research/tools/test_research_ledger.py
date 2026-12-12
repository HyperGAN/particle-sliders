"""CLI checks on isolated ledgers and incoming submissions. Uses the standard library."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/research_ledger.py"


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "docs/research/ledger/R1.jsonl"
        self.path.parent.mkdir(parents=True)
        receipt = "docs/research/receipts/R1/12-head.json"
        self.dump(self.root / receipt, {"junit": {"tests": 1, "skipped": 0}})
        self.entry = {
            "id": "R1-12", "workstream": "R1", "pr": 12, "head_sha": "a" * 40,
            "claim": "The planted ordering holds.", "verdict": "proven", "seat": "collection",
            "admissibility": "admissible", "applications": ["image"], "disposition": "ledger_only",
            "pr_action": "close", "reproduced": {"at_head": "pass", "on_main": "not_run",
                "seeds": [0, 1, 2, 3, 4], "metric": "paired gap", "threshold": "positive on all seeds",
                "values": {"gap": [1] * 5}, "receipt": receipt}
        }
        self.dump(self.path, self.entry)

    @staticmethod
    def dump(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj) + "\n")

    def call(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=self.root,
                              capture_output=True, text=True)

    def test_valid(self):
        run = self.call("validate")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_invalid_fields_and_evidence(self):
        for field, invalid in (("claim", None), ("seat", "bad"), ("admissibility", "bad"),
                               ("verdict", "yes"), ("applications", ["film"]), ("disposition", "keep"),
                               ("pr_action", "keep_open"), ("reproduced.receipt", "missing.json"),
                               ("chain", {"depends_on": "12"}), ("sources", "R1-4"),
                               ("variant", "wrong status"), ("notes", {}),
                               ("workstream", "R2"), ("head_sha", "abc"), ("id", "incoming-20260101-toy")):
            with self.subTest(field=field):
                value = copy.deepcopy(self.entry)
                if field == "claim":
                    del value[field]
                elif field == "reproduced.receipt":
                    value["reproduced"]["receipt"] = invalid
                else:
                    value[field] = invalid
                self.path.write_text(json.dumps(self.entry) + "\n" + json.dumps(value) + "\n")
                run = self.call("validate")
                self.assertEqual(run.returncode, 1)
                self.assertIn("R1.jsonl:2:", run.stderr)
                self.assertNotIn("duplicate id", run.stderr)

    def test_distinct_run_receipts(self):
        r = self.entry["reproduced"]
        r.update(on_main="pass", receipts={"head": r["receipt"], "main": r["receipt"]})
        self.dump(self.path, self.entry)
        self.assertIn("distinct receipts", self.call("validate").stderr)
        r["receipts"]["main"] = r["receipt"].replace("head", "main")
        self.dump(self.root / r["receipts"]["main"], {"junit": {"tests": 1, "skipped": 1}})
        self.dump(self.path, self.entry)
        self.assertIn("skip-only", self.call("validate").stderr)

    def test_unvalidated_claim_can_have_a_measured_surrogate(self):
        self.entry.update(verdict="not_validated", notes="The simulator ran; native ranking remains unmeasured.")
        run = self.entry["reproduced"]
        main = "docs/research/receipts/R1/12-main.json"
        run.update(on_main="pass", receipts={"head": run["receipt"], "main": main})
        self.dump(self.root / main, {"junit": {"tests": 1, "skipped": 0}})
        self.dump(self.path, self.entry)
        self.assertEqual(self.call("validate").returncode, 0)
        self.entry["notes"] = ""
        self.dump(self.path, self.entry)
        self.assertIn("written reason", self.call("validate").stderr)
        self.entry["notes"] = "Native ranking remains unmeasured."
        del run["receipts"]["main"]
        self.dump(self.path, self.entry)
        self.assertIn("missing receipt", self.call("validate").stderr)

    def test_in_flight_pr_can_be_previewed_before_completion(self):
        self.entry.update(pr_action="keep_open", verdict="not_validated", notes="Replay pending.")
        self.entry["reproduced"].update(at_head="not_run", receipt=None)
        self.dump(self.path, self.entry)
        self.assertEqual(self.call("validate").returncode, 1)
        self.assertEqual(self.call("validate", "--in-flight").returncode, 0)
        self.assertEqual(self.call("render").returncode, 0)

    def test_administrative_supersession_without_successor_pr(self):
        self.entry.update(id="W0-335", workstream="W0", pr=335, disposition="superseded",
                          chain={"depends_on": [], "superseded_by": None},
                          notes="The shipped commit contains the change.")
        self.dump(self.path.with_name("W0.jsonl"), self.entry)
        self.assertEqual(self.call("validate").returncode, 0)

    def test_duplicate_id(self):
        with self.path.open("a") as f:
            print(json.dumps(self.entry), file=f)
        self.assertIn("R1.jsonl:2: duplicate id", self.call("validate").stderr)

    def test_incoming_receipt_and_location(self):
        folder = self.root / "research/incoming/20261201-toy"
        entry = folder / "entry.json"
        self.entry.update(workstream="incoming", id="incoming-20261201-toy", pr=None, head_sha=None,
                          pr_action="none")
        self.entry["reproduced"]["receipt"] = "receipt-head.json"
        self.dump(folder / "receipt-head.json", {"junit": {"tests": 1, "skipped": 0}})
        self.dump(entry, self.entry)
        run = self.call("validate", str(entry))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.dump(self.path, self.entry)
        self.assertEqual(self.call("validate", str(self.path)).returncode, 1)
        self.entry["reproduced"]["receipt"] = "docs/research/receipts/R1/12-head.json"
        self.dump(entry, self.entry)
        self.assertIn("receipt", self.call("validate", str(entry)).stderr)

    def test_render_counts_once_and_reads_boundary_question(self):
        e = copy.deepcopy(self.entry)
        e.update(id="R2-13", pr=13, workstream="R2", seat="judge", admissibility="needs_mikkel")
        self.dump(self.path.with_name("R2.jsonl"), e)
        journal = self.root / "docs/research/journal/R2.md"
        journal.parent.mkdir()
        journal.write_text("# R2\n\n- **asks:**\n"
                           "  - R2-130 Should the export change?\n"
                           "  - #130 Should a different gate change?\n"
                           "  - #13 Can this audit change the critic shape?\n"
                           "- **requests:**\n  - #13 W2 should regenerate the index.\n\n## Log\n")
        run = self.call("render")
        self.assertEqual(run.returncode, 0, run.stderr)
        first = self.path.with_name("README.md").read_text()
        self.assertEqual(first.count("| R1-12 |"), 1)
        self.assertEqual(first.count("| R2-13 |"), 1)
        self.assertIn("2 entries across 2 workstreams", first)
        self.assertIn("- R2-13 — #13 Can this audit change the critic shape?\n", first)
        self.assertNotIn("Should the export change?", first)
        self.assertNotIn("Should a different gate change?", first)
        self.assertNotIn("W2 should regenerate", first)
        self.assertEqual(self.call("render").returncode, 0)
        self.assertEqual(self.path.with_name("README.md").read_text(), first)
        journal.write_text("## asks:\n- R2-130 Should the export change?\n- #130 Should the gate change?\n")
        self.assertEqual(self.call("render").returncode, 0)
        index = self.path.with_name("README.md").read_text()
        self.assertIn("[R2 journal asks]", index)
        self.assertNotIn("Should the", index)


if __name__ == "__main__":
    unittest.main()
