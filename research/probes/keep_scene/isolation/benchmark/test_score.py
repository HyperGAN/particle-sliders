"""Metadata and submission-format checks. Run directly with standard Python."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score


class EntryTest(unittest.TestCase):
    def test_frozen_inventory(self):
        data = score.load("reference")
        methods = json.loads((score.HERE / "methods.json").read_text())
        for t in score.TASKS:
            self.assertEqual(set(score.records(t)) | {"off"}, set(methods))
            self.assertEqual(len(data[t]), 92)
            for key, item in data[t].items():
                self.assertEqual(item["label"], methods[key]["label"])
                self.assertTrue(methods[key]["implementation"])
                self.assertEqual(item["type"], methods[key]["kind"])

    def test_reference(self):
        a = score.example()
        self.assertEqual(score.validate(a), a)
        a["controls"] = {}
        with self.assertRaises(ValueError):
            score.validate(a)

    def test_independent(self):
        a = score.example()
        a["panel"] = "independent"
        with self.assertRaises(ValueError):
            score.validate(a)
        a["controls"] = {}
        for t in score.TASKS:
            data = score.records(t)
            a["controls"][t] = {k: data[k] for k in score.DIALS}
        score.validate(a)
        a["controls"]["fur"].pop("dial110")
        with self.assertRaises(ValueError):
            score.validate(a)

    def test_malformed(self):
        for change in (
            lambda x: x.update(kind="unknown"),
            lambda x: x.update(id="raw"),
            lambda x: x["rows"].pop("glass"),
            lambda x: x["rows"]["fur"].pop(),
            lambda x: x["rows"]["fur"].reverse(),
            lambda x: x["rows"]["fur"][0].update(seed=0),
            lambda x: x["rows"]["fur"][0].update(m2=float("nan")),
            lambda x: x["rows"]["fur"][0].update(gram=3),
            lambda x: x["rows"]["fur"][0].update(sha="abc"),
            lambda x: x["rows"]["fur"][0].update(cls=True),
        ):
            a = score.example()
            change(a)
            with self.assertRaises(ValueError):
                score.validate(a)

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            json.loads('{"id":"one","id":"two"}', object_pairs_hook=score.unique)


if __name__ == "__main__":
    unittest.main()
