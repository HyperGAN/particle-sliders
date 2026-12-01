from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import unittest

from check_intake import check


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temporary.name)
        self.git("init", "-q")
        self.git("commit", "--allow-empty", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.folder = Path("research/incoming/20261201-test-pair")
        self.folder.mkdir(parents=True)
        for name in ["test_test_pair.py", "entry.json", "receipt-head.json"]:
            (self.folder / name).write_text("")

    @staticmethod
    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                                        *args], text=True).strip()

    def result(self):
        self.git("add", ".")
        self.git("commit", "-qm", "submission")
        info = {"number": 12, "base": {"ref": "develop", "sha": self.base},
                "head": {"sha": self.git("rev-parse", "HEAD")}, "title": "paired",
                "body": "Claim: A wins\nVerdict: partial\nSeat: judge\nAdmissibility: admissible"}
        return check(12, "develop", info)

    def test_structurally_valid_submission(self):
        self.assertEqual(self.result()["errors"], [])

    def test_file_outside_submission(self):
        Path("pytest.ini").touch()
        self.assertIn("outside an incoming submission: pytest.ini", self.result()["errors"])

    def test_linked_test(self):
        target = self.folder / "test_test_pair.py"
        target.unlink()
        target.symlink_to("receipt-head.json")
        self.assertIn(f"expected a regular file: {target}", self.result()["errors"])
