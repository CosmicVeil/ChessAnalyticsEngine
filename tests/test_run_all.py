import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from tests.run_all import find_modules, run_all


PASSING = "import unittest\nclass T(unittest.TestCase):\n    def test_it(self): pass\n"
FAILING = PASSING.replace("pass", "self.fail('broken on purpose')")
SKIPPED = PASSING.replace("pass", "self.skipTest('not now')")
CRASHING = PASSING.replace("pass", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)")


class RunAllTests(unittest.TestCase):
    def run_files(self, files):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, source in files.items():
                path = root / "tests" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = run_all(root)
        return code, output.getvalue()

    def test_passing_and_skipped_tests_are_counted(self):
        # "nested" has no __init__.py, which unittest discovery would skip.
        code, output = self.run_files(
            {"test_a.py": PASSING, "nested/test_b.py": PASSING, "test_c.py": SKIPPED}
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Ran 3 tests in 3 modules, 1 skipped.", output)

    def test_one_failure_fails_the_run_and_shows_why(self):
        code, output = self.run_files({"test_a.py": PASSING, "test_b.py": FAILING})
        self.assertEqual(code, 1)
        self.assertIn("broken on purpose", output)
        self.assertIn("FAILED: tests.test_b", output)

    def test_a_crash_fails_the_run_but_the_others_still_run(self):
        code, output = self.run_files({"test_a.py": CRASHING, "test_b.py": PASSING})
        self.assertEqual(code, 1)
        self.assertIn("ok    tests.test_b (1 tests)", output)
        self.assertIn("FAILED: tests.test_a", output)

    def test_modules_that_do_not_run_any_test_fail(self):
        for source in ("", "import missing_module_xyz\n", "import os; os._exit(0)\n"):
            with self.subTest(source=source):
                self.assertEqual(self.run_files({"test_a.py": source})[0], 1)

    def test_no_modules_is_a_failure(self):
        self.assertEqual(self.run_files({})[0], 1)

    def test_this_module_is_found(self):
        self.assertIn(
            "tests.test_run_all", find_modules(Path(__file__).resolve().parents[1])
        )


if __name__ == "__main__":
    unittest.main()
