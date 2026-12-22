"""Run every Python test module, each in its own process.

XGBoost and PyTorch use different OpenMP runtimes, and loading both into one
process can crash on macOS (see ``ml-model/compare_engines.py``). That is what
``python -m unittest discover -s tests`` does, so it can end in a segfault. A
process per module keeps the two apart, and a crash only costs that module.

Usage, from anywhere: ``python tests/run_all.py``. Exits 0 only when every
module ran and passed.
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WORKERS = 4


def find_modules(root):
    """Dotted names of all test files, including folders without __init__.py."""
    return sorted(
        ".".join(path.relative_to(root).with_suffix("").parts)
        for path in (root / "tests").rglob("test*.py")
    )


def run_module(root, module):
    return subprocess.run(
        [sys.executable, "-m", "unittest", module],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )


def run_all(root=REPOSITORY_ROOT):
    """Run all modules, print a report, and return the process exit code."""
    modules = find_modules(root)
    if not modules:
        print("No test modules found.")
        return 1

    # The PostgreSQL tests truncate and migrate one shared database.
    workers = 1 if os.environ.get("TEST_DATABASE_URL", "").strip() else WORKERS
    tests = skipped = 0
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        runs = {pool.submit(run_module, root, module): module for module in modules}
        for run in as_completed(runs):
            module, result = runs[run], run.result()
            # The last match: a test may print a unittest summary of its own.
            ran = re.findall(r"^Ran (\d+) tests? in", result.stdout, re.MULTILINE)
            skips = re.findall(r"^OK \(.*?skipped=(\d+)", result.stdout, re.MULTILINE)
            count = int(ran[-1]) if ran else 0
            skip_count = int(skips[-1]) if skips else 0
            tests += count
            skipped += skip_count
            # No summary means the process ended before unittest finished.
            if result.returncode == 0 and ran:
                note = f", {skip_count} skipped" if skip_count else ""
                print(f"ok    {module} ({count} tests{note})", flush=True)
            else:
                failed.append(module)
                print(f"FAIL  {module} (exit code {result.returncode})", flush=True)
                print(result.stdout, flush=True)

    print(f"\nRan {tests} tests in {len(modules)} modules, {skipped} skipped.")
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
