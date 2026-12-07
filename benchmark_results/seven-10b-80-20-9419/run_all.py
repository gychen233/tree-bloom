"""Run the four-dataset benchmark and write its report to a fresh directory."""

from datetime import datetime
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from summarize import read_and_check, write_report


BENCHMARK = Path(__file__).resolve().parent
RUNS = (
    ("run_native.py", "native-results.jsonl"),
    ("run_plbf.py", "plbf-results.jsonl"),
    ("run_tree_and_learned.py", "tree-learned-results.jsonl"),
)


def main():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results = Path(mkdtemp(prefix=f"rerun-{stamp}-", dir=BENCHMARK.parent))
    print(f"Results directory: {results}", flush=True)
    for script, log in RUNS:
        subprocess.run([sys.executable, "-B", str(BENCHMARK / script), "--output", str(results / log)],
                       check=True)
    write_report(read_and_check(results), results)
    print(f"Report: {results / 'report.md'}")


if __name__ == "__main__":
    main()
