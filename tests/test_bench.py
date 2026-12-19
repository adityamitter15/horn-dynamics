"""The benchmark script runs and writes a complete table (its timings are not checked)."""

import csv
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench.py"
spec = importlib.util.spec_from_file_location("bench", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_bench_writes_one_row_per_case_and_precision(tmp_path):
    bench.main(["--time-steps", "20", "--batch-size", "4", "--ensembles", "2", "--warmup", "1",
                "--repeats", "2", "--no-compile", "--out", str(tmp_path)])
    with open(tmp_path / "bench.csv") as f:
        rows = list(csv.DictReader(f))
    cases = ["ours", "ours, plain loop", "ours x2", "ours x2, plain loop", "GRU"]
    assert [r["case"] for r in rows] == [c for c in cases for _ in range(2)]  # two precisions each
    for r in rows:
        assert float(r["step_ms"]) > 0
        assert abs(float(r["ms_per_model"]) - float(r["step_ms"]) / int(r["models"])) < 1e-2
    assert (tmp_path / "bench.md").read_text().count("\n") == 2 + len(rows)
