"""Rebuild the published tables in isolation. No model, network or GPU required."""

import csv
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("Run without -O to enable checks.")
root = Path(__file__).resolve().parents[1]
metal = root / "results/metal"
lengths = {"gap": [32] * 3, "adj": [32] * 3, "mixed": [12, 40, 26], "long": [16] * 4}
with tempfile.TemporaryDirectory() as tmp:
    raw = Path(tmp)
    files = list(metal.glob("*.jsonl"))
    assert len(files) == 38
    for path in files:
        shutil.copy(path, raw)
        shutil.copy(path.with_suffix(".log"), raw)
        seen = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            stress = path.name.startswith("stress-")
            name = "{model}-{mode}-{block}".format(**row)
            assert path.stem == ("stress-" if stress else "") + name
            key = (row["kind"], row["rep"])
            assert key not in seen
            seen.add(key)
            counts = lengths[row["kind"]]
            assert list(map(len, row["tokens"])) == counts
            assert math.isclose(row["tps"] * row["seconds"], sum(counts))
        expected = (
            {("long", i) for i in range(3)}
            if stress
            else {("long", 0)}
            | {(kind, i) for kind in ("gap", "adj", "mixed") for i in range(5)}
        )
        assert seen == expected, path
    subprocess.run(
        [sys.executable, str(root / "scripts/summarize.py")], cwd=raw, check=True
    )
    for table in ["summary.csv", "memory.csv"]:
        assert (raw / table).read_text() == (metal / table).read_text(), table
    rows = list(csv.DictReader((raw / "summary.csv").read_text().splitlines()))
    assert len(rows) == 13 and sum(int(r["total_sequences"]) for r in rows) == 894
    assert all(r["token_sequences_equal"] == r["total_sequences"] for r in rows)
print("Metal: 38 runs, 582 batches, 894 matched sequence pairs. Both CSVs reproduced.")
lines = (root / "results/cpu/runs.txt").read_text().splitlines()
for mode, layout, expected in [
    ("separate", "0, 1, 3", 461.42),
    ("capped", "0, 1, 3", 582.84),
    ("separate", "1, 2, 3", 584.40),
    ("capped", "1, 2, 3", 581.02),
]:
    rates = [
        float(s.split()[-1])
        for s in lines
        if s.startswith(mode + " ") and f"({layout})" in s
    ]
    assert len(rates) == 5 and statistics.median(rates) == expected
print("CPU: four medians reproduced.")
