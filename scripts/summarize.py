import csv
import json
import random
import re
import statistics as st
from pathlib import Path


def fmt(x):
    return f"{x:.2f}"


with (
    open("summary.csv", "w", newline="") as file,
    open("memory.csv", "w", newline="") as mem,
):
    w = csv.writer(file)
    m = csv.writer(mem)
    w.writerow(
        [
            "model",
            "layout",
            "pairs",
            "separate_tps",
            "shared_tps",
            "change_pct",
            "bootstrap_low_pct",
            "bootstrap_high_pct",
            "token_sequences_equal",
            "total_sequences",
        ]
    )
    m.writerow(
        [
            "model",
            "mode",
            "max_sampled_RSS_MiB",
            "metal_KV_MiB",
            "metal_compute_MiB",
            "offloaded_layers",
        ]
    )
    for model in ["135", "360", "500", "stress-500"]:
        rows = {}
        for p in sorted(Path(".").glob(model + "-*.jsonl")):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                rows[r["kind"], r["mode"], r["block"], r["rep"]] = r
        if not rows:
            continue
        stress = model.startswith("stress")
        assert len(rows) == (6 if stress else 192), model
        for mode in ["separate", "shared"]:
            logs = sorted(Path(".").glob(model + "-" + mode + "-*.log"))
            assert len(logs) == (1 if stress else 6)
            buffers = set()
            for p in logs:
                log = p.read_text()
                assert (
                    "Apple M5" in log
                    and (
                        "kv_unified = 'true'"
                        if mode == "shared"
                        else "kv_unified = 'false'"
                    )
                    in log
                )
                off, total = re.search(
                    r"offloaded (\d+)/(\d+) layers to GPU", log
                ).groups()
                assert off == total
                buffers.add(
                    tuple(
                        re.findall(
                            r"MTL0 (?:KV|compute) buffer size =\s+([\d.]+)", log
                        )[:2]
                    )
                )
            assert len(buffers) == 1, buffers
            m.writerow(
                [
                    model,
                    mode,
                    fmt(
                        max(r["rss_kib"] for r in rows.values() if r["mode"] == mode)
                        / 1024
                    ),
                    *buffers.pop(),
                    off,
                ]
            )
        for kind in ["long"] if stress else ["gap", "adj", "mixed", "long"]:
            keys = sorted(
                (b, i) for k, m2, b, i in rows if k == kind and m2 == "shared"
            )
            a, b = [
                [rows[(kind, mode, *key)] for key in keys]
                for mode in ("separate", "shared")
            ]
            x, y = [[v["tps"] for v in batch] for batch in (a, b)]
            matches = [
                u == v for l, r in zip(a, b) for u, v in zip(l["tokens"], r["tokens"])
            ]

            def delta(ix):
                return 100 * (
                    st.median(y[i] for i in ix) / st.median(x[i] for i in ix) - 1
                )

            blocks = sorted(set(k[0] for k in keys))
            rng = random.Random(20398)
            ci = (
                sorted(
                    delta(
                        [
                            j
                            for z in rng.choices(blocks, k=len(blocks))
                            for j, key in enumerate(keys)
                            if key[0] == z
                        ]
                    )
                    for _ in range(2000)
                )
                if not stress
                else []
            )
            w.writerow(
                [
                    model,
                    kind,
                    len(keys),
                    fmt(st.median(x)),
                    fmt(st.median(y)),
                    fmt(delta(range(len(x)))),
                    fmt(ci[49]) if ci else "",
                    fmt(ci[1949]) if ci else "",
                    sum(matches),
                    len(matches),
                ]
            )
