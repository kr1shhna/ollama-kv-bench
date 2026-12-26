"""Render the README interval plot from the verified summary."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = list(
    csv.DictReader((root / "results/metal/summary.csv").read_text().splitlines())
)
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 428" width="920" height="428" font-family="Arial,sans-serif" fill="#152e42">',
    '<rect width="920" height="428" rx="14" fill="#f5f8fb"/>',
]


def text(x, y, label, size=15, weight=400, color="#152e42", align="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{label}</text>'
    )


def pos(pct):
    return 363 + 4.45 * pct


text(25, 35, "Throughput change with capped unified KV", 22, 700)
text(
    25,
    59,
    "Apple M5  /  Metal     •     Relative to separate KV     •     30 batches per mode and layout",
    14,
    400,
    "#465f74",
)
for tick in range(-20, 101, 20):
    x = pos(tick)
    text(x, 89, f"{tick}%", 13, 500, "#455e72", "middle")
    svg.append(
        f'<path d="M{x} 99V385" stroke="{"#61778c" if tick == 0 else "#dce4eb"}"/>'
    )
for g, (kind, label, color) in enumerate(
    [
        ("gap", "Slot gap", "#006b60"),
        ("mixed", "Mixed lengths", "#1456b8"),
        ("adj", "Adjacent", "#994415"),
    ]
):
    for j, r in enumerate(x for x in rows if x["layout"] == kind):
        y = 115 + g * 99 + j * 28
        if j == 1:
            text(24, y + 5, label, 15, 700, color)
        text(145, y + 5, ["SmolLM2 135M", "SmolLM2 360M", "Qwen2.5 0.5B"][j], 14)
        lo, mid, hi = [
            float(r[k])
            for k in ("bootstrap_low_pct", "change_pct", "bootstrap_high_pct")
        ]
        svg.append(
            f'<path d="M{pos(lo)} {y}H{pos(hi)}" stroke="{color}" stroke-width="4" stroke-linecap="round"/><circle cx="{pos(mid)}" cy="{y}" r="6" fill="{color}" stroke="white"/>'
        )
        text(891, y + 5, f"{mid:+.1f}%", 15, 700, color, "end")
text(
    25,
    410,
    "Dots show changes in median tokens/s. Lines show approximate 95% paired block bootstrap intervals.",
    14,
    400,
    "#465f74",
)
(root / "results/throughput.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")
