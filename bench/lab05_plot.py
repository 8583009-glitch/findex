"""Speedup vs workers PNG for the README (Lab 5). Reads bench/results/lab05_*.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
gil = json.loads((HERE / "results/lab05_gil.json").read_text())
nogil = json.loads((HERE / "results/lab05_nogil.json").read_text())
base = next(r["wall"] for r in gil if r["executor"] == "serial")
base_t = next(r["wall"] for r in nogil if r["executor"] == "serial")

series = [
    (
        "processes (3.13, GIL)",
        [r for r in gil if r["executor"] == "processes"],
        base,
        "#257de0",
        "o",
    ),
    ("threads (3.13, GIL)", [r for r in gil if r["executor"] == "threads"], base, "#f47230", "s"),
    (
        "threads (3.13t, no GIL)",
        [r for r in nogil if r["executor"] == "threads"],
        base_t,
        "#00b894",
        "^",
    ),
]
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
ws = [1, 2, 4, 8]
ax.plot(ws, ws, color="#b0b0b0", lw=1.5, ls="--", zorder=1)
ax.text(1.55, 1.75, "ideal (linear)", color="#666666", fontsize=8, rotation=38)
ax.plot([2, 8], [2, 2], color="#b0b0b0", lw=1.5, ls=":", zorder=1)
ax.text(4.2, 2.06, "hardware ceiling: os.cpu_count() = 2", color="#666666", fontsize=8)
ends = []
for label, rows, b, color, marker in series:
    xs = [r["workers"] for r in rows]
    ys = [b / r["wall"] for r in rows]
    ax.plot(
        xs, ys, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=label, zorder=3
    )
    at2 = ys[xs.index(2)]
    ends.append((at2, f"{at2:.2f}×", color))
# direct labels at workers = 2, nudged apart so they never collide
ends.sort()
placed: list[float] = []
for y, text, _ in ends:
    y_lab = max([y] + [p + 0.09 for p in placed])
    placed.append(y_lab)
    ax.annotate(text, (2, y), xytext=(2.12, y_lab - 0.12), fontsize=8, color="#191919", va="center")
ax.axhline(1, color="#666666", lw=0.8)
ax.set_xscale("log", base=2)
ax.set_xticks(ws, [str(w) for w in ws])
ax.set_ylim(0, 2.6)
ax.set_xlabel("workers", color="#191919")
ax.set_ylabel("speedup vs serial (wall time)", color="#191919")
ax.set_title(
    "findex index: speedup vs workers (3 064 docs, 2 vCPU)",
    fontsize=11,
    loc="left",
    color="#191919",
)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#eeeeee", lw=0.8)
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()
out = HERE.parent / "docs" / "lab05_speedup.png"
fig.savefig(out)
print(out)
