"""precision@5 for every scorer/mode on the hand-labelled queries in eval/queries.json.

Usage: python eval/evaluate.py index.bin [--kinds keyword paraphrase]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from findex.ranking import SCORERS, search
from findex.store import open_index

HERE = Path(__file__).parent


def is_relevant(title: str, labels: list[str]) -> bool:
    return any(title == lab or (lab.endswith(".") and title.startswith(lab)) for lab in labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path)
    ap.add_argument("--kinds", nargs="*", default=["keyword"])
    ap.add_argument("--show", action="store_true", help="print the top-5 titles")
    args = ap.parse_args()
    queries = [q for q in json.loads((HERE / "queries.json").read_text())["queries"]
               if q["kind"] in args.kinds]  # fmt: skip
    names = list(SCORERS)
    totals = dict.fromkeys(names, 0.0)
    print("| # | Query | " + " | ".join(f"P@5 {n}" for n in names) + " |")
    print("|---|---|" + "---|" * len(names))
    with open_index(args.index) as index:
        for i, q in enumerate(queries, 1):
            cells = []
            for name in names:
                results = search(index, " OR ".join(q["q"].split()), SCORERS[name], k=5)
                hits = sum(is_relevant(r.title, q["relevant"]) for r in results)
                totals[name] += hits / 5
                cells.append(f"{hits / 5:.1f}")
                if args.show:
                    marks = ["+" if is_relevant(r.title, q["relevant"]) else "-" for r in results]
                    print(
                        f"   {name}: "
                        + ", ".join(f"{m}{r.title}" for m, r in zip(marks, results, strict=True))
                    )
            print(f"| {i} | {q['q']} | " + " | ".join(cells) + " |")
    n = len(queries)
    print("| | **mean** | " + " | ".join(f"**{totals[k] / n:.2f}**" for k in names) + " |")


if __name__ == "__main__":
    main()
