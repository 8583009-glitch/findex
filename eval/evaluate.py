"""precision@5 on the hand-labelled queries in eval/queries.json.

    python eval/evaluate.py index.bin                       # Lab 3: TF-IDF vs BM25, keyword queries
    python eval/evaluate.py index.bin --modes --kinds keyword paraphrase   # Lab 8: 3 modes

Keyword mode joins the query words with OR (ranked bag of words); semantic embeds the raw text;
hybrid fuses both with RRF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from findex.embed import SemanticIndex, bag_of_words, get_embedder, search_mode
from findex.ranking import BM25, SCORERS
from findex.store import open_index

HERE = Path(__file__).parent


def is_relevant(title: str, labels: list[str]) -> bool:
    return any(title == lab or (lab.endswith(".") and title.startswith(lab)) for lab in labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path)
    ap.add_argument("--kinds", nargs="*", default=["keyword"])
    ap.add_argument("--modes", action="store_true", help="keyword / semantic / hybrid (BM25)")
    ap.add_argument("--show", action="store_true", help="print the top-5 titles")
    args = ap.parse_args()
    queries = [q for q in json.loads((HERE / "queries.json").read_text())["queries"]
               if q["kind"] in args.kinds]  # fmt: skip
    names = ["keyword", "semantic", "hybrid"] if args.modes else list(SCORERS)
    sem = SemanticIndex.load(args.index) if args.modes else None
    emb = get_embedder() if args.modes else None
    totals = dict.fromkeys(names, 0.0)
    print("| # | Query | kind | " + " | ".join(f"P@5 {n}" for n in names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    with open_index(args.index) as index:
        for i, q in enumerate(queries, 1):
            cells = []
            for name in names:
                if args.modes:
                    query = bag_of_words(q["q"]) if name == "keyword" else q["q"]
                    hits = search_mode(
                        index, query, name, k=5, scorer=BM25(), sem=sem, embedder=emb
                    )  # type: ignore[arg-type]
                    titles = [h.title for h in hits]
                else:
                    titles = [
                        r.title
                        for r in search_mode(
                            index, bag_of_words(q["q"]), "keyword", k=5, scorer=SCORERS[name]
                        )
                    ]
                good = sum(is_relevant(t, q["relevant"]) for t in titles)
                totals[name] += good / 5
                cells.append(f"{good / 5:.1f}")
                if args.show:
                    print(
                        f"   {name}: "
                        + ", ".join(
                            ("+" if is_relevant(t, q["relevant"]) else "-") + t for t in titles
                        )
                    )
            print(f"| {i} | {q['q']} | {q['kind']} | " + " | ".join(cells) + " |")
    n = len(queries)
    print("| | **mean** | | " + " | ".join(f"**{totals[k] / n:.2f}**" for k in names) + " |")


if __name__ == "__main__":
    main()
