"""Lab 3: the three ranking sanity checks, on the real corpus.

Usage: python bench/lab03_sanity.py index.bin
"""

import sys
from pathlib import Path

from findex.models import Posting
from findex.ranking import BM25, TfIdf, search
from findex.store import open_index

with open_index(Path(sys.argv[1])) as ix:
    bm25, tfidf = BM25(), TfIdf()

    print("## 1. rare term beats common term   query: `the OR dijkstra`")
    print(f"df(the) = {ix.df('the')}, df(dijkstra) = {ix.df('dijkstra')}")
    with_dijkstra = set(ix.doc_ids("dijkstra"))
    for r in search(ix, "the OR dijkstra", bm25, k=5):
        print(f"  {r.score:6.2f}  {r.title:<55} contains dijkstra: {r.doc_id in with_dijkstra}")
    only_the = [p for p in ix["the"] if p.doc_id not in set(ix.doc_ids("dijkstra"))]
    best_the = max(bm25.score("the", p, ix) for p in only_the)
    print(f"  best BM25 of a doc that has only `the`: {best_the:.2f}")

    print("\n## 2. BM25 saturation: the same term, tf = 1..20, doc of average length")
    avg_doc = min(ix.doc_lengths, key=lambda d: abs(ix.doc_lengths[d] - ix.avg_doc_length))
    term = "coroutine"
    print(
        f"term `{term}` (df={ix.df(term)}), dl = {ix.doc_lengths[avg_doc]}, avgdl = {ix.avg_doc_length:.0f}"
    )
    print("| tf | BM25 | gain of this repetition | TF-IDF | raw tf × idf |")
    print("|---|---|---|---|---|")
    for tf in (1, 2, 3, 5, 10, 19, 20):
        s = bm25.score(term, Posting(avg_doc, tf), ix)
        gain = s - (bm25.score(term, Posting(avg_doc, tf - 1), ix) if tf > 1 else 0.0)
        raw = tf * bm25.idf(term, ix)
        print(
            f"| {tf} | {s:.3f} | +{gain:.3f} | {tfidf.score(term, Posting(avg_doc, tf), ix):.3f} | {raw:.2f} |"
        )
    s19, s20 = (
        bm25.score(term, Posting(avg_doc, 19), ix),
        bm25.score(term, Posting(avg_doc, 20), ix),
    )
    print(
        f"20th repetition adds {s20 - s19:.4f} ({(s20 - s19) / s20:.2%} of the score); ceiling idf*(k1+1) = {bm25.idf(term, ix) * 2.5:.3f}"
    )

    print("\n## 3. short doc with one match beats a long doc with one match")
    term = "deprecated"
    ones = [p for p in ix[term] if p.tf == 1]
    short = min(ones, key=lambda p: ix.doc_lengths[p.doc_id])
    long_ = max(ones, key=lambda p: ix.doc_lengths[p.doc_id])
    for label, p in (("short", short), ("long", long_)):
        print(
            f"  {label:<5} {ix.doc_meta[p.doc_id].title:<45} dl={ix.doc_lengths[p.doc_id]:>6}  tf=1  BM25={bm25.score(term, p, ix):.3f}  TF-IDF={tfidf.score(term, p, ix):.3f}"
        )
