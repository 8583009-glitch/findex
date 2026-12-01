"""Lab 8 M3: semantic search with sentence embeddings (all-MiniLM-L6-v2 via ONNX Runtime).

An **embedding** maps a piece of text to a vector (384 floats here) so that texts with similar
*meaning* get vectors pointing in similar directions — even with no word in common.

Pipeline::

    findex embed index.bin --model models/all-MiniLM-L6-v2
      every document -> chunks of ~128 words -> WordPiece ids -> MiniLM -> mean pooling
      -> L2-normalise -> E: float32[n_chunks, 384]  (+ chunk -> document map)  -> .npy files

    query -> same encoder -> q (unit vector)
    sims = E @ q          # cosine similarity == dot product, because every row has length 1
    best chunk per document (np.maximum.at) -> top-k documents

``hybrid`` fuses the BM25 ranking and the semantic ranking with Reciprocal Rank Fusion.

The model runs on ``onnxruntime`` (optional dependency: ``pip install findex[semantic]``) and the
BERT WordPiece tokenizer is implemented below in plain Python, so neither PyTorch nor
``sentence-transformers`` is needed (they weigh ~1 GB). Download the model once with
``python scripts/download_model.py``.
"""

from __future__ import annotations

import importlib
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from findex.corpus import read_document_text
from findex.index import Index

log = logging.getLogger(__name__)

F32 = npt.NDArray[np.float32]
I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]

DEFAULT_MODEL_DIR = Path("models/all-MiniLM-L6-v2")
MODEL_FILES = ("model_quint8_avx2.onnx", "model.onnx")


# --------------------------------------------------------------------------- tokenizer
def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


class WordPiece:
    """BERT *uncased* tokenizer: basic tokenisation (lowercase, strip accents, split
    punctuation and CJK) followed by greedy longest-match-first WordPiece."""

    def __init__(self, vocab_file: Path, max_len: int = 256) -> None:
        tokens = vocab_file.read_text(encoding="utf-8").splitlines()
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        self.cls, self.sep = self.vocab["[CLS]"], self.vocab["[SEP]"]
        self.unk, self.pad = self.vocab["[UNK]"], self.vocab["[PAD]"]
        self.max_len = max_len
        self._word = lru_cache(maxsize=200_000)(self._word_ids)

    def basic(self, text: str) -> list[str]:
        out: list[str] = []
        for raw in self._clean(text).split():
            word = "".join(
                c
                for c in unicodedata.normalize("NFD", raw.lower())
                if unicodedata.category(c) != "Mn"
            )
            buf = ""
            for ch in word:
                if _is_punct(ch):
                    if buf:
                        out.append(buf)
                        buf = ""
                    out.append(ch)
                else:
                    buf += ch
            if buf:
                out.append(buf)
        return out

    @staticmethod
    def _clean(text: str) -> str:
        chars: list[str] = []
        for ch in text:
            cp = ord(ch)
            if (
                cp == 0
                or cp == 0xFFFD
                or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r")
            ):
                continue
            if _is_cjk(cp):
                chars += [" ", ch, " "]
            else:
                chars.append(" " if ch.isspace() else ch)
        return "".join(chars)

    def _word_ids(self, word: str) -> tuple[int, ...]:
        if len(word) > 100:
            return (self.unk,)
        ids: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            found = None
            while start < end:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return (self.unk,)
            ids.append(found)
            start = end
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        ids = [self.cls]
        for word in self.basic(text):
            ids.extend(self._word(word))
            if len(ids) >= self.max_len - 1:
                break
        return [*ids[: self.max_len - 1], self.sep]


# --------------------------------------------------------------------------- model
class Embedder:
    """Sentence embeddings: MiniLM forward pass + attention-masked mean pooling + L2 norm."""

    dim = 384

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, threads: int | None = None) -> None:
        try:
            # onnxruntime ships no type stubs: treat the module as Any (one place, on purpose)
            ort: Any = importlib.import_module("onnxruntime")
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("semantic search needs `pip install findex[semantic]`") from exc
        model = next((model_dir / f for f in MODEL_FILES if (model_dir / f).exists()), None)
        if model is None or not (model_dir / "vocab.txt").exists():
            raise FileNotFoundError(
                f"model not found in {model_dir}: run `python scripts/download_model.py`"
            )
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session: Any = ort.InferenceSession(
            str(model), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = WordPiece(model_dir / "vocab.txt")
        self.model_name = f"{model_dir.name}/{model.name}"

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> F32:
        ids = [self.tokenizer.encode(t) for t in texts]
        # sort by length so a batch has similar lengths -> less padding
        order: list[int] = np.argsort([len(x) for x in ids], kind="stable").tolist()
        out = np.zeros((len(texts), self.dim), np.float32)
        for b in range(0, len(ids), batch_size):
            idx = order[b : b + batch_size]
            width = max(len(ids[i]) for i in idx)
            input_ids = np.zeros((len(idx), width), np.int64)
            mask = np.zeros((len(idx), width), np.int64)
            for row, i in enumerate(idx):
                input_ids[row, : len(ids[i])] = ids[i]
                mask[row, : len(ids[i])] = 1
            (hidden,) = self.session.run(
                ["last_hidden_state"],
                {"input_ids": input_ids, "attention_mask": mask,
                 "token_type_ids": np.zeros_like(input_ids)},
            )  # fmt: skip
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out


# --------------------------------------------------------------------------- chunks + store
_WORD_RE = re.compile(r"\S+")


def chunk_text(text: str, words: int = 128, max_chunks: int = 24) -> list[tuple[int, str]]:
    """Split into consecutive windows of ``words`` words -> [(start offset, chunk text)]."""
    spans = [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    chunks: list[tuple[int, str]] = []
    for i in range(0, len(spans), words):
        if len(chunks) == max_chunks:
            break
        start, end = spans[i][0], spans[min(i + words, len(spans)) - 1][1]
        chunks.append((start, " ".join(text[start:end].split())))
    return chunks


@dataclass(slots=True)
class SemanticIndex:
    E: F32  # [n_chunks, 384], unit rows
    chunk_doc: I32  # [n_chunks] doc_id of each chunk
    chunk_start: I32  # [n_chunks] character offset of the chunk inside its document
    model: str

    @staticmethod
    def paths(index_path: Path) -> tuple[Path, Path]:
        return index_path.with_suffix(".emb.npy"), index_path.with_suffix(".chunks.npy")

    def save(self, index_path: Path) -> None:
        emb, chunks = self.paths(index_path)
        np.save(emb, self.E)
        np.save(chunks, np.stack([self.chunk_doc, self.chunk_start], axis=1))
        emb.with_suffix(".model").write_text(self.model, encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path, mmap: bool = True) -> SemanticIndex:
        emb, chunks = cls.paths(index_path)
        e = np.load(emb, mmap_mode="r" if mmap else None)
        c = np.load(chunks)
        model_file = emb.with_suffix(".model")
        model = model_file.read_text(encoding="utf-8") if model_file.exists() else "?"
        return cls(e, c[:, 0].astype(np.int32), c[:, 1].astype(np.int32), model)

    @classmethod
    def exists(cls, index_path: Path) -> bool:
        return all(p.exists() for p in cls.paths(index_path))


def build_embeddings(
    index: Index,
    embedder: Embedder,
    *,
    words: int = 128,
    max_chunks: int = 24,
    batch_docs: int = 64,
    progress: Callable[[int], None] | None = None,
) -> SemanticIndex:
    """Chunk every document, embed the chunks in batches. Minutes on a CPU, not hours."""
    vecs: list[F32] = []
    docs: list[int] = []
    starts: list[int] = []
    doc_ids = sorted(index.doc_meta)
    t0 = time.perf_counter()
    for b in range(0, len(doc_ids), batch_docs):
        texts: list[str] = []
        for d in doc_ids[b : b + batch_docs]:
            for start, chunk in chunk_text(
                read_document_text(index.doc_meta[d].path), words, max_chunks
            ):
                texts.append(chunk)
                docs.append(d)
                starts.append(start)
        if texts:
            vecs.append(embedder.encode(texts))
        if progress:
            progress(len(doc_ids[b : b + batch_docs]))
    log.info("embedded %d chunks in %.1f s", len(docs), time.perf_counter() - t0)
    E = np.concatenate(vecs) if vecs else np.zeros((0, Embedder.dim), np.float32)
    return SemanticIndex(
        E, np.asarray(docs, np.int32), np.asarray(starts, np.int32), embedder.model_name
    )


# --------------------------------------------------------------------------- retrieval
def semantic_ranked(
    sem: SemanticIndex, q: F32, num_docs: int, k: int
) -> list[tuple[int, float, int]]:
    """-> [(doc_id, cosine of its best chunk, index of that chunk)], best first."""
    if sem.E.shape[0] == 0:
        return []
    sims = np.asarray(sem.E @ q, np.float32)  # one matrix-vector product: all chunks at once
    best = np.full(num_docs, -np.inf, np.float32)
    np.maximum.at(best, sem.chunk_doc, sims)  # best chunk per document
    k = min(k, int(np.isfinite(best).sum()))
    if k == 0:
        return []
    top = np.argpartition(-best, k - 1)[:k]
    top = top[np.lexsort((top, -best[top]))]
    out: list[tuple[int, float, int]] = []
    for d in top.tolist():
        rows = np.flatnonzero(sem.chunk_doc == d)
        out.append((d, float(best[d]), int(rows[np.argmax(sims[rows])])))
    return out


def rrf(rankings: Iterable[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: ``score(d) = Σ 1 / (k + rank_i(d))`` over the rankings.

    Uses only *ranks*, so it needs no calibration between BM25 scores (unbounded, ~0-40) and
    cosine similarities (-1..1) — adding the raw scores would let one scale dominate.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


# --------------------------------------------------------------------------- the three modes
Mode = Literal["keyword", "semantic", "hybrid"]


@dataclass(frozen=True, slots=True)
class ModeHit:
    doc_id: int
    score: float  # BM25/TF-IDF score, cosine, or RRF score depending on the mode
    title: str
    chunk_start: int | None  # best chunk (semantic/hybrid) -> where to cut the snippet


def bag_of_words(query: str) -> str:
    """``"how do I read a csv"`` -> ``"how OR do OR i OR read OR a OR csv"`` (ranked OR)."""
    from findex.query import QuerySyntaxError, parse
    from findex.tokenize import tokenize

    try:
        words = list(dict.fromkeys(parse(query).terms()))
    except QuerySyntaxError:
        words = list(dict.fromkeys(tokenize(query)))
    return " OR ".join(words)


@lru_cache(maxsize=4)
def get_embedder(model_dir: Path = DEFAULT_MODEL_DIR) -> Embedder:
    return Embedder(model_dir)


def search_mode(
    index: Index,
    query: str,
    mode: Mode = "keyword",
    *,
    k: int = 10,
    scorer: Any = None,
    sem: SemanticIndex | None = None,
    embedder: Embedder | None = None,
    depth: int = 100,
) -> list[ModeHit]:
    """One entry point for CLI, API and UI. ``keyword`` keeps the Boolean query language;
    ``semantic`` ignores operators and embeds the text; ``hybrid`` = RRF(BM25 over the
    query's words as OR, semantic), each list ``depth`` deep."""
    from findex.ranking import BM25, ranked_ids, search

    scorer = scorer if scorer is not None else BM25()
    meta = index.doc_meta
    if mode == "keyword":
        return [ModeHit(r.doc_id, r.score, r.title, None) for r in search(index, query, scorer, k)]
    if sem is None or embedder is None:
        raise RuntimeError("semantic index not built: run `findex embed <index>`")
    q = embedder.encode([query])[0]
    if mode == "semantic":
        return [
            ModeHit(d, s, meta[d].title, int(sem.chunk_start[c]))
            for d, s, c in semantic_ranked(sem, q, index.num_docs, k)
        ]
    words = bag_of_words(query)
    kw = [d for d, _ in ranked_ids(index, words, scorer, depth, "numpy")] if words else []
    sm = semantic_ranked(sem, q, index.num_docs, depth)
    best_chunk = {d: int(sem.chunk_start[c]) for d, _, c in sm}
    return [
        ModeHit(d, s, meta[d].title, best_chunk.get(d))
        for d, s in rrf([kw, [d for d, _, _ in sm]])[:k]
    ]
