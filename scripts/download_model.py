"""Download all-MiniLM-L6-v2 (ONNX, int8-quantised, ~23 MB) + vocab.txt for semantic search.

Usage: python scripts/download_model.py [--dir models/all-MiniLM-L6-v2] [--full]
"""

import argparse
from pathlib import Path

import httpx

BASE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("models/all-MiniLM-L6-v2"))
    ap.add_argument("--full", action="store_true", help="fp32 model.onnx (~90 MB) instead of int8")
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    model = "onnx/model.onnx" if args.full else "onnx/model_quint8_avx2.onnx"
    for remote in (model, "vocab.txt"):
        dest = args.dir / Path(remote).name
        with httpx.stream("GET", f"{BASE}/{remote}", follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        print(f"{dest} ({dest.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
