"""Build the findex corpus: API documentation of installed Python packages.

One document = one Python module. Its text is the module docstring followed by
every public class / function / method with its signature and docstring —
roughly what ``pydoc`` shows, but extracted *statically* with ``ast`` (no module
is imported, so nothing gets executed and broken modules are just skipped).

Output: a directory tree of plain ``.txt`` files, one per module::

    data/pydocs/<package>/<dotted.module.name>.txt

The first line of every file is the title (the dotted module name).

Usage::

    python scripts/build_corpus.py --out data/pydocs
    python scripts/build_corpus.py --out data/pydocs --packages stdlib numpy pandas

The corpus is generated, never committed (``data/`` is in ``.gitignore``).
"""

from __future__ import annotations

import argparse
import ast
import sys
import sysconfig
from collections.abc import Iterator
from pathlib import Path

DEFAULT_THIRD_PARTY = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "matplotlib",
    "pydantic",
    "starlette",
    "uvicorn",
    "jinja2",
    "requests",
    "urllib3",
    "click",
    "pytest",
    "_pytest",
    "networkx",
    "PIL",
    "openpyxl",
    "pypdf",
    "lxml",
    "bs4",
    "flask",
    "werkzeug",
    "yaml",
    "dateutil",
    "anyio",
    "psutil",
    "seaborn",
    "mistune",
    "markdown",
    "pygments",
    "skimage",
    "sympy",
    "attr",
    "attrs",
    "jsonschema",
    "docx",
    "pptx",
    "reportlab",
    "mypy",
    "setuptools",
    "pip",
]

SKIP_PARTS = {"tests", "test", "testing", "_vendor", "idlelib", "turtledemo", "lib2to3"}
MIN_CHARS = 300


def module_files(root: Path, package: str) -> Iterator[tuple[str, Path]]:
    """Yield (dotted_name, path) for every .py file of a package (or a single module)."""
    pkg_dir = root / package
    single = root / f"{package}.py"
    if single.is_file():
        yield package, single
        return
    if not pkg_dir.is_dir():
        return
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(root).with_suffix("")
        parts = list(rel.parts)
        if any(p in SKIP_PARTS or p.startswith("test_") for p in parts):
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        yield ".".join(parts), path


def stdlib_files(root: Path) -> Iterator[tuple[str, Path]]:
    for name in sorted(sys.stdlib_module_names):
        if name.startswith("_") or name in SKIP_PARTS:
            continue
        yield from module_files(root, name)


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:  # very old / odd syntax: keep going
        args = "..."
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({args})"


def render(name: str, source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    out: list[str] = [name, ""]
    doc = ast.get_docstring(tree)
    if doc:
        out += [doc, ""]

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and node.name != "__init__":
                    continue
                d = ast.get_docstring(node)
                if d:
                    out.extend([f"{prefix}{signature(node)}", d, ""])
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                d = ast.get_docstring(node)
                out.append(f"{prefix}class {node.name}")
                if d:
                    out.append(d)
                out.append("")
                walk(node.body, prefix=f"{node.name}.")

    walk(tree.body, "")
    text = "\n".join(out).strip() + "\n"
    return text if len(text) >= MIN_CHARS else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/pydocs"))
    ap.add_argument(
        "--packages",
        nargs="*",
        default=["stdlib", *DEFAULT_THIRD_PARTY],
        help="'stdlib' and/or top-level package names from site-packages",
    )
    args = ap.parse_args()

    stdlib = Path(sysconfig.get_paths()["stdlib"])
    site_dirs = [Path(p) for p in sys.path if p.endswith(("site-packages", "dist-packages"))]

    n_docs = n_bytes = 0
    for pkg in args.packages:
        if pkg == "stdlib":
            files = stdlib_files(stdlib)
        else:
            root = next(
                (d for d in site_dirs if (d / pkg).exists() or (d / f"{pkg}.py").exists()), None
            )
            if root is None:
                print(f"skip {pkg}: not installed", file=sys.stderr)
                continue
            files = module_files(root, pkg)
        group = "stdlib" if pkg == "stdlib" else pkg
        for dotted, path in files:
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            text = render(dotted, source)
            if text is None:
                continue
            dest = args.out / group / f"{dotted}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            n_docs += 1
            n_bytes += len(text.encode())
    print(f"wrote {n_docs} documents, {n_bytes / 1e6:.1f} MB to {args.out}")


if __name__ == "__main__":
    main()
