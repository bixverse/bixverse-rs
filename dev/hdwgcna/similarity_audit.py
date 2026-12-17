"""Token-level similarity of Rust sources against the GPL reference trees.

For each Rust file and each reference file it reports the longest run of identical tokens and the Jaccard
index of token n-grams, after comments and whitespace are removed. Two views are computed: `raw` (identifiers
as written) and `abstract` (every identifier mapped to one symbol and every number to another, which still
matches code whose variables were only renamed).

This is evidence for a licence review, not a verdict: a long shared run in a trivial idiom (for example a
parameter list) is expected, a long run of non-trivial logic is not.

Run: uv run --with click python dev/hdwgcna/similarity_audit.py --rust <file> [--rust <file> ...] --ref <dir>
"""

import re
from collections import defaultdict
from pathlib import Path

import click

# Languages by suffix; each maps to its line-comment marker and whether C-style block comments exist.
LANGS = {
    ".rs": ("//", True),
    ".c": ("//", True),
    ".h": ("//", True),
    ".cpp": ("//", True),
    ".R": ("#", False),
    ".r": ("#", False),
    ".py": ("#", False),
}

TOKEN = re.compile(
    r"""
    "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*'   # strings
    | [A-Za-z_][A-Za-z_0-9.]*                # identifiers (R allows dots)
    | \d[\d_.eE+\-]*                         # numbers
    | ->|=>|<-|::|&&|\|\||[<>=!]=|%[^%\s]*%  # multi-character operators
    | \S                                     # anything else
    """,
    re.X,
)
IDENT = re.compile(r"[A-Za-z_]")


def strip_comments(text: str, suffix: str) -> str:
    """Remove line and block comments, keeping string literals intact."""
    marker, block = LANGS[suffix]
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
        elif text.startswith(marker, i):
            while i < n and text[i] != "\n":
                i += 1
        elif block and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def tokens(path: Path, abstract: bool) -> list[str]:
    """Comment-free token stream of a file; `abstract` collapses identifiers and numbers."""
    toks = TOKEN.findall(strip_comments(path.read_text(errors="ignore"), path.suffix))
    if not abstract:
        return toks
    return ["I" if IDENT.match(t) else "N" if t[0].isdigit() else t for t in toks]


def ngrams(toks: list[str], n: int) -> dict[tuple, list[int]]:
    """Positions of every n-gram of a token stream."""
    grams = defaultdict(list)
    for i in range(len(toks) - n + 1):
        grams[tuple(toks[i : i + n])].append(i)
    return grams


def compare(rust: list[str], ref: list[str], n: int) -> tuple[int, int, float]:
    """Longest shared run, its start in the Rust stream, and the n-gram Jaccard index."""
    rg, fg = ngrams(rust, n), ngrams(ref, n)
    shared = rg.keys() & fg.keys()
    jaccard = len(shared) / len(rg.keys() | fg.keys()) if (rg or fg) else 0.0
    best, best_at = 0, 0
    for gram in shared:
        for i in rg[gram]:
            for j in fg[gram]:
                if i > 0 and j > 0 and rust[i - 1] == ref[j - 1]:
                    continue  # not the start of a run
                k = n
                while i + k < len(rust) and j + k < len(ref) and rust[i + k] == ref[j + k]:
                    k += 1
                if k > best:
                    best, best_at = k, i
    return best, best_at, jaccard


def reference_files(root: Path) -> list[Path]:
    """Source files of a reference tree, without build output or generated docs."""
    skip = {"target", "docs", ".git", "man"}
    return sorted(
        p for p in root.rglob("*") if p.suffix in LANGS and p.is_file() and not skip & set(p.parts)
    )


def audit(rust_files: list[Path], ref_root: Path, n: int, top: int) -> list[tuple]:
    """For each Rust file, the `top` most similar reference files in each view."""
    rows = []
    refs = reference_files(ref_root)
    for rf in rust_files:
        for view in (False, True):
            rust = tokens(rf, view)
            scored = []
            for ref in refs:
                run, at, jac = compare(rust, tokens(ref, view), n)
                scored.append((run, jac, ref, at))
            for run, jac, ref, at in sorted(scored, key=lambda s: (-s[0], -s[1]))[:top]:
                rows.append((rf.name, "abstract" if view else "raw", ref.relative_to(ref_root).as_posix(), run, f"{jac:.4f}", at))
    return rows


@click.command()
@click.option("--rust", "rust", multiple=True, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--ref", "ref", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--ngram", default=8, show_default=True, help="Token n-gram length used for Jaccard and run seeding.")
@click.option("--top", default=3, show_default=True, help="Most similar reference files reported per Rust file and view.")
@click.option("--out", type=click.Path(path_type=Path), help="Also write the rows as TSV.")
def main(rust, ref, ngram, top, out):
    """Report the longest shared token run of Rust files against one reference tree."""
    rows = audit(list(rust), ref, ngram, top)
    header = "rust_file\tview\treference_file\tlongest_run_tokens\tjaccard\trust_token_start"
    lines = [header] + ["\t".join(map(str, r)) for r in rows]
    click.echo("\n".join(lines))
    if out:
        out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
