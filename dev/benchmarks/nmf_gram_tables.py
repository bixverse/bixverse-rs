"""Turn the `GP` lines of `nmf_gram_probe` runs into a CSV and markdown tables.

Each run log holds the stdout of one pass of one arm (`seq`, `default`, `par`),
with every line prefixed by `p<pass> `. Usage:

    python3 dev/benchmarks/nmf_gram_tables.py runs/*.log \
        --csv-out dev/benchmarks/nmf-gram-threshold-timings.csv
"""

import csv
import re
import statistics as st
from collections import defaultdict

import click

KV = re.compile(r"(\w+)=('[^']*'|\S+)")
THRESHOLD = 50_000_000
ARMS = ("seq", "default", "par")


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path) as fh:
            for line in fh:
                m = re.match(r"p(\d+) GP (micro|fit) ", line)
                if m:
                    d = {k: v.strip("'") for k, v in KV.findall(line)}
                    rows.append({"pass": m.group(1), "row": m.group(2), **d})
    return rows


def micro_table(rows, t):
    cell = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["row"] == "micro" and int(r["t"]) == t:
            cell[(r["kind"], int(r["k"]), round(float(r["ops"]), -5))][r["arm"]].append(
                float(r["ms_median"])
            )
    ks = sorted({k for _, k, _ in cell})
    ops = sorted({o for _, _, o in cell})
    head = "| ops (long x k^2) | " + " | ".join(f"{kind} k={k}" for kind in "wh" for k in ks) + " |"
    out = [head, "|---|" + "---|" * (2 * len(ks))]
    for o in ops:
        cols = []
        for kind in "wh":
            for k in ks:
                a = cell[(kind, k, o)]
                cols.append(f"{st.median(a['seq']) / st.median(a['par']):.2f}" if a else "")
        mark = " (stock gate)" if abs(o - THRESHOLD) < 1e5 else ""
        out.append(f"| {o / 1e6:,.0f}M{mark} | " + " | ".join(cols) + " |")
    return "\n".join(out)


def fit_table(rows, datasets):
    cell = defaultdict(lambda: defaultdict(list))
    info = {}
    hashes = defaultdict(set)
    for r in rows:
        if r["row"] == "fit" and r["ds"] in datasets:
            key = (r["ds"], r["tier"], int(r["k"]), int(r["t"]))
            cell[key][r["arm"]].append(float(r["ms"]))
            info[key] = (int(r["m"]), int(r["n"]), int(r["ops_w"]), int(r["ops_h"]), int(r["iters"]))
            hashes[key].add(r["wh"])
    out = [
        "| data | genes | k | threads | W Gram ops | H Gram ops | seq ms | stock ms | par ms | stock / seq | par / seq | gate | same bits |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(cell):
        a = cell[key]
        s, d, p = (st.median(a[x]) for x in ARMS)
        _, _, ow, oh, _ = info[key]
        crossed = [n for n, o in (("W", ow), ("H", oh)) if o >= THRESHOLD]
        gate = "parallel " + "+".join(crossed) if crossed else "sequential"
        out.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {ow / 1e6:,.1f}M | {oh / 1e6:,.1f}M "
            f"| {s:,.0f} | {d:,.0f} | {p:,.0f} | {d / s:.2f}x | {p / s:.2f}x | {gate} "
            f"| {'yes' if len(hashes[key]) == 1 else 'NO'} |"
        )
    return "\n".join(out)


@click.command()
@click.argument("logs", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--csv-out", required=True, type=click.Path())
def main(logs, csv_out):
    rows = read_rows(logs)
    keys = sorted({k for r in rows for k in r})
    with open(csv_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    click.echo(f"{len(rows)} rows written to {csv_out}")
    for t in (16, 8):
        click.echo(f"\n### Gram alone, seq / par at {t} threads (above 1 means parallel is faster)\n")
        click.echo(micro_table(rows, t))
    click.echo("\n### Fits on real data\n")
    click.echo(fit_table(rows, {"kang", "pbmc3k"}))


if __name__ == "__main__":
    main()
