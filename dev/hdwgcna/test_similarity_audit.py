"""Self-test of similarity_audit.py: a planted span must be found, unrelated code must not be."""

from pathlib import Path

from click.testing import CliRunner

from similarity_audit import main, tokens

REF = Path(__file__).resolve().parents[4] / "references" / "hdwgcna"


def run(rust: Path, ref: Path):
    res = CliRunner().invoke(main, ["--rust", str(rust), "--ref", str(ref), "--top", "1"])
    assert res.exit_code == 0, res.output
    rows = [l.split("\t") for l in res.output.strip().splitlines()[1:]]
    return {r[1]: r for r in rows}


def test_planted_span_is_found_even_with_renamed_variables(tmp_path):
    src = (REF / "hdWGCNA/R/ModuleConnectivity.R").read_text().splitlines()
    # 30 code lines; an R comment is not a Rust comment, so leave them out of the planted file
    span = [l for l in src[30:90] if not l.lstrip().startswith("#")][:30]
    # comment-free Rust-looking wrapper around the copied lines, plus a renamed copy
    planted = tmp_path / "planted.rs"
    planted.write_text("fn f() {\n" + "\n".join(span) + "\n}\n")
    out = run(planted, REF / "hdWGCNA")
    n_ref = len(tokens(REF / "hdWGCNA/R/ModuleConnectivity.R", False))
    assert out["raw"][2] == "R/ModuleConnectivity.R"
    assert int(out["raw"][3]) >= 0.8 * len(tokens(planted, False)) - 10
    assert int(out["abstract"][3]) >= int(out["raw"][3])
    assert n_ref > int(out["raw"][3])
    renamed = tmp_path / "renamed.rs"
    renamed.write_text(planted.read_text().replace("modules", "mods").replace("kMEs", "kmx").replace("seurat_obj", "so"))
    assert int(run(renamed, REF / "hdWGCNA")["abstract"][3]) >= 0.8 * len(tokens(renamed, True)) - 10


def test_unrelated_code_has_only_short_runs(tmp_path):
    unrelated = tmp_path / "u.rs"
    unrelated.write_text("pub fn gcd(mut a: u64, mut b: u64) -> u64 {\n while b != 0 { let t = b; b = a % b; a = t; }\n a\n}\n")
    assert int(run(unrelated, REF / "WGCNA")["raw"][3]) < 15
