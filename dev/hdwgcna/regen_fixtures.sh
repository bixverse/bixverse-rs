#!/bin/zsh
# Regenerates every hdWGCNA fixture and reports whether it is byte-identical to the committed file.
# Run from the repository root:  R_LIBS=<lib> dev/hdwgcna/regen_fixtures.sh
# Checks the R environment first (dev/hdwgcna/r-env/check.R). Exit 0 when every fixture is identical, 1 otherwise.
# Committed fixtures are restored afterwards, so the working tree is unchanged either way.
set -u
Rscript dev/hdwgcna/r-env/check.R || exit 1
gens=(
  gen_hdwgcna_fixtures gen_hdwgcna_softpower_fixtures gen_hdwgcna_trimming_fixtures gen_dynamictreecut_fixtures
  gen_hdwgcna_prep_fixtures gen_hdwgcna_chain_fixtures gen_hdwgcna_modules_fixtures gen_module_programmes_fixtures
)
rc=0
for g in $gens; do
  # the fixture a generator writes is named in its own source
  out=$(grep -oE 'crates/[a-z-]+/tests/[a-z_]+/mod\.rs' dev/$g.R | sort -u)
  [[ -n "$out" ]] || { echo "NO OUTPUT PATH  $g"; rc=1; continue; }
  Rscript dev/$g.R > /dev/null 2>&1 || { echo "GENERATOR FAILED  $g"; rc=1; continue; }
  rustfmt --edition 2024 $out
  if git diff --quiet -- $out; then echo "identical  $out"; else echo "DIFFERS    $out ($(git diff --numstat -- $out | cut -f1,2 | tr '\t' '/') lines +/-)"; rc=1; fi
  git checkout -q -- $out
done
exit $rc
