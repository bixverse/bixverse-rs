#!/bin/zsh
# Regenerates the medium-subset seed-1 R reference and the reseeded rs_* R references (small seeds 1-4, medium seeds 1-3)
# with the current generators, plus the exact-SVD eigengenes the 2B example reads next to them.
# Run from the repository root:  R_LIBS=<pinned lib> dev/hdwgcna/regen_pending_references.sh <work_dir> [<full_ref_dir>]
# Inputs: ~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds (sha256 checked), and <full_ref_dir>/seed1, the full-data
# reference run that dev/hdwgcna_make_subset.R reads the full-data grey genes from (not rebuilt here; about hours).
# Layout written: <work_dir>/{zhou,small,medium,ref_small,ref_medium,rs_small,rs_medium}.
set -eu
rds=~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds
want=b270f152b0b7c8a3d0c1788643318c4a5a1233599a70d87e19d9b190edaa6627
[[ $# -ge 1 ]] || { echo "usage: regen_pending_references.sh <work_dir> [<full_ref_dir>]"; exit 2; }
work=$1; full=${2:-../../../tmp/hdwgcna-phase2/ref}
[[ "$(sha256sum < $rds | cut -d' ' -f1)" == "$want" ]] || { echo "Zhou_2020_control.rds is missing or its sha256 differs"; exit 1; }
Rscript dev/hdwgcna/r-env/check.R
Rscript dev/export_hdwgcna_zhou.R $rds $work/zhou > /dev/null 2>&1
for preset in small medium; do
  Rscript dev/hdwgcna_make_subset.R $work/zhou $full/seed1 $work/$preset $preset 1 > /dev/null 2>&1
done
run() { # <preset> <out_name> <seed> [reseed]
  if [[ ${4:-} == reseed ]]; then export HDWGCNA_RESEED_METACELLS=1; else unset HDWGCNA_RESEED_METACELLS; fi
  Rscript dev/hdwgcna_phase2_reference.R $work/$1/subset.rds $work/$2 $3 $work/$1/network_genes.txt > /dev/null 2>&1
  Rscript dev/hdwgcna_phase2b_exact.R $work/$1/subset.rds $work/$2/seed$3 > /dev/null 2>&1
  echo "done $2/seed$3"
}
run medium ref_medium 1
for s in 1 2 3 4; do run small rs_small $s reseed; done
for s in 1 2 3; do run medium rs_medium $s reseed; done
