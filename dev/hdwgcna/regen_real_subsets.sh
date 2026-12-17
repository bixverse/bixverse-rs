#!/bin/zsh
# Rebuilds the real-data validation inputs from the Zhou 2020 control dataset and reports whether each step is
# byte-identical to an existing scratch tree (default: projects/tmp/hdwgcna-phase2).
# Run from the repository root:
#   R_LIBS=<pinned lib> dev/hdwgcna/regen_real_subsets.sh <work_dir> [<compare_dir>]
# Needs ~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds (sha256 below). Its original download URL is not recorded.
# Only the small preset and its seed-1 R reference are rebuilt (about a minute); the medium preset is the same recipe
# with `medium`. The reseeded rs_* runs are stochastic by design and are not expected to reproduce.
set -u
rds=~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds
want=b270f152b0b7c8a3d0c1788643318c4a5a1233599a70d87e19d9b190edaa6627
[[ $# -ge 1 ]] || { echo "usage: regen_real_subsets.sh <work_dir> [<compare_dir>]"; exit 2; }
work=$1; cmp=${2:-../../../tmp/hdwgcna-phase2}
[[ "$(sha256sum < $rds | cut -d' ' -f1)" == "$want" ]] || { echo "Zhou_2020_control.rds is missing or its sha256 differs from $want"; exit 1; }
Rscript dev/hdwgcna/r-env/check.R || exit 1
rc=0
same() { [[ "$(sha256sum < $1 | cut -d' ' -f1)" == "$(sha256sum < $2 | cut -d' ' -f1)" ]] && echo "identical  $3" || { echo "DIFFERS    $3"; rc=1; }; }
Rscript dev/export_hdwgcna_zhou.R $rds $work/zhou > /dev/null 2>&1 || { echo "export failed"; exit 1; }
for f in counts.bin genes.txt cells.tsv harmony.f64; do same $work/zhou/$f $cmp/zhou/$f zhou/$f; done
Rscript dev/hdwgcna_make_subset.R $work/zhou $cmp/ref/seed1 $work/small small 1 > /dev/null 2>&1 || { echo "subset failed"; exit 1; }
for f in counts.bin genes.txt cells.tsv harmony.f64 network_genes.txt; do same $work/small/$f $cmp/subsets/small/$f small/$f; done
# the R reference runs on the subset object, not on the full dataset
Rscript dev/hdwgcna_phase2_reference.R $work/small/subset.rds $work/ref_small 1 $work/small/network_genes.txt > /dev/null 2>&1 || { echo "reference failed"; exit 1; }
for f in datexpr.f64 metacells.tsv power_table.tsv modules_network.tsv modules_kme_reassigned.tsv hubs.tsv mes.f64 hmes.f64 module_levels_final.txt; do
  same $work/ref_small/seed1/$f $cmp/ref_small/seed1/$f ref_small/$f
done
exit $rc
