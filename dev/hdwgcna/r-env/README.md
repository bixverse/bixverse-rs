# R oracle environment

The pinned packages the hdWGCNA references and parity generators run against (`versions.tsv`, R 4.6.2).

One variable sets where they live:

```sh
export HDWGCNA_R_LIB=~/.local/share/R/hdwgcna-oracle   # the default when unset
```

From the repository root:

```sh
Rscript dev/hdwgcna/r-env/install.R   # builds the pinned CRAN, Bioconductor and local packages into $HDWGCNA_R_LIB
Rscript dev/hdwgcna/r-env/check.R     # exit 0 when R and every pinned package match versions.tsv
```

`install.R` and `check.R` read only `HDWGCNA_R_LIB`. The generators and the `regen_*` scripts take their library from R's own `R_LIBS`, so point it at the same place when you run them:

```sh
R_LIBS="$HDWGCNA_R_LIB" Rscript dev/hdwgcna/dtc_random_parity.R <file> 600
```

The `prerequisite` rows (Seurat stack, harmony, Matrix, ...) are not installed by `install.R`; `check.R` reports them if they are missing. The library is outside the repository and outside any session scratch directory, so it survives a reboot.
