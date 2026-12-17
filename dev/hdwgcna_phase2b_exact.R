# Exact-SVD module eigengenes of a Phase 2B validation subset, next to hdWGCNA's irlba ones (mes.f64).
# Run from the repository root:
#   R_LIBS=<lib> Rscript dev/hdwgcna_phase2b_exact.R <subset.rds> <ref_dir>/seedN
# Reads modules_network.tsv and me_cols.txt of the reference run and writes mes_exact.f64 (+ .dim) there, cells x
# me_cols, row-major like mes.f64. Seurat ScaleData on the `data` layer (centre, sd with n - 1, clip above at
# scale.max = 10), then the SVD of cells x genes without re-centring (what RunPCA does to scale.data), u1 * d1, sign by
# the correlation with the per-cell mean of the unscaled data (ComputeModuleEigengene).
suppressMessages(library(Seurat))
args <- commandArgs(trailingOnly = TRUE)
o <- readRDS(args[1]); ref <- args[2]
modules <- read.delim(file.path(ref, "modules_network.tsv"), stringsAsFactors = FALSE)
cols <- readLines(file.path(ref, "me_cols.txt"))
cells <- readLines(file.path(ref, "me_cells.txt"))
stopifnot(identical(cells, colnames(o)))
dat <- as.matrix(GetAssayData(o, assay = "RNA", layer = "data")[modules$gene_name, , drop = FALSE])
me <- sapply(cols, function(m) {
  x <- t(dat[modules$gene_name[modules$module == m], , drop = FALSE])
  z <- scale(x); z[z > 10] <- 10; z[is.na(z)] <- 0
  s <- svd(z, nu = 1, nv = 1); e <- s$u[, 1] * s$d[1]
  if (cor(rowMeans(x), e) < 0) -e else e
})
writeBin(as.numeric(t(me)), file.path(ref, "mes_exact.f64"))
writeLines(paste(dim(me), collapse = " "), file.path(ref, "mes_exact.f64.dim"))
irlba <- matrix(readBin(file.path(ref, "mes.f64"), "double", n = length(me)), ncol = ncol(me), byrow = TRUE)
cat("irlba vs exact, relative per programme:", format(apply(abs(irlba - me), 2, max) / apply(abs(me), 2, max)), "\n")
