# Checks the Harmony design dumps of one reference seed directory (written by dev/hdwgcna_phase2_reference.R).
# Run: Rscript dev/hdwgcna_check_harmony_dumps.R <ref_seed_dir>
# Asserts the dumps agree with the eigengenes the same run wrote (column 1 up to the sign rule), then prints the R noise
# floor: |r| of Harmony PC1 between two direct calls with different seeds.
d <- commandArgs(trailingOnly = TRUE)[1]
rd <- function(f) { dm <- as.integer(strsplit(readLines(paste0(f, ".dim")), " ")[[1]]); matrix(readBin(f, "double", prod(dm)), dm[1], dm[2], byrow = TRUE) }
mods <- readLines(file.path(d, "module_levels_network.txt"))
me <- rd(file.path(d, "mes.f64")); colnames(me) <- readLines(file.path(d, "me_cols.txt"))
hme <- rd(file.path(d, "hmes.f64")); colnames(hme) <- readLines(file.path(d, "hme_cols.txt"))
n <- nrow(me); stopifnot(length(readLines(file.path(d, "me_pca_cells.txt"))) == n)
cat(sprintf("%-14s %4s %10s %10s %10s %10s\n", "module", "dims", "me-gap", "hme-gap", "rep-vs-hme", "noise-r"))
for (m in mods) {
  f <- function(sub, suffix = ".f64") file.path(d, sub, paste0(m, suffix))
  stopifnot(file.exists(f("me_pca")), file.exists(f("hme_pca")), file.exists(f("hme_rep", "_s11.f64")), file.exists(f("hme_rep", "_s12.f64")))
  pca <- rd(f("me_pca")); hp <- rd(f("hme_pca")); r11 <- rd(f("hme_rep", "_s11.f64")); r12 <- rd(f("hme_rep", "_s12.f64"))
  stopifnot(nrow(pca) == n, all(dim(pca) == dim(hp)), all(dim(pca) == dim(r11)))
  me_gap <- max(abs(pca[, 1] - me[, m])); hme_gap <- max(abs(hp[, 1] - hme[, m]))
  stopifnot(me_gap < 1e-12, hme_gap < 1e-12)
  rr <- abs(cor(r11[, 1], hp[, 1]))
  cat(sprintf("%-14s %4d %10.1e %10.1e %10.6f %10.6f\n", m, ncol(pca), me_gap, hme_gap, rr, abs(cor(r11[, 1], r12[, 1]))))
}
cat("ok\n")
