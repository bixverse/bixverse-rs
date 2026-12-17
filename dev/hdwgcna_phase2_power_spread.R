# R-vs-R spread of the soft-power stage: metacells, datExpr and the power table over several seeds.
# The metacell draw is random, so the power hdWGCNA picks is a distribution, not a value; the Rust run is
# judged against it. Run: R_LIBS=<lib> Rscript dev/hdwgcna_phase2_power_spread.R <rds> <out.tsv> <seed> [<seed> ...]
suppressMessages({library(Seurat); library(hdWGCNA); library(WGCNA)}); disableWGCNAThreads()
args <- commandArgs(trailingOnly = TRUE)
o <- SeuratObject::UpdateSeuratObject(readRDS(args[1]))
o <- SetupForWGCNA(o, gene_select = "fraction", fraction = 0.05, wgcna_name = "tutorial")
for (seed in as.integer(args[-(1:2)])) {
  set.seed(seed)
  x <- MetacellsByGroups(o, group.by = c("cell_type", "Sample"), reduction = "harmony", k = 25, max_shared = 10, ident.group = "cell_type")
  x <- NormalizeMetacells(x)
  x <- SetDatExpr(x, group_name = "INH", group.by = "cell_type", assay = "RNA", layer = "data")
  x <- TestSoftPowers(x, networkType = "signed")
  pt <- GetPowerTable(x)
  p <- min(subset(pt, SFT.R.sq >= 0.8 & Power > 3)$Power)
  row <- data.frame(seed = seed, n_inh = nrow(GetDatExpr(x)), power = p, r2_7 = pt$SFT.R.sq[pt$Power == 7], r2_8 = pt$SFT.R.sq[pt$Power == 8])
  write.table(row, args[2], sep = "\t", quote = FALSE, row.names = FALSE, col.names = !file.exists(args[2]), append = TRUE)
  cat(unlist(row), "\n")
}
