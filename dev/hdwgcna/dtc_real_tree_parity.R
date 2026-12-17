# Real-tree parity input: for each hdWGCNA reference run, the dendrogram WGCNA built and R's cutreeHybrid labels on it.
# Run: R_LIBS=<lib> Rscript dev/hdwgcna/dtc_real_tree_parity.R <out_file> <ref_dir/seedN> [<ref_dir/seedN> ...]
# Each ref dir is an output of dev/hdwgcna_phase2_reference.R: it holds wgcna_params.R and TOM/INH_TOM.rda (the
# consensus TOM blockwiseConsensusModules saved). The tree is hclust(1 - TOM, "average") as in WGCNA, and the cut uses
# the run's own deepSplit, detectCutHeight, minModuleSize and pamStage = FALSE (stage 1 only, what this code implements).
# Same file format as dtc_random_parity.R, so crates/bixverse-methods/tests/dtc_random_parity.rs reads it unchanged.
suppressMessages(library(dynamicTreeCut))
args <- commandArgs(trailingOnly = TRUE)
out_file <- args[1]; dirs <- args[-1]
fmt <- function(v) paste(sprintf("%.17g", v), collapse = " ")
lines <- character()
for (i in seq_along(dirs)) {
  p <- dget(file.path(dirs[i], "wgcna_params.R"))
  stopifnot(isFALSE(p$pamStage))
  e <- new.env(); load(file.path(dirs[i], "TOM", "INH_TOM.rda"), e)
  d <- as.dist(1 - get(ls(e)[1], e)); n <- attr(d, "Size")
  h <- hclust(d, "average")
  r <- cutreeHybrid(h, as.matrix(d), cutHeight = p$detectCutHeight, minClusterSize = p$minModuleSize,
                    deepSplit = p$deepSplit, pamStage = FALSE, verbose = 0)
  a <- ifelse(h$merge[, 1] < 0, -h$merge[, 1] - 1, n + h$merge[, 1] - 1)
  b <- ifelse(h$merge[, 2] < 0, -h$merge[, 2] - 1, n + h$merge[, 2] - 1)
  lines <- c(lines,
    sprintf("CASE %d %s %d %d %d height %.17g", i, gsub("/", "_", sub("^.*/([^/]+/seed[0-9]+)$", "\\1", dirs[i])), n,
            p$minModuleSize, p$deepSplit, p$detectCutHeight),
    paste("A", paste(a, collapse = " ")), paste("B", paste(b, collapse = " ")),
    paste("H", fmt(h$height)), paste("D", fmt(as.vector(d))),
    paste("L", paste(as.integer(r$labels), collapse = " ")))
  cat(sprintf("%s: %d genes, %d clusters, %d unassigned\n", dirs[i], n, max(r$labels), sum(r$labels == 0)))
}
writeLines(c(sprintf("# dynamicTreeCut %s, R %s, real trees", packageVersion("dynamicTreeCut"), getRversion()), lines), out_file)
