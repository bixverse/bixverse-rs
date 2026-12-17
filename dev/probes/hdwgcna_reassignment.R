# Compare WGCNA's two public workflows with a candidate in the wrong input block.
# Run with WGCNA 1.74. No TOM files are written.
suppressMessages(library(WGCNA))
stopifnot(as.character(packageVersion("WGCNA")) == "1.74")
set.seed(91)
a <- rep(c(1, -1), each = 32)
b <- rep(rep(c(1, -1), each = 16), 2)
x <- cbind(matrix(rep(a, 12), 64), a + 1.4 * b, matrix(rep(b, 12), 64)) +
  matrix(rnorm(1600, sd = 0.08), 64)
blocks <- rep(1:2, c(13, 12))
for (threshold in c(0, 1e-4)) {
  common <- list(blocks = blocks, power = 2, networkType = "signed", TOMType = "signed",
                 pamStage = FALSE, minModuleSize = 5, mergeCutHeight = 0, numericLabels = TRUE,
                 nThreads = 1, verbose = 0)
  single <- do.call(blockwiseModules, c(list(datExpr = x, reassignThreshold = threshold), common))
  consensus <- do.call(blockwiseConsensusModules,
                       c(list(multiExpr = list(list(data = x)), reassignThresholdPS = threshold,
                              saveIndividualTOMs = FALSE, useDiskCache = FALSE), common))
  moved <- function(result) unname(result$colors[13] == result$colors[14])
  cat(sprintf("threshold=%g blockwiseModules=%s blockwiseConsensusModules=%s\n",
              threshold, moved(single), moved(consensus)))
}
# Stress the single-set consensus path with a fixed three-module TOM and a candidate
# whose kME is much higher to two competing modules than to its assigned module.
# This is a negative control for the documented reassignment path, not proof that
# consensus reassignment is globally inactive.
n <- 24
a <- rep(c(1, -1), each = 12)
b <- rep(rep(c(1, -1), each = 6), 2)
c <- rep(rep(c(1, 1, -1, -1), each = 3), 2)
set.seed(91)
x <- cbind(matrix(rep(a, 7), n), -a + 3 * b, matrix(rep(b, 8), n), matrix(rep(c, 8), n)) +
  matrix(rnorm(n * 24, sd = 0.08), n)
multi_expr <- list(list(data = x))
tom_info <- consensusTOM(
  multi_expr, saveIndividualTOMs = FALSE, useDiskCache = FALSE,
  saveConsensusTOMs = FALSE, returnTOMs = TRUE, verbose = 0
)
group <- rep(1:3, c(8, 8, 8))
fixed_tom <- outer(group, group, function(u, v) ifelse(u == v, 0.9, 0.1))
diag(fixed_tom) <- 1
tom_info$consensusTOM[[1]] <- as.dist(fixed_tom)
candidate_kme <- cor(
  x, moduleEigengenes(x, c(rep(1, 8), rep(2, 8), rep(3, 8)))$eigengenes
)[8, ]
cat("fixed-TOM candidate kME:", paste(round(candidate_kme, 7), collapse = " "), "\n")
for (threshold in c(0, 1e-8, 1e-4, 0.1, 1, 2, 10, 100)) {
  result <- blockwiseConsensusModules(
    multi_expr, consensusTOMInfo = tom_info, useDiskCache = FALSE,
    pamStage = FALSE, minModuleSize = 5, minKMEtoStay = -1, minCoreKME = -1,
    mergeCutHeight = 0, reassignThresholdPS = threshold,
    numericLabels = TRUE, verbose = 0
  )
  cat(sprintf("fixed-TOM threshold=%g candidate-module=%d\n",
              threshold, result$colors[8]))
  stopifnot(result$colors[8] == 1)
}
