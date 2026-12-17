# Probe: single-set blockwiseConsensusModules gene reassignment versus reassignThresholdPS.
# Run from the repository root: R_LIBS=/tmp/bixverse-hdwgcna-r-lib Rscript dev/probes/hdwgcna_reassignment_threshold.R
# WGCNA's test is pchisq(bestScore, 1, log.p = TRUE) - pchisq(moduleScore, 1, log.p = TRUE) < log(threshold),
# for candidates with bestScore > moduleScore. pchisq is increasing, so the left side is >= 0 and the test can
# only pass for threshold > 1. Part 1 checks that on random scores; part 2 compares labels at the hdWGCNA
# default (1e-4) with reassignment effectively off (1e-300), and with threshold 1e6 as a positive control.
suppressMessages(library(WGCNA)); disableWGCNAThreads()
set.seed(1)
bad <- 0
for (i in 1:2e5) {
  m <- runif(1, 0, 40); b <- m + rexp(1, 0.5)
  if ((pchisq(b, 1, log.p = TRUE) - pchisq(m, 1, log.p = TRUE)) < 0) bad <- bad + 1
}
cat("random candidate pairs with pBest - pModule < 0:", bad, "\n")
run <- function(X, th) blockwiseConsensusModules(list(list(data = X)), power = 3, networkType = "signed",
  TOMType = "signed", TOMDenom = "min", deepSplit = 4, pamStage = FALSE, detectCutHeight = 0.995,
  minModuleSize = 12, mergeCutHeight = 0, saveConsensusTOMs = FALSE, verbose = 0, numericLabels = TRUE,
  reassignThresholdPS = th)$colors
for (seed in 1:12) {
  set.seed(seed); ns <- 36
  f <- matrix(rnorm(ns * 3), ns); X <- sapply(1:50, function(g) f[, 1 + g %% 3] * runif(1, 0.1, 1.2) + rnorm(ns))
  a <- run(X, 1e-4); b <- run(X, 1e-300); c <- run(X, 1e6)
  cat(sprintf("dataset %2d: default==off %s  threshold 1e6 changes %d genes\n", seed, identical(a, b), sum(a != c)))
}
