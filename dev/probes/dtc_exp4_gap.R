# Probe 4: recover the gap statistic. Core scatter is loose (maxAbsCoreScatter = 50) so only the gap binds.
# The flip point is the largest minAbsGap at which branch A is still a cluster separate from B.
source("dev/probes/dtc_exp2_scatter.R", echo = FALSE) -> .quiet
gap_flip <- function(h, D, nA, N0, hi = 30) {
  is_cl <- function(g) { l <- suppressMessages(cutreeHybrid(h, D, minClusterSize = N0, pamStage = FALSE, cutHeight = 40,
      maxAbsCoreScatter = 50, minAbsGap = g, verbose = 0))$labels; length(unique(l[1:nA])) == 1 && l[1] != 0 && l[nA+1] != 0 && l[nA+1] != l[1] }
  lo <- 0; if (!is_cl(lo)) return(NA); for (k in 1:40) { mid <- (lo + hi) / 2; if (is_cl(mid)) lo <- mid else hi <- mid }; lo
}
cat("---- gap ----\n")
nA <- 30; nB <- 30; N0 <- 10; n <- nA + nB
for (join in c(4, 6, 9)) for (s in c(0.5, 2)) {
  h <- make_tree(nA, nB, join); D <- matrix(0.05, n, n); D[1:nA, 1:nA] <- s; diag(D) <- 0
  cat(sprintf("join=%g scatter=%g -> gap flip %.6f   (join-scatter=%.4f, join-1.30=%.4f)\n", join, s, gap_flip(h, D, nA, N0), join - s, join - 1.30))
}
cat("---- gap with non-uniform within-branch distances ----\n")
nA <- 30; nB <- 30; N0 <- 10; n <- nA + nB; join <- 6; h <- make_tree(nA, nB, join)
D <- matrix(0.05, n, n); D[1:nA, 1:nA] <- 3; D[1:10, 1:10] <- 1; diag(D) <- 0   # core (first 10 by join order) = 1, rest = 3
A <- D[1:nA, 1:nA]; up <- A[upper.tri(A)]
cat(sprintf("gap flip %.6f | join-core(1)=%.4f join-meanAll=%.4f join-median=%.4f join-max=%.4f\n", gap_flip(h, D, nA, N0), join - 1, join - mean(up), join - median(up), join - max(up)))
D2 <- D; D2[(nA+1):n, (nA+1):n] <- 0.5; diag(D2) <- 0   # does B's scatter affect A's gap?
cat(sprintf("with B scatter 0.5: gap flip %.6f\n", gap_flip(h, D2, nA, N0)))
