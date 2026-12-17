# Probe 2: recover the core-scatter statistic of cutreeHybrid (pamStage = FALSE) by bisection.
# Tree: two caterpillar branches A (leaves 1..nA) and B, joined at height `join`. distM is set freely
# (the hclust tree is fixed), so scatter is controlled. minAbsGap = 0, cutHeight explicit.
# For each distM we find the smallest maxAbsCoreScatter at which A becomes a cluster.
suppressMessages(library(dynamicTreeCut))
make_tree <- function(nA, nB, join = 6) {
  n <- nA + nB; U <- matrix(join, n, n)
  for (i in 1:nA) for (j in 1:nA) U[i, j] <- 1 + 0.01 * max(i, j)
  for (i in 1:nB) for (j in 1:nB) U[nA + i, nA + j] <- 1 + 0.01 * max(i, j)
  diag(U) <- 0; hclust(as.dist(U), "average")
}
flip_point <- function(h, D, nA, N0, lo = 0, hi = 20) {
  is_cl <- function(ms) { l <- suppressMessages(cutreeHybrid(h, D, minClusterSize = N0, pamStage = FALSE, cutHeight = 10,
      maxAbsCoreScatter = ms, minAbsGap = 0, verbose = 0))$labels; length(unique(l[1:nA])) == 1 && l[1] != 0 && l[nA + 1] != 0 && l[nA + 1] != l[1] }
  if (!is_cl(hi)) return(NA); for (k in 1:40) { mid <- (lo + hi) / 2; if (is_cl(mid)) hi <- mid else lo <- mid }; hi
}
nA <- 30; nB <- 30; N0 <- 10; h <- make_tree(nA, nB); n <- nA + nB
base <- matrix(0.05, n, n); diag(base) <- 0
cat("order check (leaf order of A by join):", head(h$order, 3), "\n")
# (a) uniform within A
D <- base; D[1:nA, 1:nA] <- 2; diag(D) <- 0; cat("uniform 2.0           ->", flip_point(h, D, nA, N0), "\n")
# (b) first k leaves (join order) = u, remaining pairs = v
for (k in c(5, 10, 15, 20)) { D <- base; D[1:nA, 1:nA] <- 3; D[1:k, 1:k] <- 1; diag(D) <- 0
  cat(sprintf("first %2d pairs=1, rest=3 -> %.6f   (mean over all A pairs = %.6f)\n", k, flip_point(h, D, nA, N0), mean(D[1:nA, 1:nA][upper.tri(D[1:nA, 1:nA])]))) }
# (c) last k leaves = high
for (k in c(5, 10)) { D <- base; D[1:nA, 1:nA] <- 1; D[(nA - k + 1):nA, 1:nA] <- 4; D[1:nA, (nA - k + 1):nA] <- 4; diag(D) <- 0
  cat(sprintf("last %2d leaves far (4), rest=1 -> %.6f\n", k, flip_point(h, D, nA, N0))) }
cat("---- which entries of distM does the statistic respond to? ----\n")
D <- base; D[1:nA, 1:nA] <- 2; diag(D) <- 0
for (cross in c(0.05, 0.3, 1.0)) { E <- D; E[1:nA, (nA+1):n] <- cross; E[(nA+1):n, 1:nA] <- cross
  cat(sprintf("A-B entries = %.2f -> flip %.6f\n", cross, flip_point(h, E, nA, N0))) }
for (wb in c(0.05, 0.5, 2)) { E <- D; E[(nA+1):n, (nA+1):n] <- wb; diag(E) <- 0
  cat(sprintf("within-B entries = %.2f -> flip %.6f\n", wb, flip_point(h, E, nA, N0))) }
