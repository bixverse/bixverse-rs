# Probe 6: does a merged branch that later fails the cluster test fall apart into the parts that
# would have been clusters? Tree: ((A,B) at J1, C at J2). A,B pass scatter but fail gap at J1;
# the union (A+B) has a large core scatter because cross distances are big; C is tight and far.
suppressMessages(library(dynamicTreeCut))
caterpillar <- function(idx, U, base) { for (i in seq_along(idx)) for (j in seq_along(idx)) U[idx[i], idx[j]] <- base + 0.01 * max(i, j); U }
run <- function(cross, J1 = 2, J2 = 6, maxcs = 1.0, gap = 1.7) {
  nA <- 30; nB <- 30; nC <- 30; n <- 90; A <- 1:30; B <- 31:60; C <- 61:90
  U <- matrix(J2, n, n); U[c(A, B), c(A, B)] <- J1; U <- caterpillar(A, U, 1); U <- caterpillar(B, U, 1); U <- caterpillar(C, U, 1); diag(U) <- 0
  h <- hclust(as.dist(U), "average")
  D <- matrix(0.05, n, n); D[A, A] <- .5; D[B, B] <- .5; D[A, B] <- cross; D[B, A] <- cross; D[C, C] <- .2; diag(D) <- 0
  l <- suppressMessages(cutreeHybrid(h, D, minClusterSize = 10, pamStage = FALSE, cutHeight = 40, maxAbsCoreScatter = maxcs, minAbsGap = gap, verbose = 0))$labels
  paste0("A:", paste(unique(l[A]), collapse = "/"), " B:", paste(unique(l[B]), collapse = "/"), " C:", paste(unique(l[C]), collapse = "/"))
}
cat("---- revisit ----\n")
cat("cross=3 (union scatter high):", run(3), "\n")
cat("cross=0.5 (union scatter low):", run(0.5), "\n")
