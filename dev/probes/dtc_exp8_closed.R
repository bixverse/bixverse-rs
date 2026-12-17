# Probe 8: an open branch A joins an already-closed pair of clusters (B1, B2) at height J2.
# B1, B2 are tight and separated at J1 = 2 (both close). A then joins at J2 = 6.
suppressMessages(library(dynamicTreeCut))
caterpillar <- function(idx, U, base) { for (i in seq_along(idx)) for (j in seq_along(idx)) U[idx[i], idx[j]] <- base + 0.01 * max(i, j); U }
run <- function(nA, sA, J2 = 6, gap = 1.7, maxcs = 1, N0 = 10) {
  B1 <- 1:30; B2 <- 31:60; A <- 61:(60 + nA); n <- 60 + nA
  U <- matrix(J2, n, n); U[c(B1, B2), c(B1, B2)] <- 2; U <- caterpillar(B1, U, 1); U <- caterpillar(B2, U, 1); U <- caterpillar(A, U, 1); diag(U) <- 0
  h <- hclust(as.dist(U), "average"); D <- matrix(0.05, n, n); D[B1, B1] <- .2; D[B2, B2] <- .2; D[A, A] <- sA; diag(D) <- 0
  l <- suppressMessages(cutreeHybrid(h, D, minClusterSize = N0, pamStage = FALSE, cutHeight = 40, maxAbsCoreScatter = maxcs, minAbsGap = gap, verbose = 0))$labels
  paste0("B1:", paste(unique(l[B1]), collapse = "/"), " B2:", paste(unique(l[B2]), collapse = "/"), " A:", paste(unique(l[A]), collapse = "/"))
}
cat("---- open joins closed ----\n")
cat("A passes (30, s=.2)           :", run(30, .2), "\n")
cat("A fails scatter (30, s=5)     :", run(30, 5), "\n")
cat("A tiny (5, s=.2)              :", run(5, .2), "\n")
cat("A passes but gap fails (J2=2.2):", run(30, .2, J2 = 2.2, gap = 1.7), "\n")
