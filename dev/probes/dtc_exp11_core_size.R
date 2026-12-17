# Infer the core size from a caterpillar branch with a known scatter for every prefix.
suppressMessages(library(dynamicTreeCut))
for (size in c(2:20, 28, 42)) {
  n <- size + 25
  tree_dist <- matrix(90, n, n)
  for (group in list(seq_len(size), (size + 1):n)) {
    ranks <- seq_along(group)
    tree_dist[group, group] <- outer(ranks, ranks, pmax) / 10
  }
  diag(tree_dist) <- 0
  tree <- hclust(as.dist(tree_dist), "average")
  dissimilarity <- tree_dist
  dissimilarity[seq_len(size), seq_len(size)] <- outer(seq_len(size), seq_len(size), pmax)
  diag(dissimilarity) <- 0
  for (minimum in c(4, 5, 6, 7, 8, 10, 12)) {
    result <- cutreeHybrid(tree, dissimilarity, cutHeight = 90, minClusterSize = minimum,
                          pamStage = FALSE, verbose = 0)
    diagnostics <- result$mergeDiagnostics
    scatter <- tail(if (size < 25) diagnostics$smCrSc else diagnostics$lgCrSc, 1)
    # The mean of max(i, j) over distinct pairs from 1..k is 2(k + 1)/3.
    base <- minimum / 2 + 1
    expected <- if (size <= base) size else min(size, floor(base + sqrt(size - base)))
    stopifnot(abs(scatter - 2 * (expected + 1) / 3) < 1e-12)
  }
}
cat("Core-size formula matched 147 R merge diagnostics\n")
