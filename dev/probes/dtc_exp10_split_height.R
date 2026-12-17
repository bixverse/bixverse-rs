# Probe 10: the default split threshold differs from an explicit zero threshold.
# Two tight branches join below the 5th-percentile height and pass scatter/gap criteria.
# The default auto-merges them; explicit minAbsSplitHeight = 0 keeps them separate.
suppressMessages(library(dynamicTreeCut))
n <- 100L
D <- matrix(100, n, n)
diag(D) <- 0
D[1:2, 1:2] <- 0.1
D[3:4, 3:4] <- 0.1
D[1:2, 3:4] <- 1
D[3:4, 1:2] <- 1
for (i in 5:n) {
  h <- 1 + 0.1 * (i - 4)
  D[i, seq_len(i - 1)] <- h
  D[seq_len(i - 1), i] <- h
}
h <- hclust(as.dist(D), method = "average")
ref <- sort(h$height)[round(0.05 * length(h$height))]
r <- suppressMessages(cutreeHybrid(
  h, D, minClusterSize = 2, cutHeight = 100,
  maxAbsCoreScatter = 1, minAbsGap = 0, pamStage = FALSE, verbose = 0
))
cat("early heights:", paste(h$height[1:6], collapse = ", "), "\n")
cat("5th percentile:", ref, "\n")
cat("default first branch labels:", paste(r$labels[1:4], collapse = ", "), "\n")
cat("default remaining assigned:", sum(r$labels[5:n] != 0), "\n")
r0 <- suppressMessages(cutreeHybrid(
  h, D, minClusterSize = 2, cutHeight = 100,
  maxAbsCoreScatter = 1, minAbsGap = 0, minAbsSplitHeight = 0,
  pamStage = FALSE, verbose = 0
))
cat("explicit zero first branch labels:", paste(r0$labels[1:4], collapse = ", "), "\n")
