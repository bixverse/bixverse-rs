# Probe 9: member order when two EQUAL-size sub-branches merge. A1, A2 have 10 leaves each; one is tight
# (within distance 1), the other loose (3); the core has 9 members so it comes entirely from the first
# sub-branch. flip = 1 means the tight one came first, 3 means the loose one.
source("dev/probes/dtc_exp2_scatter.R", echo = FALSE) -> .quiet
nB <- 30; N0 <- 10
run <- function(tight_low, tight_first_index) {
  # indices: A1 = 1..10, A2 = 11..20. tight_first_index decides which of them is tight.
  n <- 20 + nB; U <- matrix(6, n, n); U[1:20, 1:20] <- 2
  lowA <- if (tight_low == "A1") c(0.5, 1.0) else c(1.0, 0.5)
  for (i in 1:10) for (j in 1:10) { U[i, j] <- lowA[1] + 0.01 * max(i, j); U[10 + i, 10 + j] <- lowA[2] + 0.01 * max(i, j) }
  for (i in 1:nB) for (j in 1:nB) U[20 + i, 20 + j] <- 1 + 0.01 * max(i, j); diag(U) <- 0
  h <- hclust(as.dist(U), "average")
  D <- matrix(0.05, n, n); D[1:20, 1:20] <- 3; tight <- if (tight_first_index == "A1") 1:10 else 11:20; D[tight, tight] <- 1; diag(D) <- 0
  c(flip = flip_point(h, D, 20, N0), merge_row = paste(h$merge[h$height > 1.9 & h$height < 2.1, ], collapse = ","), low = tight_low)
}
cat("---- equal-size order ----\n")
for (low in c("A1", "A2")) for (t in c("A1", "A2")) cat(sprintf("lower heights: %s | tight: %s -> flip %s | merge row %s\n", low, t, run(low, t)["flip"], run(low, t)["merge_row"]))
