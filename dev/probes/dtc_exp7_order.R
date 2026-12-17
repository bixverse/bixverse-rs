# Probe 7: member order of a branch built by merging two sub-branches, which decides the core.
# A = A1 (12 leaves, caterpillar base height 1.0) + A2 (8 leaves, base height 0.5), joined at 2.0.
# B (30 tight leaves) joins A at 6. Within-A1 distance 1, within-A2 and cross 3.
# n_c = ceil(5 + sqrt(15)) = 9. If the core is ordered by individual join height it is all of A2 plus one
# A1 object (scatter 3); if the larger sub-branch comes first it is 9 A1 objects (scatter 1).
source("dev/probes/dtc_exp2_scatter.R", echo = FALSE) -> .quiet
nA1 <- 12; nA2 <- 8; nA <- 20; nB <- 30; n <- 50; N0 <- 10
U <- matrix(6, n, n); U[1:nA, 1:nA] <- 2
for (i in 1:nA1) for (j in 1:nA1) U[i, j] <- 1.0 + 0.01 * max(i, j)
for (i in 1:nA2) for (j in 1:nA2) U[nA1 + i, nA1 + j] <- 0.5 + 0.01 * max(i, j)
for (i in 1:nB) for (j in 1:nB) U[nA + i, nA + j] <- 1 + 0.01 * max(i, j)
diag(U) <- 0; h <- hclust(as.dist(U), "average")
D <- matrix(0.05, n, n); D[1:nA, 1:nA] <- 3; D[1:nA1, 1:nA1] <- 1; diag(D) <- 0
cat("---- member order ----\n"); cat("core-scatter flip:", flip_point(h, D, nA, N0), "(3 => height order; 1 => larger sub-branch first)\n")
# Same, with the small sub-branch at HIGHER heights (1.5) than the big one (1.0)
for (i in 1:nA2) for (j in 1:nA2) U[nA1 + i, nA1 + j] <- 1.5 + 0.01 * max(i, j)
h2 <- hclust(as.dist(U), "average"); cat("small sub-branch at higher heights:", flip_point(h2, D, nA, N0), "\n")
# Same, with the small sub-branch as the one with distance 1 (so A2 tight, A1 loose); small at low heights
D3 <- matrix(0.05, n, n); D3[1:nA, 1:nA] <- 3; D3[(nA1+1):nA, (nA1+1):nA] <- 1; diag(D3) <- 0
for (i in 1:nA2) for (j in 1:nA2) U[nA1 + i, nA1 + j] <- 0.5 + 0.01 * max(i, j)
h3 <- hclust(as.dist(U), "average"); cat("A2 tight(1) at low heights:", flip_point(h3, D3, nA, N0), "\n")
