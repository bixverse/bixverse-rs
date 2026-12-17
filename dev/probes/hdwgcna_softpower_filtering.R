# Black-box probe: does WGCNA::pickSoftThreshold (as hdWGCNA's TestSoftPowers calls it) drop constant genes?
# Compares pickSoftThreshold on a matrix with constant / zero-MAD genes against the same matrix with them removed
# and against a hand-computed "keep every gene, NA/constant correlation = 0" and "NA-aware" connectivity.
# Run: R_LIBS=<lib> Rscript dev/probes/hdwgcna_softpower_filtering.R
suppressMessages(library(WGCNA)); disableWGCNAThreads()
st <- 99; unif <- function() { st <<- (1664525 * st + 1013904223) %% 4294967296; st / 4294967296 }
gauss <- function() { s <- 0; for (i in 1:12) s <- s + unif(); s - 6 }
ns <- 30; ng <- 40
f <- replicate(ns, gauss())
X <- matrix(0, ns, ng); for (g in 1:ng) for (s in 1:ns) X[s, g] <- (if (g <= 25) 0.8 * f[s] else 0) + gauss()
X <- cbind(X, 5, 5, 2)                                   # three exactly constant genes
Z <- X[, 1]; Z[1:20] <- 0; Z[21:30] <- gauss() + 1:10 * 0.3; X <- cbind(X, Z)  # zero-MAD, non-constant gene
good <- apply(X, 2, function(v) var(v) > 0)
powers <- c(1, 2, 3, 6, 10)
for (cf in c("cor", "bicor")) {
  a <- pickSoftThreshold(X, powerVector = powers, networkType = "signed", corFnc = cf, verbose = 0)$fitIndices
  b <- pickSoftThreshold(X[, good], powerVector = powers, networkType = "signed", corFnc = cf, verbose = 0)$fitIndices
  cat("\n==", cf, "all genes (", ncol(X), ") vs eligible (", sum(good), ")\n")
  print(cbind(power = a$Power, R2_all = a$SFT.R.sq, R2_elig = b$SFT.R.sq, meanK_all = a$mean.k., meanK_elig = b$mean.k.))
}
# Hand check: "all genes, constant gene correlation = 0" connectivity for cor at power 6
C <- cor(X); C[is.na(C)] <- 0; diag(C) <- 1
k <- rowSums(((1 + C) / 2)^6) - 1
a6 <- pickSoftThreshold(X, powerVector = 6, networkType = "signed", corFnc = "cor", verbose = 0)$fitIndices
cat("\nmean.k pickSoftThreshold(all):", a6$mean.k., " hand (NA->0, keep all):", mean(k),
    " hand (drop constant):", { Cg <- cor(X[, good]); mean(rowSums(((1 + Cg) / 2)^6) - 1) }, "\n")
