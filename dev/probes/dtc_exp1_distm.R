# Probe 1: does cutreeHybrid (pamStage = FALSE) depend on distM, or only on the dendrogram?
# Black-box only. Output: per scenario, number of parameter cases whose labels change when
# distM is replaced by (a) a random symmetric matrix, (b) a monotone transform of the true one.
suppressMessages(library(dynamicTreeCut))
st <- 0; nxt <- function() { st <<- (1664525 * st + 1013904223) %% 4294967296; st }
unif <- function() nxt() / 4294967296
gauss <- function() { s <- 0; for (i in 1:12) s <- s + unif(); s - 6 }
blob <- function(n, cx, cy, sd) cbind(cx + sd * replicate(n, gauss()), cy + sd * replicate(n, gauss()))
box <- function(n, lo, hi) cbind(lo + (hi - lo) * replicate(n, unif()), lo + (hi - lo) * replicate(n, unif()))
sc <- list(nested = list(4242, function() rbind(blob(40,0,0,.5), blob(25,6,0,.4), blob(25,8,0,.4), blob(30,3,8,.5))),
           weak = list(11, function() rbind(blob(40,0,0,1), blob(40,2.2,0,1))),
           unequal = list(21, function() rbind(blob(60,0,0,.6), blob(25,7,0,.5), blob(12,0,7,.4), box(8,-8,12))),
           noise = list(51, function() box(80,0,10)))
for (nm in names(sc)) { st <- sc[[nm]][[1]]; P <- sc[[nm]][[2]](); n <- nrow(P)
  d <- dist(P); h <- hclust(d, "average"); D <- as.matrix(d)
  R <- matrix(runif(n * n), n); R <- (R + t(R)) / 2; diag(R) <- 0
  alt <- list(random = R, monotone = D^2 + 3)
  diffs <- c(random = 0, monotone = 0); total <- 0
  for (ds in 0:4) for (mcs in c(5, 12, 20)) { total <- total + 1
    base <- suppressMessages(cutreeHybrid(h, D, deepSplit = ds, minClusterSize = mcs, pamStage = FALSE, verbose = 0))$labels
    for (a in names(alt)) { got <- suppressMessages(cutreeHybrid(h, alt[[a]], deepSplit = ds, minClusterSize = mcs, pamStage = FALSE, verbose = 0))$labels
      if (!identical(as.integer(base), as.integer(got))) diffs[a] <- diffs[a] + 1 } }
  cat(nm, "cases:", total, " changed with random distM:", diffs["random"], " with monotone distM:", diffs["monotone"], "\n")
}
