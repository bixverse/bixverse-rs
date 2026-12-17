# Probe 5: decision rule when two sibling branches A and B are tested at their join.
# Both have uniform within-branch distance (scatter) sA, sB; join height J; explicit absolute thresholds.
# Prints the label pattern: "separate" (two clusters), "merged" (one cluster), "none" (all unassigned), or "A only"/"B only".
source("dev/probes/dtc_exp2_scatter.R", echo = FALSE) -> .quiet
pattern <- function(nA, nB, sA, sB, J, maxcs, gap, N0 = 10, cut = 40) {
  h <- make_tree(nA, nB, J); n <- nA + nB; D <- matrix(0.05, n, n)
  D[1:nA, 1:nA] <- sA; D[(nA+1):n, (nA+1):n] <- sB; diag(D) <- 0
  l <- suppressMessages(cutreeHybrid(h, D, minClusterSize = N0, pamStage = FALSE, cutHeight = cut, maxAbsCoreScatter = maxcs, minAbsGap = gap, verbose = 0))$labels
  a <- unique(l[1:nA]); b <- unique(l[(nA+1):n])
  if (length(a) > 1 || length(b) > 1) return(paste("mixed", paste(l, collapse = "")))
  if (a == 0 && b == 0) "none" else if (a != 0 && b != 0 && a != b) "separate" else if (a != 0 && a == b) "merged" else if (a != 0) "A only" else "B only"
}
cat("---- decision rule (maxcs=3, gap=1.7, J=2) ----\n")
cat("both pass     (sA=.5 sB=.5, gaps 1.5 -> both FAIL gap):", pattern(30,30,.5,.5,2,3,1.7), "\n")
cat("both gap-ok   (sA=.2 sB=.2, J=2, gap 1.8):", pattern(30,30,.2,.2,2,3,1.7), "\n")
cat("A gap-ok, B gap-fail (sA=.2, sB=.5):", pattern(30,30,.2,.5,2,3,1.7), "\n")
cat("A scatter-fail, B ok (sA=5, sB=.2):", pattern(30,30,5,.2,2,3,1.7), "\n")
cat("A tiny (5 members) ok scatter, B ok:", pattern(5,30,.2,.2,2,3,1.7), "\n")
cat("A tiny (5), B ok but gap-fail:", pattern(5,30,.2,.5,2,3,1.7), "\n")
cat("both scatter-fail:", pattern(30,30,5,5,2,3,1.7), "\n")
cat("both gap-fail, J=6 (above ~all):", pattern(30,30,.5,.5,6,3,5.8), "\n")
