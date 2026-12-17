# Probe 3: core size n_c as a function of branch size N and minClusterSize N0.
# Same ultrametric tree device as probe 2. Pairs among the first 2 members = 1, all other pairs = 3;
# the flip point is then 3 - 2 / choose(n_c, 2), which we invert to get n_c.
source("dev/probes/dtc_exp2_scatter.R", echo = FALSE) -> .quiet
cat("---- core size ----\n")
for (cfg in list(c(30,10), c(40,20), c(20,20), c(25,12), c(60,20), c(100,20), c(15,10), c(50,5))) {
  nA <- cfg[1]; N0 <- cfg[2]; nB <- 30; h <- make_tree(nA, nB); n <- nA + nB
  D <- matrix(0.05, n, n); D[1:nA, 1:nA] <- 3; D[1:2, 1:2] <- 1; diag(D) <- 0
  f <- flip_point(h, D, nA, N0); nc <- uniroot(function(m) 3 - 2 / choose(m, 2) - f, c(2.0001, nA))$root
  cat(sprintf("N=%3d N0=%2d flip=%.6f n_c=%.3f   candidates: int(N0/2+sqrt(N-N0/2))=%d  round=%d\n",
              nA, N0, f, nc, floor(N0 / 2 + sqrt(nA - N0 / 2)), round(N0 / 2 + sqrt(nA - N0 / 2))))
}
