# Random-tree parity input for dynamic_tree_cut.rs: seeded trees, R's
# cutreeHybrid labels. Run from the repository root:
#   R_LIBS=<lib> Rscript dev/hdwgcna/dtc_random_parity.R \
#     <out_file> [n_cases = 600] [base_seed = 20261216]
#   DTC_RANDOM_PARITY=<out_file> cargo test -p bixverse-methods \
#     --features dge --test dtc_random_parity -- --ignored --nocapture
# Case i uses set.seed(base_seed + i), so one case reproduces alone. Stage 1
# only (pamStage = FALSE).
#
# Tree families (cycled by case number):
#   gauss   clustered Gaussian points, continuous distances (no ties)
#   grid    points on a small integer lattice: many equal distances, hence ties
#           in the joining heights
#   dup     Gaussian points with duplicated rows: zero distances and ties
#   noise   uniform points, no cluster structure
# minClusterSize cycles through 1, 2, 3, 5, 10, 20 and 30, deepSplit through 0
# to 4. The cut height is NULL, a quantile of the joining heights, or a joining
# height itself (the "at or below" boundary).

stopifnot(as.character(packageVersion("dynamicTreeCut")) == "1.63.1")

# settings ---------------------------------------------------------------------

args <- commandArgs(trailingOnly = TRUE)
out_file <- args[1]
n_cases <- if (length(args) >= 2) as.integer(args[2]) else 600L
base_seed <- if (length(args) >= 3) as.integer(args[3]) else 20261216L
sizes <- c(6, 8, 12, 20, 35, 60, 100, 150)
mcs_set <- c(1, 2, 3, 5, 10, 20, 30)
families <- c("gauss", "grid", "dup", "noise")

#' Formats doubles so they round-trip
#'
#' @param v Numeric vector.
#'
#' @returns String. Space separated values.
fmt <- function(v) paste(sprintf("%.17g", v), collapse = " ")

# cases ------------------------------------------------------------------------

lines <- character()
for (i in seq_len(n_cases)) {
  seed <- base_seed + i
  set.seed(seed)
  fam <- families[(i - 1) %% length(families) + 1]
  n <- sample(sizes, 1)
  mcs <- mcs_set[(i - 1) %% length(mcs_set) + 1]
  ds <- (i - 1) %/% length(mcs_set) %% 5
  pts <- switch(
    fam,
    gauss = {
      k <- sample(2:5, 1)
      centres <- matrix(rnorm(2 * k, sd = 6), k)
      centres[sample(k, n, TRUE), ] + matrix(rnorm(2 * n), n)
    },
    grid = matrix(sample(0:4, 2 * n, TRUE), n),
    dup = {
      base <- matrix(rnorm(2 * ceiling(n / 2), sd = 3), ncol = 2)
      base[sample(nrow(base), n, TRUE), , drop = FALSE]
    },
    noise = matrix(runif(2 * n, 0, 10), n)
  )
  d <- dist(pts)
  h <- hclust(d, "average")
  D <- as.matrix(d)
  cut_kind <- sample(c("null", "quantile", "height"), 1)
  cut <- switch(
    cut_kind,
    null = NULL,
    quantile = unname(quantile(h$height, runif(1, 0.3, 1))),
    height = sample(h$height, 1)
  )
  r <- tryCatch(
    suppressMessages(dynamicTreeCut::cutreeHybrid(
      h,
      D,
      cutHeight = cut,
      minClusterSize = mcs,
      deepSplit = ds,
      pamStage = FALSE,
      verbose = 0
    )),
    error = \(e) NULL
  )
  if (is.null(r)) {
    next
  }
  a <- ifelse(h$merge[, 1] < 0, -h$merge[, 1] - 1, n + h$merge[, 1] - 1)
  b <- ifelse(h$merge[, 2] < 0, -h$merge[, 2] - 1, n + h$merge[, 2] - 1)
  lines <- c(
    lines,
    sprintf(
      "CASE %d %s %d %d %d %s %s",
      seed,
      fam,
      n,
      mcs,
      ds,
      cut_kind,
      if (is.null(cut)) "NA" else sprintf("%.17g", cut)
    ),
    paste("A", paste(a, collapse = " ")),
    paste("B", paste(b, collapse = " ")),
    paste("H", fmt(h$height)),
    paste("D", fmt(as.vector(d))),
    paste("L", paste(as.integer(r$labels), collapse = " "))
  )
}
writeLines(
  c(
    sprintf(
      "# dynamicTreeCut %s, R %s, base_seed %d",
      packageVersion("dynamicTreeCut"),
      getRversion(),
      base_seed
    ),
    lines
  ),
  out_file
)
cat(sprintf(
  "%d cases written to %s\n",
  sum(startsWith(lines, "CASE")),
  out_file
))
