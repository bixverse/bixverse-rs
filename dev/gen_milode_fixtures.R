# Parity fixture for milode_matches_pinned_edger_reference_fixture in
# crates/bixverse-sc/src/sc_analysis/milo/de.rs.
#
# Needs miloDE at the pinned commit:
#   remotes::install_github(
#     "MarioniLab/miloDE@8e3c91fe961797eaef76f4a395977e8ba11150dd"
#   )
# Run with
#   Rscript dev/gen_milode_fixtures.R
# and paste the `expected` literal over the one in that test.
#
# The cells, counts and neighbourhoods are rebuilt here exactly as the Rust test
# builds them. logFC, PValue, FDR and the spatial FDR come from
# miloDE::de_test_neighbourhoods. miloDE drops the F statistic, so F comes from
# the same chain miloDE runs per neighbourhood (pseudobulk, filterByExpr, TMM,
# estimateDisp, robust glmQLFit, glmQLFTest), and the script stops if that chain
# and miloDE disagree on any p-value.

suppressPackageStartupMessages({
  library(miloDE)
  library(miloR)
  library(SingleCellExperiment)
  library(edgeR)
  library(Matrix)
})

SAMPLES <- 6L
CELLS_PER_SAMPLE <- 4L
N_CELLS <- SAMPLES * CELLS_PER_SAMPLE
N_GENES <- 5L

# Gene by sample counts of the whole neighbourhood and of the inner one.
NHOOD_COUNTS <- rbind(
  c(12, 11, 13, 30, 31, 29),
  c(30, 28, 32, 12, 13, 11),
  c(20, 22, 18, 21, 19, 20),
  c(9, 20, 11, 20, 8, 17),
  c(0, 0, 0, 0, 0, 0)
)
INNER_COUNTS <- rbind(
  c(8, 7, 9, 20, 20, 19),
  c(20, 19, 22, 8, 8, 7),
  c(13, 15, 12, 14, 13, 13),
  c(6, 13, 8, 13, 5, 11),
  c(0, 0, 0, 0, 0, 0)
)

# The first three cells of a sample split its inner counts, the fourth carries
# the rest of the neighbourhood.
counts <- matrix(0, nrow = N_GENES, ncol = N_CELLS)
for (s in seq_len(SAMPLES)) {
  for (g in seq_len(N_GENES)) {
    inner <- INNER_COUNTS[g, s]
    for (cell in 0:(CELLS_PER_SAMPLE - 2L)) {
      counts[g, (s - 1L) * CELLS_PER_SAMPLE + cell + 1L] <-
        inner %/% 3 + as.numeric(cell < inner %% 3)
    }
    counts[g, s * CELLS_PER_SAMPLE] <- NHOOD_COUNTS[g, s] - inner
  }
}
gene_names <- paste0("g", 0:(N_GENES - 1L))
cell_names <- paste0("c", 0:(N_CELLS - 1L))
dimnames(counts) <- list(gene_names, cell_names)

sample_of_cell <- (seq_len(N_CELLS) - 1L) %/% CELLS_PER_SAMPLE
coldata <- data.frame(
  sample = paste0("s", sample_of_cell),
  group = factor(as.integer(sample_of_cell >= SAMPLES / 2)),
  row.names = cell_names
)
sce <- SingleCellExperiment(
  list(counts = Matrix(counts, sparse = TRUE)),
  colData = coldata
)
logcounts(sce) <- counts(sce)
reducedDim(sce, "PCA") <- matrix(0, N_CELLS, 2)

# Neighbourhood 1 holds every cell, neighbourhood 2 the inner cells.
inner_cell <- (seq_len(N_CELLS) - 1L) %% CELLS_PER_SAMPLE <
  CELLS_PER_SAMPLE - 1L
nhoods_x <- Matrix(
  cbind(rep(1, N_CELLS), as.numeric(inner_cell)),
  sparse = TRUE,
  dimnames = list(cell_names, cell_names[1:2])
)
milo <- Milo(sce)
nhoods(milo) <- nhoods_x
# miloDE refuses a Milo object without a graph and an index, though the DE path
# reads neither.
graph(milo) <- igraph::make_ring(N_CELLS)
nhoodIndex(milo) <- list(1L, 2L)

de <- suppressWarnings(suppressMessages(de_test_neighbourhoods(
  milo,
  sample_id = "sample",
  design = ~group,
  covariates = "group",
  verbose = FALSE
)))
de <- de[order(de$Nhood, de$gene), ]

f_stat <- function(hood) {
  cells <- which(nhoods_x[, hood] == 1)
  samples <- coldata$sample[cells]
  pseudo <- t(rowsum(t(counts[, cells]), samples))
  group <- factor(as.integer(
    as.integer(sub("s", "", colnames(pseudo))) >= SAMPLES / 2
  ))
  y <- DGEList(pseudo, samples = data.frame(group = group))
  keep <- filterByExpr(
    y,
    group = colnames(pseudo),
    min.count = 3,
    min.total.count = 5
  )
  y <- suppressMessages(calcNormFactors(y[keep, ]))
  design <- model.matrix(~group, data = y$samples)
  y <- estimateDisp(y, design)
  fit <- glmQLFit(y, design, robust = TRUE)
  tab <- glmQLFTest(fit, coef = ncol(design))$table
  tab[order(rownames(tab)), ]
}

cat(
  "// miloDE ",
  as.character(packageVersion("miloDE")),
  " (MarioniLab/miloDE@8e3c91f), edgeR ",
  as.character(packageVersion("edgeR")),
  ", ",
  R.version.string,
  "\n",
  sep = ""
)
cat("let expected: [[[f64; 5]; 4]; 2] = [\n")
for (hood in 1:2) {
  stat <- de[de$Nhood == hood & !is.na(de$pval), ]
  chain <- f_stat(hood)
  stopifnot(
    identical(stat$gene, rownames(chain)),
    isTRUE(all.equal(stat$pval, chain$PValue, tolerance = 1e-12)),
    isTRUE(all.equal(stat$logFC, chain$logFC, tolerance = 1e-12))
  )
  cat("    [\n")
  for (i in seq_len(nrow(stat))) {
    row <- c(
      stat$logFC[i],
      chain$F[i],
      stat$pval[i],
      stat$pval_corrected_across_genes[i],
      stat$pval_corrected_across_nhoods[i]
    )
    cat(
      "        [",
      paste(sprintf("%.15g", row), collapse = ", "),
      "],\n",
      sep = ""
    )
  }
  cat("    ],\n")
}
cat("];\n")
