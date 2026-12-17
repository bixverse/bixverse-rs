# Seeded toy single-cell dataset with planted co-expression modules, shared by the hdWGCNA fixture generators.
# The Rust tests rebuild the same counts and embedding from the same LCG using only + - * / floor, so no
# float data crosses as text (see crates/bixverse-sc/tests/hdwgcna_modules.rs, which mirrors this file).
#
# 400 cells: cell type A (240) and B (160), each split evenly over samples S1 / S2. 150 genes: module 1 =
# genes 1-30, module 2 = 31-55, module 3 = 56-75, genes 76-150 are unstructured (131-150 sparse). Each cell draws three latent
# factors; a module gene's mean is a baseline plus its loading times the factor, so modules are positively
# correlated blocks. Cell type B is shifted on factor 1, so the first module also separates the types.
suppressMessages({library(Seurat); library(Matrix)})

# Seurat object of a toy count matrix; the Phase 2B generators call it again on counts they edit.
toy_object <- function(counts, emb, cell_type, Sample) {
  o <- CreateSeuratObject(counts = Matrix::Matrix(counts, sparse = TRUE), assay = "RNA")
  o$cell_type <- cell_type; o$Sample <- Sample
  o[["emb"]] <- CreateDimReducObject(embeddings = emb, key = "E_", assay = "RNA")
  NormalizeData(o, verbose = FALSE)
}

make_toy <- function() {
  st <- 15
  unif <- function() { st <<- (1664525 * st + 1013904223) %% 4294967296; st / 4294967296 }
  gauss <- function() { s <- 0; for (i in 1:12) s <- s + unif(); s - 6 }
  type_sizes <- c(A = 240, B = 160)
  cell_type <- rep(names(type_sizes), type_sizes)
  Sample <- unlist(lapply(type_sizes, function(n) rep(c("S1", "S2"), each = n / 2)))
  n_cells <- length(cell_type); n_genes <- 150; dims <- 5
  module_of <- c(rep(1, 30), rep(2, 25), rep(3, 20), rep(0, 75))
  counts <- matrix(0, n_genes, n_cells); z <- matrix(0, n_cells, 3)
  for (j in seq_len(n_cells)) {
    for (m in 1:3) z[j, m] <- gauss() + (if (m == 1 && cell_type[j] == "B") 1.5 else 0)
    for (g in seq_len(n_genes)) {
      mu <- if (g > 130) 0.2 else 2 + (g %% 5) * 0.5   # genes 131-150: sparse, expected to stay grey
      m <- module_of[g]
      if (m > 0) mu <- mu + (1 + 0.1 * (g %% 4)) * z[j, m]
      counts[g, j] <- floor(max(0, mu + 0.7 * gauss()))
    }
  }
  emb <- matrix(0, n_cells, dims)
  for (j in seq_len(n_cells)) for (d in seq_len(dims)) emb[j, d] <- (if (d <= 3) z[j, d] else 0) + 0.3 * gauss()
  rownames(counts) <- sprintf("g%03d", seq_len(n_genes)); colnames(counts) <- sprintf("c%03d", seq_len(n_cells))
  rownames(emb) <- colnames(counts); colnames(emb) <- paste0("E_", seq_len(dims))
  names(cell_type) <- names(Sample) <- colnames(counts)
  o <- toy_object(counts, emb, cell_type, Sample)
  list(obj = o, counts = counts, emb = emb, cell_type = cell_type, Sample = Sample, module_of = module_of)
}

arr <- function(name, ty, v) sprintf("pub const %s: [%s; %d] = [%s];\n", name, ty, length(v), paste(v, collapse = ", "))
farr <- function(name, v) sprintf("pub const %s: [f64; %d] = [%s];\n", name, length(v), paste(sub("^(-?[0-9]+)$", "\\1.0", sprintf("%.17g", v)), collapse = ", "))
