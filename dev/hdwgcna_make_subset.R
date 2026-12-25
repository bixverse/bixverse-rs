# Seeded validation subsets of the exported hdWGCNA tutorial dataset (Zhou 2020 control, INH network).
# Run: R_LIBS=<lib> Rscript dev/hdwgcna_make_subset.R <zhou_dir> <ref_dir> <out_dir> <small|medium> [<seed>]
#   zhou_dir  output of dev/export_hdwgcna_zhou.R (counts.bin CSC, cells.tsv, genes.txt, harmony.f64)
#   ref_dir   full-data reference run (needs modules_network.tsv); used only to pick non-vacuous network genes
# Writes to <out_dir>: the same flat export (counts.bin, genes.txt, cells.tsv, harmony.f64/.dim) for the ignored Rust
# test, subset.rds (Seurat v5 object, sparse counts + harmony) for the R reference, network_genes.txt and
# manifest.txt. The full RDS and the full matrix are never loaded: selected cells are read from counts.bin by seek.
# Outputs are data, not source; keep <out_dir> outside Git.
suppressMessages(library(Matrix))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) stop("usage: Rscript dev/hdwgcna_make_subset.R <zhou_dir> <ref_dir> <out_dir> <small|medium> [<seed>]")
zhou <- args[1]; ref <- args[2]; out <- args[3]; preset <- args[4]
seed <- if (length(args) >= 5) as.integer(args[5]) else 1L
# n_cells: target total; inh_per_sample: INH cells per sample (must be >= MetacellsByGroups min_cells = 100 so every
# INH x Sample group survives); n_genes: network-gene cap.
P <- list(small = list(n_cells = 2000, inh_per_sample = 105, n_genes = 500),
          medium = list(n_cells = 5000, inh_per_sample = 230, n_genes = 1000))[[preset]]
stopifnot(!is.null(P), P$inh_per_sample >= 100)
MIN_PER_GROUP <- 5      # keep every non-INH cell_type x Sample group represented where it exists
GREY_FRACTION <- 0.15   # share of network genes drawn from full-data grey, so the network is not all-module
DETECT_FRACTION <- 0.05 # hdWGCNA 'fraction' rule applied to the subset's INH cells
MIN_MODULE_SIZE <- 50   # hdWGCNA default; a module allocated fewer genes could not form
dir.create(out, showWarnings = FALSE, recursive = TRUE)
set.seed(seed)

# ---- Load: metadata and CSC header only -------------------------------------------------------------------
cells <- read.delim(file.path(zhou, "cells.tsv"), stringsAsFactors = FALSE)
genes <- readLines(file.path(zhou, "genes.txt"))
con <- file(file.path(zhou, "counts.bin"), "rb")
hdr <- readBin(con, "integer", 3, size = 8)  # int64 header; nnz < 2^31 for this dataset
n_genes_all <- as.integer(hdr[1]); n_cells_all <- as.integer(hdr[2]); nnz <- hdr[3]
stopifnot(n_genes_all == length(genes), n_cells_all == nrow(cells))
colptr <- readBin(con, "integer", n_cells_all + 1, size = 8)  # offsets into i/x
stopifnot(colptr[1] == 0, colptr[n_cells_all + 1] == nnz, !anyNA(colptr))
i_off <- 24 + 8 * (n_cells_all + 1); x_off <- i_off + 4 * nnz
emb_dim <- scan(file.path(zhou, "harmony.dim"), quiet = TRUE)
stopifnot(emb_dim[1] == n_cells_all)

# ---- Analysis: cell selection, group first ----------------------------------------------------------------
# INH x Sample groups are fixed at inh_per_sample (or all available) so each clears min_cells; the remaining
# budget is spread over the other populations proportionally with a per-group floor.
grp <- split(seq_len(n_cells_all), list(cells$cell_type, cells$Sample), drop = TRUE)
is_inh <- sapply(strsplit(names(grp), ".", fixed = TRUE), `[`, 1) == "INH"
pick <- function(ix, n) ix[sort(sample.int(length(ix), n))]
inh_sel <- unlist(lapply(grp[is_inh], function(ix) pick(ix, min(length(ix), P$inh_per_sample))))
n_other_target <- P$n_cells - length(inh_sel)
other_avail <- sum(lengths(grp[!is_inh]))
frac <- n_other_target / other_avail
other_sel <- unlist(lapply(grp[!is_inh], function(ix)
  pick(ix, min(length(ix), max(MIN_PER_GROUP, round(frac * length(ix)))))))
sel <- sort(c(inh_sel, other_sel))
sub <- cells[sel, ]
stopifnot(!anyDuplicated(sub$cell), all(table(sub$Sample[sub$cell_type == "INH"]) >= 100))

# ---- Analysis: sparse counts of the selected cells (CSC columns read by seek) -----------------------------
read_col <- function(j) {
  n <- colptr[j + 1] - colptr[j]
  seek(con, i_off + 4 * colptr[j]); i <- readBin(con, "integer", n, size = 4)
  seek(con, x_off + 4 * colptr[j]); x <- readBin(con, "integer", n, size = 4)
  list(i = i, x = x)
}
cols <- lapply(sel, read_col)
close(con)
counts <- new("dgCMatrix", Dim = c(n_genes_all, length(sel)), Dimnames = list(genes, sub$cell),
              p = c(0L, cumsum(lengths(lapply(cols, `[[`, "i")))), i = unlist(lapply(cols, `[[`, "i")),
              x = as.numeric(unlist(lapply(cols, `[[`, "x"))))
stopifnot(validObject(counts), all(counts@x == round(counts@x)))

# ---- Analysis: network genes, stratified by full-data module ----------------------------------------------
# hdWGCNA's own selection would return ~12.6k genes here. Take genes from the full-data INH modules instead, so
# the small network still contains modules (a random gene set is mostly grey). This chooses which genes enter the
# network, not what the modules are: the R reference runs on this same subset and is the oracle.
mods <- read.delim(file.path(ref, "modules_network.tsv"), stringsAsFactors = FALSE)
inh_cols <- which(sub$cell_type == "INH")
detected <- rownames(counts)[Matrix::rowSums(counts[, inh_cols] > 0) >= round(DETECT_FRACTION * length(inh_cols))]
cand <- mods[mods$gene_name %in% detected, ]
grey_n <- round(GREY_FRACTION * P$n_genes)
avail <- table(cand$module[cand$module != "grey"]); avail <- avail[avail > 0]
# Drop the smallest module until every remaining one is allocated >= min module size.
repeat {
  alloc <- floor((P$n_genes - grey_n) * avail / sum(avail))
  if (all(alloc >= MIN_MODULE_SIZE) || length(avail) <= 2) break
  avail <- avail[-which.min(avail)]
}
stopifnot(length(alloc) >= 2, all(alloc >= MIN_MODULE_SIZE))
net <- unlist(lapply(names(alloc), function(m) pick(cand$gene_name[cand$module == m], alloc[[m]])))
grey_pool <- cand$gene_name[cand$module == "grey"]
net <- c(net, pick(grey_pool, min(length(grey_pool), P$n_genes - length(net))))
stopifnot(!anyDuplicated(net), length(net) <= P$n_genes)

# ---- Save: flat export (Rust) -----------------------------------------------------------------------------
emb_all <- file(file.path(zhou, "harmony.f64"), "rb")
emb <- t(vapply(seq_along(sel), function(k) {
  seek(emb_all, 8 * (sel[k] - 1) * emb_dim[2]); readBin(emb_all, "double", emb_dim[2], size = 8)
}, numeric(emb_dim[2])))
close(emb_all)
wc <- file(file.path(out, "counts.bin"), "wb")
writeBin(c(nrow(counts), ncol(counts), length(counts@x)), wc, size = 8)
writeBin(as.integer(counts@p), wc, size = 8); writeBin(counts@i, wc, size = 4); writeBin(as.integer(counts@x), wc, size = 4)
close(wc)
writeLines(genes, file.path(out, "genes.txt"))
write.table(sub, file.path(out, "cells.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeBin(as.numeric(t(emb)), file.path(out, "harmony.f64"))
writeLines(paste(dim(emb), collapse = " "), file.path(out, "harmony.dim"))
writeLines(net, file.path(out, "network_genes.txt"))

# ---- Save: Seurat v5 object (R reference) ------------------------------------------------------------------
suppressMessages(library(Seurat))
rownames(emb) <- sub$cell; colnames(emb) <- paste0("harmony_", seq_len(ncol(emb)))
o <- CreateSeuratObject(counts, meta.data = data.frame(cell_type = sub$cell_type, Sample = sub$Sample, row.names = sub$cell))
o <- NormalizeData(o, verbose = FALSE)  # LogNormalize(1e4), as the tutorial object's data layer
o[["harmony"]] <- CreateDimReducObject(emb, key = "harmony_", assay = "RNA")
saveRDS(o, file.path(out, "subset.rds"))

# ---- Save: manifest ---------------------------------------------------------------------------------------
sink(file.path(out, "manifest.txt"))
cat(sprintf("preset: %s\nseed: %d\nsource: %s\nn_cells: %d\nn_genes_total: %d\nn_network_genes: %d\nnnz: %d\n",
            preset, seed, normalizePath(zhou), length(sel), length(genes), length(net), length(counts@x)))
cat(sprintf("params: inh_per_sample=%d min_per_group=%d grey_fraction=%.2f detect_fraction=%.2f min_module_size=%d\n",
            P$inh_per_sample, MIN_PER_GROUP, GREY_FRACTION, DETECT_FRACTION, MIN_MODULE_SIZE))
cat(sprintf("R: %s; Matrix %s; Seurat %s\n", R.version.string, packageVersion("Matrix"), packageVersion("Seurat")))
cat("\ncells by cell_type x Sample\n"); print(table(sub$cell_type, sub$Sample))
cat("\nnetwork genes by full-data module\n"); print(table(mods$module[match(net, mods$gene_name)]))
cat("\nsha256\n"); sink()
cat(system2("sha256sum", file.path(out, c("counts.bin", "genes.txt", "cells.tsv", "harmony.f64", "network_genes.txt")),
            stdout = TRUE), file = file.path(out, "manifest.txt"), sep = "\n", append = TRUE)
cat(readLines(file.path(out, "manifest.txt")), sep = "\n")
