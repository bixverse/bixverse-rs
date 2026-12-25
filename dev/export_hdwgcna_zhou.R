# Exports the hdWGCNA tutorial dataset (Zhou_2020_control.rds) to flat binaries for dev/hdwgcna_make_subset.R.
# Run: R_LIBS=<lib> Rscript dev/export_hdwgcna_zhou.R <Zhou_2020_control.rds> <out_dir>
# Writes counts.bin (CSC, int32 i/x, int64 p), cells.tsv, genes.txt, harmony.f64 (+ harmony.dim).
# The harmony embedding is an upstream input of the tutorial, not something hdWGCNA computes.
suppressMessages({library(Seurat); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript dev/export_hdwgcna_zhou.R <Zhou_2020_control.rds> <out_dir>")
rds <- args[1]; out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

o <- SeuratObject::UpdateSeuratObject(readRDS(rds))
counts <- LayerData(o, assay = "RNA", layer = "counts")
data <- LayerData(o, assay = "RNA", layer = "data")
stopifnot(inherits(counts, "dgCMatrix"), all(counts@x == round(counts@x)))

# The tutorial `data` layer must be LogNormalize(counts, 1e4); the Rust side recomputes it from counts.
cs <- Matrix::colSums(counts)
chk <- counts[, 1:500]; chk@x <- log1p(chk@x / rep(cs[1:500], diff(chk@p)) * 1e4)
cat("max |data - lognorm(counts)| over 500 cells:", max(abs(chk - data[, 1:500])), "\n")

con <- file(file.path(out, "counts.bin"), "wb")
writeBin(c(nrow(counts), ncol(counts), length(counts@x)), con, size = 8)
writeBin(as.integer(counts@p), con, size = 8)
writeBin(as.integer(counts@i), con, size = 4)
writeBin(as.integer(counts@x), con, size = 4)
close(con)

writeLines(rownames(counts), file.path(out, "genes.txt"))
md <- data.frame(cell = colnames(o), cell_type = as.character(o$cell_type), Sample = as.character(o$Sample))
write.table(md, file.path(out, "cells.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
emb <- Embeddings(o, "harmony")
stopifnot(identical(rownames(emb), colnames(o)))
writeBin(as.numeric(t(emb)), file.path(out, "harmony.f64"))  # row-major cells x dims
writeLines(paste(dim(emb), collapse = " "), file.path(out, "harmony.dim"))
cat("exported", nrow(counts), "genes x", ncol(counts), "cells, nnz", length(counts@x), "\n")
