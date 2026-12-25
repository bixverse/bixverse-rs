# Export the public MiloDE example in Bixverse cell and sample order.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
suppressPackageStartupMessages(library(SingleCellExperiment))
load(args[1])
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
paths <- function(name) file.path(args[2], name)

counts <- counts(sce_mouseEmbryo)
# Matrix Market numeric payload is integral raw counts.
invisible(Matrix::writeMM(counts, paths("counts.mtx")))
meta <- as.data.frame(colData(sce_mouseEmbryo))[, c("sample", "tomato")]
rows <- unique(meta)
rows <- rows[order(rows$sample), ]
stopifnot(!anyDuplicated(rows$sample))
writeLines(
  as.character(match(meta$sample, rows$sample) - 1L),
  paths("samples.txt")
)
write.table(
  model.matrix(~tomato, rows),
  paths("design.txt"),
  row.names = FALSE,
  col.names = FALSE,
  quote = FALSE
)
writeLines(rownames(counts), paths("genes.txt"))
