# hdWGCNA 0.4.13 standard workflow on the tutorial dataset (INH network), dumping every stage for the Rust oracle.
# Run: R_LIBS=<lib> Rscript dev/hdwgcna_reference.R <Zhou_2020_control.rds> <out_dir> <seed> [<network_genes.txt>]
# With a gene list (the subsets from dev/hdwgcna_make_subset.R) the network genes are custom, not the 5% fraction rule.
# Peak RSS per stage (VmHWM, reset before each stage so BLAS/C allocations count) goes to peak_rss_gib.R.
# HDWGCNA_RESEED_METACELLS: optional, non-empty makes the metacell draw depend on <seed> (see below).
# Mirrors vignettes/basic_tutorial.Rmd. Outputs go to <out_dir>/seed<seed>/ (matrices: row-major f64 + .dim).
suppressMessages({library(Seurat); library(hdWGCNA); library(WGCNA); library(UCell); library(harmony)})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: Rscript dev/hdwgcna_reference.R <Zhou_2020_control.rds> <out_dir> <seed> [<network_genes.txt>]")
rds <- args[1]; seed <- as.integer(args[3])
out <- file.path(args[2], paste0("seed", seed)); dir.create(out, showWarnings = FALSE, recursive = TRUE)
setwd(out); disableWGCNAThreads()
t0 <- Sys.time(); timings <- c(); peaks <- c()
vmhwm <- function() as.numeric(sub(".*:\\s+(\\d+) kB", "\\1", grep("^VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1048576
stage <- function(name, expr) {
  cat("5", file = "/proc/self/clear_refs")
  s <- Sys.time(); r <- force(expr)
  timings[name] <<- as.numeric(Sys.time() - s, units = "secs"); peaks[name] <<- vmhwm()
  cat(sprintf("[%s] %.1fs  peak RSS %.2f GiB\n", name, timings[name], peaks[name])); r
}
wmat <- function(m, f) { m <- as.matrix(m); writeBin(as.numeric(t(m)), f); writeLines(paste(dim(m), collapse = " "), paste0(f, ".dim")) }

set.seed(seed)
o <- stage("load", SeuratObject::UpdateSeuratObject(readRDS(rds)))
if (!any(grepl("ScaleData", o@commands))) { o <- ScaleData(o, features = rownames(o)[1:10]); cat("ScaleData stub added (object had none)\n") }

o <- stage("setup", if (length(args) >= 4) SetupForWGCNA(o, gene_select = "custom", gene_list = readLines(args[4]), wgcna_name = "tutorial")
                    else SetupForWGCNA(o, gene_select = "fraction", fraction = 0.05, wgcna_name = "tutorial"))
writeLines(GetWGCNAGenes(o), "genes_selected.txt")
# Seurat's `[` (used per group inside MetacellsByGroups) resets the RNG to a fixed state, so set.seed() above does
# not change the metacells: every seed gives the same draw. HDWGCNA_RESEED_METACELLS=1 reseeds at each group's entry,
# which makes the draw depend on <seed> (the R-vs-R spread yardstick). Unset, outputs are the package's own result.
if (nzchar(Sys.getenv("HDWGCNA_RESEED_METACELLS")))
  trace("ConstructMetacells", tracer = bquote(set.seed(.(seed))), print = FALSE, where = asNamespace("hdWGCNA"))
o <- stage("metacells", MetacellsByGroups(o, group.by = c("cell_type", "Sample"), reduction = "harmony", k = 25, max_shared = 10, ident.group = "cell_type"))
o <- stage("normalise", NormalizeMetacells(o))
mc <- GetMetacellObject(o)
write.table(data.frame(name = colnames(mc), cell_type = mc$cell_type, Sample = mc$Sample, cells_merged = mc$cells_merged),
            "metacells.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
o <- stage("datexpr", SetDatExpr(o, group_name = "INH", group.by = "cell_type", assay = "RNA", layer = "data"))
dat <- GetDatExpr(o)
wmat(dat, "datexpr.f64"); writeLines(rownames(dat), "datexpr_rows.txt"); writeLines(colnames(dat), "datexpr_genes.txt")
o <- stage("softpower", TestSoftPowers(o, networkType = "signed"))
write.table(GetPowerTable(o), "power_table.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
o <- stage("network", ConstructNetwork(o, tom_name = "INH", overwrite_tom = TRUE))
dput(GetWGCNAParams(o), "wgcna_params.R")
m0 <- GetModules(o)
write.table(m0, "modules_network.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(levels(m0$module), "module_levels_network.txt")

o <- stage("mes", ModuleEigengenes(o, group.by.vars = "Sample"))
me <- GetMEs(o, harmonized = FALSE); hme <- GetMEs(o, harmonized = TRUE)
wmat(me, "mes.f64"); wmat(hme, "hmes.f64")
writeLines(rownames(me), "me_cells.txt"); writeLines(colnames(me), "me_cols.txt"); writeLines(colnames(hme), "hme_cols.txt")
o <- stage("kme", ModuleConnectivity(o, group.by = "cell_type", group_name = "INH"))
write.table(GetModules(o), "modules_kme_reassigned.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
o <- ResetModuleNames(o, new_name = "INH-M")
mf <- GetModules(o)
write.table(mf, "modules_final.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(levels(mf$module), "module_levels_final.txt")
hubs <- GetHubGenes(o, n_hubs = 10)
write.table(hubs, "hubs.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
o <- stage("score", ModuleExprScore(o, n_genes = 25, method = "UCell"))
sc <- GetModuleScores(o)
wmat(sc, "ucell.f64"); writeLines(colnames(sc), "ucell_cols.txt")
dput(as.list(timings), "timings.R"); dput(as.list(peaks), "peak_rss_gib.R")
writeLines(capture.output(sessionInfo()), "sessionInfo.txt")
cat("done", as.numeric(Sys.time() - t0, units = "mins"), "min\n")
