# Writes crates/bixverse-sc/tests/hdwgcna_modules_fixtures/mod.rs from the real hdWGCNA 0.4.13 functions.
# After regenerating, run: rustfmt --edition 2024 crates/bixverse-sc/tests/hdwgcna_modules_fixtures/mod.rs
# Run from the repository root: R_LIBS=<lib> Rscript dev/gen_hdwgcna_modules_fixtures.R
#
# Toy oracle: the planted-module toy of dev/hdwgcna_toy.R, with five deterministic integer edits that force
# the cases the contract names, goes through a manual SetModules, ModuleEigengenes (no group.by.vars), ModuleConnectivity
# (harmonized = FALSE), ReassignModules, GetHubGenes and ResetModuleNames. Matrices are written in the Rust layout:
# programme columns [grey, then the non-grey levels in level order]; labels are 0 = grey, k = k-th non-grey level.
# Single-cell MEs are stored twice: Seurat's irlba PC1 and an exact SVD PC1 of the same scaled matrix.
# Grey: ModuleEigengenes loops over every level of modules$module, grey included, so R returns an MEgrey
# column (ordered by orderMEs with the others) and ModuleConnectivity a kME_grey column; the fixtures hold both.
suppressMessages({library(hdWGCNA); library(WGCNA)}); disableWGCNAThreads()
stopifnot(as.character(packageVersion("hdWGCNA")) == "0.4.13")
source("dev/hdwgcna_toy.R")

toy <- make_toy(); orig <- toy$counts; counts <- orig
# Edits (1-based genes). Rust replays them on the same LCG counts; COUNTS_SUM guards the replay.
CAP <- 12; CLIP_VALUE <- 400
CLIP_GENE <- 135                      # sparse gene: all zero but one cell, so its z-score exceeds the Seurat clip of 10
NEG1_GENE <- 91; NEG1_ANTI <- 3; NEG1_PLUS <- 33   # anti-correlated with module 1, tracks module 2: negative own kME, moves to module 2
NEG2_GENE <- 101; NEG2_ANTI <- c(3, 33, 58)        # anti-correlated with all three modules: negative own kME, moves to grey
LOW_GENE <- 140; LOW_CELL <- 7; LOW_LEVEL <- 12     # constant but for one cell: z of that cell is about -20, which Seurat leaves unclipped
CLIP_CELL <- which(orig[CLIP_GENE, ] > 0)[1]
counts[CLIP_GENE, ] <- 0; counts[CLIP_GENE, CLIP_CELL] <- CLIP_VALUE
counts[NEG1_GENE, ] <- pmax(0, CAP - orig[NEG1_ANTI, ]) + orig[NEG1_PLUS, ]
counts[NEG2_GENE, ] <- Reduce(`+`, lapply(NEG2_ANTI, function(h) pmax(0, CAP - orig[h, ])))
counts[LOW_GENE, ] <- LOW_LEVEL; counts[LOW_GENE, LOW_CELL] <- 0
o <- toy_object(counts, toy$emb, toy$cell_type, toy$Sample)

lv <- c("turquoise", "grey", "blue", "brown")            # grey neither first nor last
layout <- c("grey", setdiff(lv, "grey"))
lab <- rep("grey", 150); lab[1:30] <- "turquoise"; lab[31:55] <- "blue"; lab[56:75] <- "brown"
lab[NEG1_GENE] <- "turquoise"; lab[NEG2_GENE] <- "brown"; lab[CLIP_GENE] <- "brown"; lab[LOW_GENE] <- "turquoise"
rank_of <- function(x) ifelse(x == "grey", 0L, match(x, setdiff(lv, "grey")))
mods <- data.frame(gene_name = rownames(counts), module = factor(lab, levels = lv), color = lab, stringsAsFactors = FALSE)
rownames(mods) <- mods$gene_name

o <- SetupForWGCNA(o, gene_select = "custom", gene_list = rownames(counts), wgcna_name = "mod")
o <- SetModules(o, mods, "mod")
o <- suppressWarnings(ModuleEigengenes(o, wgcna_name = "mod", verbose = FALSE))
mes_r <- as.matrix(GetMEs(o, harmonized = FALSE, "mod"))     # columns in orderMEs order
me_order <- match(colnames(mes_r), layout) - 1L
mes_irlba <- mes_r[, layout]

# Exact reference: Seurat ScaleData (centre, sd with n - 1, clip above at scale.max) on the unscaled `data` layer, then
# the SVD of cells x genes without re-centring (RunPCA on scale.data), u1 * d1, sign by the per-cell mean of unscaled data.
dat <- as.matrix(Seurat::GetAssayData(o, assay = "RNA", layer = "data"))
stopifnot("zero-variance gene" = all(apply(dat, 1, sd) > 0))
exact_me <- function(genes, scale_max = 10, both_sides = FALSE) {
  x <- t(dat[genes, , drop = FALSE])
  z <- scale(x); z[z > scale_max] <- scale_max
  if (both_sides) z[z < -scale_max] <- -scale_max
  s <- svd(z, nu = 1, nv = 1); me <- s$u[, 1] * s$d[1]
  if (cor(rowMeans(x), me) < 0) -me else me
}
mes_exact <- sapply(layout, function(l) exact_me(which(lab == l)))
mes_noclip <- exact_me(which(lab == "brown"), Inf)
clip_effect <- max(abs(mes_noclip - mes_exact[, "brown"]))
lowclip_effect <- max(abs(exact_me(which(lab == "turquoise"), 10, TRUE) - mes_exact[, "turquoise"]))
gap <- apply(abs(mes_irlba - mes_exact), 2, max) / apply(abs(mes_exact), 2, max)
cat("max z of clip gene before clipping:", max(scale(t(dat[CLIP_GENE, , drop = FALSE]))), "\n")
cat("clip changes the brown ME by up to", clip_effect, "; a lower clip would change turquoise by", lowclip_effect, "\nirlba vs exact, relative per programme:", format(gap), "\n")
stopifnot("clip not forced" = max(scale(dat[CLIP_GENE, ])) > 10, "clip does not move the ME" = clip_effect > 1e-3,
          "low side not forced" = min(scale(dat[LOW_GENE, ])) < -10, "a lower clip would not move the ME" = lowclip_effect > 1e-3)
stopifnot("exact path disagrees with Seurat" = all(gap < 1e-3))

# kME on the R MEs (reassign off), then the automatic reassignment, one call and two explicit steps agree.
o1 <- suppressWarnings(ModuleConnectivity(o, harmonized = FALSE, reassign_modules = FALSE, wgcna_name = "mod"))
m1 <- GetModules(o1, "mod")
kme_pre <- as.matrix(m1[, paste0("kME_", layout)])
o2 <- suppressWarnings(ModuleConnectivity(o, harmonized = FALSE, reassign_modules = TRUE, wgcna_name = "mod"))
m2 <- GetModules(o2, "mod")
stopifnot(identical(as.matrix(m2[, paste0("kME_", layout)]), kme_pre))
invisible(capture.output(o3 <- ReassignModules(o1, harmonized = FALSE, wgcna_name = "mod")))
stopifnot(identical(as.character(GetModules(o3, "mod")$module), as.character(m2$module)))
labels_after <- rank_of(as.character(m2$module))
labels_before <- rank_of(lab)
own <- kme_pre[cbind(seq_len(150), labels_before + 1L)]
moved <- which(labels_after != labels_before)
cat("negative own kME (non-grey):", sum(own < 0 & labels_before > 0), " moved:", length(moved), " to grey:", sum(labels_after[moved] == 0), "\n")
stopifnot("grey genes moved" = all(labels_after[labels_before == 0] == 0),
          "neg1 not moved to module 2" = labels_after[NEG1_GENE] == 2L,
          "neg2 not moved to grey" = labels_after[NEG2_GENE] == 0L,
          "every negative-own non-grey gene moves" = all(labels_after[own < 0 & labels_before > 0] != labels_before[own < 0 & labels_before > 0]),
          "only negative-own genes move" = all(own[moved] < 0))

hubs <- GetHubGenes(o2, n_hubs = 10, wgcna_name = "mod")
o4 <- ResetModuleNames(o2, new_name = "M", wgcna_name = "mod")
levels_new <- levels(GetModules(o4, "mod")$module)

out <- c(sprintf("// Generated by dev/gen_hdwgcna_modules_fixtures.R against hdWGCNA %s, Seurat %s, R %s. Do not edit.\n",
                 packageVersion("hdWGCNA"), packageVersion("Seurat"), getRversion()),
         sprintf("pub const CAP: u32 = %d;\npub const CLIP_VALUE: u32 = %d;\npub const CLIP_GENE: usize = %d;\npub const CLIP_CELL: usize = %d;\n",
                 CAP, CLIP_VALUE, CLIP_GENE - 1L, CLIP_CELL - 1L),
         sprintf("pub const NEG1_GENE: usize = %d;\npub const NEG1_ANTI: usize = %d;\npub const NEG1_PLUS: usize = %d;\n", NEG1_GENE - 1L, NEG1_ANTI - 1L, NEG1_PLUS - 1L),
         sprintf("pub const NEG2_GENE: usize = %d;\npub const LOW_GENE: usize = %d;\npub const LOW_CELL: usize = %d;\npub const LOW_LEVEL: u32 = %d;\n", NEG2_GENE - 1L, LOW_GENE - 1L, LOW_CELL - 1L, LOW_LEVEL),
         arr("NEG2_ANTI", "usize", NEG2_ANTI - 1L),
         sprintf("pub const COUNTS_SUM: f64 = %.1f;\npub const N_CELLS: usize = %d;\npub const N_PROG: usize = %d;\n", sum(counts), ncol(counts), length(layout)),
         sprintf("pub const SCALE_MAX: f64 = %.1f;\npub const CLIP_EFFECT: f64 = %.17g;\npub const LOWCLIP_EFFECT: f64 = %.17g;\n", 10, clip_effect, lowclip_effect),
         arr("LABELS", "usize", labels_before),
         arr("LABELS_AFTER", "usize", labels_after),
         arr("ME_ORDER", "usize", me_order),
         farr("ME_IRLBA", as.vector(t(mes_irlba))),
         farr("ME_EXACT", as.vector(t(mes_exact))),
         farr("KME_PRE", as.vector(t(kme_pre))),
         # hubs in R's row order: level order, descending kME, ties kept
         arr("HUB_GENE", "usize", match(hubs$gene_name, rownames(counts)) - 1L),
         arr("HUB_MODULE", "usize", rank_of(as.character(hubs$module))),
         farr("HUB_KME", hubs$kME),
         sprintf("pub const LEVELS: [&str; %d] = [%s];\n", length(lv), paste0("\"", lv, "\"", collapse = ", ")),
         sprintf("pub const LEVELS_NEW: [&str; %d] = [%s];\n", length(levels_new), paste0("\"", levels_new, "\"", collapse = ", ")))
dir.create("crates/bixverse-sc/tests/hdwgcna_modules_fixtures", showWarnings = FALSE)
writeLines(out, "crates/bixverse-sc/tests/hdwgcna_modules_fixtures/mod.rs", sep = "")
