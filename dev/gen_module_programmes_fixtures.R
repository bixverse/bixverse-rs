# Writes crates/bixverse-methods/tests/module_programmes_fixtures/mod.rs from
# hdWGCNA 0.4.13 and WGCNA 1.74. Run from the repository root:
#   R_LIBS=<lib> Rscript dev/gen_module_programmes_fixtures.R
# After regenerating, run:
#   rustfmt --edition 2024 \
#     crates/bixverse-methods/tests/module_programmes_fixtures/mod.rs
#
# Oracle for the module characterisation functions. No cells and no store: small
# matrices whose entries are exact binary fractions (kME tables) or written with
# 17 significant digits (random MEs), so Rust reads the very same doubles.
# Programme columns follow the Rust layout [grey, non-grey levels in level
# order]; labels are 0 = grey, k = k-th non-grey level.

# Attached rather than namespaced: hdWGCNA and WGCNA rely on their imports
# masking base functions.
suppressMessages({
  library(hdWGCNA)
  library(WGCNA)
  library(Seurat)
})
disableWGCNAThreads()
stopifnot(as.character(packageVersion("hdWGCNA")) == "0.4.13")
source("dev/hdwgcna_toy.R") # arr(), farr()

# helpers ----------------------------------------------------------------------

#' Builds a WGCNA-set-up Seurat object around a hand-made kME table
#'
#' @param lv Character vector. Module levels.
#' @param lab Character vector. Module per gene.
#' @param kme Numeric matrix. Genes x levels.
#'
#' @returns A Seurat object with modules and zero eigengenes under `t`.
craft_obj <- function(lv, lab, kme) {
  g <- sprintf("g%02d", seq_along(lab))
  m <- matrix(0, length(g), 4, dimnames = list(g, paste0("c", 1:4)))
  m[1, 1] <- 1
  o <- suppressWarnings(SetupForWGCNA(
    CreateSeuratObject(counts = Matrix::Matrix(m, sparse = TRUE)),
    gene_select = "custom",
    gene_list = g,
    wgcna_name = "t"
  ))
  df <- cbind(
    data.frame(
      gene_name = g,
      module = factor(lab, levels = lv),
      color = lab,
      stringsAsFactors = FALSE
    ),
    setNames(as.data.frame(kme), paste0("kME_", lv))
  )
  rownames(df) <- g
  o <- SetModules(o, df, "t")
  SetMEs(
    o,
    matrix(0, 4, length(lv), dimnames = list(colnames(m), lv)),
    harmonized = FALSE,
    wgcna_name = "t"
  )
}

#' Position of each label among the non-grey levels
#'
#' @param x Character vector. Labels.
#' @param lv Character vector. Module levels.
#'
#' @returns Integer vector, 0 being grey.
rank_of <- function(x, lv) {
  ifelse(x == "grey", 0L, match(x, setdiff(lv, "grey")))
}

#' Reorders kME columns into the Rust layout, grey first
#'
#' @param kme Numeric matrix. Genes x levels.
#' @param lv Character vector. Module levels.
#'
#' @returns The reordered matrix.
to_layout <- function(kme, lv) {
  kme[, c("grey", setdiff(lv, "grey")), drop = FALSE]
}

# kME --------------------------------------------------------------------------

# A. kME against hdWGCNA's corSparse on identical inputs.
set.seed(7)
X <- matrix(rnorm(20 * 9), 20, 9)
X[] <- pmax(0, round(X, 0))
Y <- matrix(rnorm(20 * 3), 20, 3)
kme_r <- hdWGCNA:::corSparse(Matrix::Matrix(X, sparse = TRUE), Y)

# eigengene order --------------------------------------------------------------

# B. orderMEs as hdWGCNA calls it: columns named by module, so "grey" is an
# ordinary column (greyName is "MEgrey").
order_cases <- lapply(c(12, 7, 3), \(p) {
  set.seed(100 + p)
  df <- as.data.frame(matrix(rnorm(30 * p), 30, p))
  colnames(df) <- c(letters[1:4], "grey", letters[5:26])[1:p]
  list(
    x = as.matrix(df),
    order = match(colnames(WGCNA::orderMEs(df)), colnames(df)) - 1L
  )
})

# module reassignment ----------------------------------------------------------

# C. ReassignModules (auto) on kME tables in level order [a, grey, b, c]:
# strict `< 0` boundary, grey genes inert, own kME exactly 0 not negative,
# all-negative to grey.
lv <- c("a", "grey", "b", "c")
tab <- rbind(
  #  label    a       grey    b       c
  c(0, -0.5, -0.25, 0.5, 0.125), # negative grey kME stays grey: R skips grey genes
  c(1, -0.25, 0.875, 0.5, 0.125), # a, own negative, b highest -> b
  c(2, -0.5, 0.125, -0.125, -0.25), # b, all non-grey negative -> grey
  c(3, 0.25, 0.0, 0.75, -0.125), # c, own negative -> b
  c(1, 0.5, 0.0, 0.875, 0.25), # a, own positive -> stays: only negatives move
  c(2, -0.375, 0.0, -0.0625, -0.5), # b, max non-grey -0.0625 < 0 -> grey
  c(3, 0.0, 0.0, -0.25, -0.125), # c, own negative, max non-grey exactly 0 (not < 0) -> a
  c(1, 0.0, 0.0, 0.5, 0.5)
) # a, own exactly 0 -> stays
labs_c <- c("grey", lv[-2])[tab[, 1] + 1]
kme_c <- tab[, c(2, 3, 4, 5)]
colnames(kme_c) <- lv
o <- craft_obj(lv, labs_c, kme_c)
invisible(capture.output(
  o_r <- ReassignModules(o, harmonized = FALSE, wgcna_name = "t")
))
after_c <- rank_of(as.character(GetModules(o_r, "t")$module), lv)
stopifnot(identical(after_c, c(0L, 2L, 0L, 2L, 1L, 0L, 1L, 1L)))
# A tie for the highest kME makes R's sapply return a ragged list and strsplit
# fail: R errors, Rust picks the first.
kme_t <- rbind(c(-0.25, 0.0, 0.5, 0.5), c(-0.25, 0.0, 0.75, 0.25))
colnames(kme_t) <- lv
o_t <- craft_obj(lv, c("a", "a"), kme_t)
stopifnot(
  "R no longer errors on a tie" = inherits(
    try(
      capture.output(ReassignModules(
        o_t,
        harmonized = FALSE,
        wgcna_name = "t"
      )),
      silent = TRUE
    ),
    "try-error"
  )
)

# hub genes --------------------------------------------------------------------

# D. GetHubGenes: slice_max keeps ties at the n-th place, so n_hubs = 3 returns
# 5 genes for module a.
lv_h <- c("a", "grey", "b")
kme_h <- cbind(
  a = c(0.875, 0.75, 0.625, 0.625, 0.625, 0.5, 0.25, -0.125, 0.0, 0.0, 0.0),
  grey = c(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.99, 0.98, 0.97),
  b = c(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.25)
)
labs_h <- c(rep("a", 8), "grey", "b", "b")
hubs <- GetHubGenes(
  craft_obj(lv_h, labs_h, kme_h),
  n_hubs = 3,
  wgcna_name = "t"
)

# module names -----------------------------------------------------------------

# E. ResetModuleNames with grey in every position, and absent.
name_cases <- list(
  c("blue", "grey", "turquoise", "brown", "red"),
  c("grey", "blue", "brown"),
  c("blue", "brown", "grey"),
  c("blue", "brown")
)
name_new <- lapply(name_cases, \(l) {
  labs <- rep(l, length.out = 6)
  levels(
    GetModules(
      ResetModuleNames(
        craft_obj(l, labs, matrix(0, 6, length(l))),
        new_name = "M",
        wgcna_name = "t"
      ),
      "t"
    )$module
  )
})

# fixtures ---------------------------------------------------------------------

out <- c(
  sprintf(
    "// Generated by dev/gen_module_programmes_fixtures.R against hdWGCNA %s, WGCNA %s, R %s. Do not edit.\n",
    packageVersion("hdWGCNA"),
    packageVersion("WGCNA"),
    getRversion()
  ),
  sprintf(
    "pub const COR_CELLS: usize = %d;\npub const COR_GENES: usize = %d;\npub const COR_PROGS: usize = %d;\n",
    nrow(X),
    ncol(X),
    ncol(Y)
  ),
  farr("COR_X", as.vector(t(X))),
  farr("COR_Y", as.vector(t(Y))),
  farr("COR_KME", as.vector(t(kme_r))),
  sprintf("pub const ORDER_ROWS: usize = 30;\n"),
  arr("ORDER_COLS", "usize", vapply(order_cases, \(k) ncol(k$x), integer(1))),
  farr("ORDER_X", unlist(lapply(order_cases, \(k) as.vector(t(k$x))))),
  arr("ORDER_R", "usize", unlist(lapply(order_cases, `[[`, "order"))),
  # reassignment: labels and kME in the Rust layout [grey, a, b, c]
  arr("REASSIGN_LABELS", "usize", rank_of(labs_c, lv)),
  farr("REASSIGN_KME", as.vector(t(to_layout(kme_c, lv)))),
  arr("REASSIGN_AFTER", "usize", after_c),
  arr("TIE_LABELS", "usize", c(1L, 1L)),
  farr("TIE_KME", as.vector(t(to_layout(kme_t, lv)))),
  arr("HUB_LABELS", "usize", rank_of(labs_h, lv_h)),
  farr("HUB_KME_TABLE", as.vector(t(to_layout(kme_h, lv_h)))),
  arr(
    "HUB_GENE",
    "usize",
    match(hubs$gene_name, sprintf("g%02d", seq_along(labs_h))) - 1L
  ),
  arr("HUB_MODULE", "usize", rank_of(as.character(hubs$module), lv_h)),
  farr("HUB_KME", hubs$kME),
  sprintf(
    "pub const NAME_CASES: [(&[&str], &[&str]); %d] = [%s];\n",
    length(name_cases),
    paste(
      mapply(
        \(a, b)
          sprintf(
            "(&[%s], &[%s])",
            paste0("\"", a, "\"", collapse = ", "),
            paste0("\"", b, "\"", collapse = ", ")
          ),
        name_cases,
        name_new
      ),
      collapse = ", "
    )
  )
)
dir.create(
  "crates/bixverse-methods/tests/module_programmes_fixtures",
  showWarnings = FALSE
)
writeLines(
  out,
  "crates/bixverse-methods/tests/module_programmes_fixtures/mod.rs",
  sep = ""
)
cat("hubs:\n")
print(hubs)
cat("names:\n")
print(name_new)
