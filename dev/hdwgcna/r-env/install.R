# Builds the pinned oracle packages (the rows of versions.tsv whose source is
# cran, bioc:<release> or local:) into a fresh library, in file order, so a
# package follows its dependencies. Run from the repository root:
#   Rscript dev/hdwgcna/r-env/install.R
# The library is $HDWGCNA_R_LIB, default ~/.local/share/R/hdwgcna-oracle (see
# README.md). Then:
#   Rscript dev/hdwgcna/r-env/check.R
# `prerequisite` rows (Bioconductor and the Seurat stack) are not installed
# here; check.R reports them if they are missing. Installs use
# dependencies = FALSE, so dependencies must already be in the site or user
# library.
lib <- normalizePath(
  Sys.getenv("HDWGCNA_R_LIB", "~/.local/share/R/hdwgcna-oracle"),
  mustWork = FALSE
)
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
pins <- read.delim("dev/hdwgcna/r-env/versions.tsv", stringsAsFactors = FALSE)
for (i in seq_len(nrow(pins))) {
  pkg <- pins$package[i]
  ver <- pins$version[i]
  src <- pins$source[i]
  if (src == "cran" || startsWith(src, "bioc:")) {
    # a release is current at the top level and archived below it; try both
    urls <- if (src == "cran")
      c(
        sprintf(
          "https://cran.r-project.org/src/contrib/%s_%s.tar.gz",
          pkg,
          ver
        ),
        sprintf(
          "https://cran.r-project.org/src/contrib/Archive/%s/%s_%s.tar.gz",
          pkg,
          pkg,
          ver
        )
      ) else
      sprintf(
        "https://bioconductor.org/packages/%s/bioc/src/contrib/%s_%s.tar.gz",
        sub("^bioc:", "", src),
        pkg,
        ver
      )
    ok <- FALSE
    for (u in urls) {
      ok <- tryCatch(
        {
          install.packages(
            u,
            lib = lib,
            repos = NULL,
            type = "source",
            dependencies = FALSE,
            quiet = TRUE
          )
          TRUE
        },
        error = function(e) FALSE,
        warning = function(w) FALSE
      )
      if (ok) break
    }
    if (!ok) stop(sprintf("could not install %s %s from %s", pkg, ver, src))
  } else if (startsWith(src, "local:")) {
    spec <- sub("^local:", "", src)
    path <- sub("@.*$", "", spec)
    sha <- sub("^.*@", "", spec)
    stopifnot("run from the repository root" = file.exists("AGENTS.md"))
    # references live in the workspace root, two levels above a worktree
    cand <- c(path, file.path("..", "..", path))
    path <- cand[file.exists(cand)][1]
    if (is.na(path)) stop(sprintf("reference checkout of %s not found", pkg))
    head <- system2("git", c("-C", path, "rev-parse", "HEAD"), stdout = TRUE)
    dirty <- system2(
      "git",
      c("-C", path, "status", "--porcelain", "--untracked-files=no"),
      stdout = TRUE
    )
    if (!identical(head, sha))
      stop(sprintf("%s is at %s, pinned %s", path, head, sha))
    if (length(dirty)) stop(sprintf("%s has tracked modifications", path))
    install.packages(
      path,
      lib = lib,
      repos = NULL,
      type = "source",
      dependencies = FALSE,
      quiet = TRUE
    )
  }
}
cat("installed into", lib, "\n")
