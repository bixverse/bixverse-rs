# Verifies that the R oracle environment matches versions.tsv. Run:
#   Rscript dev/hdwgcna/r-env/check.R
# (library: $HDWGCNA_R_LIB, default ~/.local/share/R/hdwgcna-oracle, see
# README.md). Exits 0 when R and every pinned package are present at the pinned
# version, 1 otherwise. The generators in dev/ assert the versions they depend
# on themselves; this checks all of them at once.
.libPaths(c(
  normalizePath(
    Sys.getenv("HDWGCNA_R_LIB", "~/.local/share/R/hdwgcna-oracle"),
    mustWork = FALSE
  ),
  .libPaths()
))
pins <- read.delim("dev/hdwgcna/r-env/versions.tsv", stringsAsFactors = FALSE)
r_pin <- "4.6.2"
bad <- character()
if (as.character(getRversion()) != r_pin)
  bad <- c(bad, sprintf("R %s (pinned %s)", getRversion(), r_pin))
for (i in seq_len(nrow(pins))) {
  have <- tryCatch(packageVersion(pins$package[i]), error = function(e) NULL)
  # package_version() reads "1.63-1" and "1.63.1" alike, as R does
  if (is.null(have))
    bad <- c(
      bad,
      sprintf("%s missing (pinned %s)", pins$package[i], pins$version[i])
    ) else if (have != package_version(pins$version[i]))
    bad <- c(
      bad,
      sprintf("%s %s (pinned %s)", pins$package[i], have, pins$version[i])
    )
}
if (length(bad)) {
  cat(
    "R environment mismatch:\n",
    paste0("  ", bad, collapse = "\n"),
    "\n",
    sep = ""
  )
  quit(status = 1)
}
cat(
  "R environment matches versions.tsv:",
  nrow(pins),
  "packages + R",
  r_pin,
  "\n"
)
