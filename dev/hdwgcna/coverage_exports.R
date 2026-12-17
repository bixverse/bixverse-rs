# Prints the sorted exports of the installed hdWGCNA, one per line (144 at 0.4.13).
# Run: R_LIBS=<lib> Rscript dev/hdwgcna/coverage_exports.R
cat(sort(getNamespaceExports("hdWGCNA")), sep = "\n")
