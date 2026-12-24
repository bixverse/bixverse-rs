//! This module contains Rust-based methods of various common bioinformatics
//! methods, accelerated and optimised were possible via multi-threading and
//! data structures with good cache locality

pub mod cis_target;
pub mod coremo;
#[cfg(feature = "dge")]
pub mod dge_bulk;
pub mod dgrdl;
pub mod diffcor;
/// Dynamic hybrid tree cut of an average-linkage dendrogram.
pub mod dynamic_tree_cut;
pub mod graph_diffusions;
/// Weighted gene co-expression network analysis (hdWGCNA's network construction).
pub mod hdwgcna;
pub mod ica;
pub mod lda;
/// Characterisation of gene modules: kME, eigengene order, reassignment, hubs and names.
pub mod module_programmes;
pub mod multi_cca;
pub mod nmf_bulk;
pub mod nmf_hals;
pub mod nmf_programs;
pub mod nmf_usage_test;
pub mod rbh;
pub mod snf;
#[cfg(test)]
mod test_lcg;
