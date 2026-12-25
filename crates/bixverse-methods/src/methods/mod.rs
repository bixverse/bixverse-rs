//! This module contains Rust-based methods of various common bioinformatics
//! methods, accelerated and optimised were possible via multi-threading and
//! data structures with good cache locality

pub mod cis_target;
pub mod coremo;
#[cfg(feature = "dge")]
pub mod dge_bulk;
pub mod dgrdl;
pub mod diffcor;
pub mod dynamic_tree_cut;
pub mod graph_diffusions;
pub mod hdwgcna;
pub mod ica;
pub mod lda;
pub mod module_programmes;
pub mod multi_cca;
pub mod nmf_bulk;
pub mod nmf_hals;
pub mod nmf_programmes;
pub mod nmf_usage_test;
pub mod rbh;
pub mod snf;
#[cfg(test)]
mod test_lcg;
