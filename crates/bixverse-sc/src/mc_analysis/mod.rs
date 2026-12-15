//! Meta cell analysis methods that have no single-cell twin. Everything that
//! reads counts runs the single-cell driver over an
//! [`InMemoryCounts`](bixverse_sc_data::store::in_memory::InMemoryCounts) of
//! the metacell matrix instead.

pub mod metacell_density;
