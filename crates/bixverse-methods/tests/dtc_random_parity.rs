//! Random-tree parity of `dynamic_tree_cut_hybrid` against R's `cutreeHybrid`.
//!
//! The cases come from `dev/hdwgcna/dtc_random_parity.R` (seeded trees, R's
//! labels), so the test needs R output and is ignored by default:
//!
//! ```text
//! R_LIBS=<lib> Rscript dev/hdwgcna/dtc_random_parity.R <file>
//! DTC_RANDOM_PARITY=<file> cargo test -p bixverse-methods --features dge \
//!     --test dtc_random_parity -- --ignored --nocapture
//! ```
//!
//! Every case is classified as an exact match, a match up to label renumbering,
//! a real mismatch, or a Rust error; it fails on the last two.

use bixverse_core::ml::clustering::hierarchical::LinkageStep;
use bixverse_methods::methods::dynamic_tree_cut::{TreeCutParams, dynamic_tree_cut_hybrid};
use rustc_hash::FxHashMap;

/////////////
// Helpers //
/////////////

/// One random tree with R's cut of it.
struct Case {
    /// Seed of the tree
    seed: u64,
    /// Name of the generator family
    family: String,
    /// Number of objects
    n: usize,
    /// Minimum cluster size of the cut
    min_cluster_size: usize,
    /// Deep split level of the cut
    deep_split: u8,
    /// How the cut height was chosen
    cut_kind: String,
    /// Cut height, `None` for the automatic one
    cut_height: Option<f64>,
    /// First child of every merge
    merge_a: Vec<usize>,
    /// Second child of every merge
    merge_b: Vec<usize>,
    /// Height of every merge
    heights: Vec<f64>,
    /// Condensed distances
    dist: Vec<f64>,
    /// R's label of every object
    labels: Vec<usize>,
}

/// Parses a tagged line of whitespace-separated numbers.
///
/// ### Params
///
/// * `line` - The line
/// * `tag` - Prefix the line must start with
///
/// ### Returns
///
/// The values.
fn nums<T: std::str::FromStr>(line: &str, tag: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    let rest = line.strip_prefix(tag).expect("line tag");
    rest.split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

/// Parses the R script's output, six lines per case.
///
/// ### Params
///
/// * `text` - File contents
///
/// ### Returns
///
/// The cases in file order.
fn parse(text: &str) -> Vec<Case> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let mut cases = Vec::new();
    while let Some(head) = lines.next() {
        let f: Vec<&str> = head.split_whitespace().collect();
        assert_eq!(f[0], "CASE", "unexpected line {head}");
        cases.push(Case {
            seed: f[1].parse().unwrap(),
            family: f[2].to_owned(),
            n: f[3].parse().unwrap(),
            min_cluster_size: f[4].parse().unwrap(),
            deep_split: f[5].parse().unwrap(),
            cut_kind: f[6].to_owned(),
            cut_height: f[7].parse().ok(),
            merge_a: nums(lines.next().unwrap(), "A "),
            merge_b: nums(lines.next().unwrap(), "B "),
            heights: nums(lines.next().unwrap(), "H "),
            dist: nums(lines.next().unwrap(), "D "),
            labels: nums(lines.next().unwrap(), "L "),
        });
    }
    cases
}

/// Same partition with label 0 fixed, up to a bijection of the non-zero labels.
///
/// ### Params
///
/// * `a` - One labelling
/// * `b` - The other labelling
///
/// ### Returns
///
/// Whether the two partitions agree.
fn same_partition(a: &[usize], b: &[usize]) -> bool {
    let (mut fwd, mut back) = (FxHashMap::default(), FxHashMap::default());
    a.iter().zip(b).all(|(&x, &y)| {
        (x == 0) == (y == 0) && *fwd.entry(x).or_insert(y) == y && *back.entry(y).or_insert(x) == x
    })
}

///////////
// Tests //
///////////

/// Every random tree is cut as R cuts it, up to label numbering on size ties.
#[test]
#[ignore = "needs the R output of dev/hdwgcna/dtc_random_parity.R in DTC_RANDOM_PARITY"]
fn test_random_trees_match_cutreehybrid() {
    let path =
        std::env::var("DTC_RANDOM_PARITY").expect("set DTC_RANDOM_PARITY to the R output file");
    let cases = parse(&std::fs::read_to_string(path).unwrap());
    // A full run holds at least 500 trees; a smaller file needs the floor
    // lowered on purpose.
    let floor: usize = std::env::var("DTC_PARITY_MIN_CASES").map_or(500, |v| v.parse().unwrap());
    assert!(cases.len() >= floor, "only {} cases", cases.len());

    let (mut exact, mut renumbered) = (0, 0);
    let mut renumbered_distinct: Vec<&Case> = Vec::new();
    let mut real: Vec<(&Case, Vec<usize>)> = Vec::new();
    let mut errors: Vec<(&Case, String)> = Vec::new();
    for c in &cases {
        let steps: Vec<_> = (0..c.n - 1)
            .map(|k| LinkageStep {
                left: c.merge_a[k],
                right: c.merge_b[k],
                distance: c.heights[k],
                size: 0,
            })
            .collect();
        let params = TreeCutParams {
            min_cluster_size: c.min_cluster_size,
            deep_split: c.deep_split,
            cut_height: c.cut_height,
        };
        let run =
            std::panic::catch_unwind(|| dynamic_tree_cut_hybrid(&steps, c.n, &c.dist, &params));
        match run {
            Err(_) => errors.push((c, "panic".to_owned())),
            Ok(Err(e)) => errors.push((c, e.to_string())),
            Ok(Ok(got)) if got == c.labels => exact += 1,
            Ok(Ok(got)) if same_partition(&got, &c.labels) => {
                renumbered += 1;
                // R and this code break size ties differently; renumbering with
                // all sizes distinct would be a surprise.
                let mut sizes: Vec<usize> = (1..=*c.labels.iter().max().unwrap())
                    .map(|l| c.labels.iter().filter(|&&x| x == l).count())
                    .collect();
                sizes.sort_unstable();
                if sizes.windows(2).all(|w| w[0] != w[1]) {
                    renumbered_distinct.push(c);
                }
            }
            Ok(Ok(got)) => real.push((c, got)),
        }
    }

    let describe = |c: &Case| {
        let tied = c.heights.windows(2).any(|w| w[0] == w[1]);
        format!(
            "seed {} {} n {} min_cluster_size {} deep_split {} cut {} tied_heights {}",
            c.seed, c.family, c.n, c.min_cluster_size, c.deep_split, c.cut_kind, tied
        )
    };
    println!(
        "cases {}: exact {exact}, renumbering only {renumbered}, real mismatch {}, rust error {}",
        cases.len(),
        real.len(),
        errors.len()
    );
    println!(
        "renumbering only, all cluster sizes distinct: {}",
        renumbered_distinct.len()
    );
    for c in &renumbered_distinct {
        println!("RENUMBERED-DISTINCT {}", describe(c));
    }
    for (c, got) in &real {
        println!(
            "MISMATCH {}\n  R   {:?}\n  rs  {got:?}",
            describe(c),
            c.labels
        );
    }
    for (c, e) in &errors {
        println!("ERROR {}: {e}", describe(c));
    }
    assert!(
        real.is_empty() && errors.is_empty() && renumbered_distinct.is_empty(),
        "see the list above"
    );
}
