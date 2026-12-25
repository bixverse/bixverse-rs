//! Seeded generator shared by the unit tests of the hdWGCNA methods.
//!
//! The Numerical Recipes LCG, the one the R fixture generators use, so a matrix
//! is rebuilt identically on both sides without float data crossing as text.

/// Linear congruential generator over a 32 bit state.
pub(crate) struct Lcg(
    /// Current state, the seed before the first draw.
    pub u64,
);

impl Lcg {
    /// Next uniform draw.
    ///
    /// ### Returns
    ///
    /// A value in `[0, 1)`.
    pub(crate) fn unif(&mut self) -> f64 {
        self.0 = (1664525 * self.0 + 1013904223) % 4294967296;
        self.0 as f64 / 4294967296.0
    }

    /// Next approximately standard normal draw (sum of twelve uniforms, minus
    /// six).
    ///
    /// ### Returns
    ///
    /// The draw.
    pub(crate) fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.unif()).sum::<f64>() - 6.0
    }

    /// A Gaussian cloud of `n` points in the plane.
    ///
    /// ### Params
    ///
    /// * `n` - Number of points
    /// * `cx` - Centre, first coordinate
    /// * `cy` - Centre, second coordinate
    /// * `sd` - Standard deviation of both coordinates
    ///
    /// ### Returns
    ///
    /// The points; all `x` are drawn before all `y`, as the R generator does.
    pub(crate) fn blob(&mut self, n: usize, cx: f64, cy: f64, sd: f64) -> Vec<(f64, f64)> {
        let x: Vec<f64> = (0..n).map(|_| cx + sd * self.gauss()).collect();
        let y: Vec<f64> = (0..n).map(|_| cy + sd * self.gauss()).collect();
        x.into_iter().zip(y).collect()
    }

    /// `n` points uniform in the square `[lo, hi]^2`.
    ///
    /// ### Params
    ///
    /// * `n` - Number of points
    /// * `lo` - Lower bound of both coordinates
    /// * `hi` - Upper bound of both coordinates
    ///
    /// ### Returns
    ///
    /// The points; all `x` are drawn before all `y`.
    pub(crate) fn boxed(&mut self, n: usize, lo: f64, hi: f64) -> Vec<(f64, f64)> {
        let x: Vec<f64> = (0..n).map(|_| lo + (hi - lo) * self.unif()).collect();
        let y: Vec<f64> = (0..n).map(|_| lo + (hi - lo) * self.unif()).collect();
        x.into_iter().zip(y).collect()
    }
}
