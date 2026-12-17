use bixverse_methods::methods::hdwgcna::{HdWgcnaParams, SoftPower, construct_network};
use faer::Mat;
use std::hint::black_box;
use std::time::{Duration, Instant};

const WARMUPS: usize = 5;
const RUNS: usize = 10;

fn main() {
    let expression = Mat::from_fn(128, 64, |sample, gene| {
        let sample = sample as f64;
        let gene = gene as f64;
        (sample * 0.17 + gene * 0.09).sin()
            + 0.3 * (sample * 0.11 - gene * 0.05).cos()
            + 0.01 * ((sample + gene) * 0.7).sin()
    });
    let params = HdWgcnaParams {
        soft_power: SoftPower::Fixed(6),
        min_module_size: 2,
        ..HdWgcnaParams::default()
    };

    for _ in 0..WARMUPS {
        black_box(construct_network(expression.as_ref(), &params).unwrap());
    }

    let mut durations = Vec::<Duration>::with_capacity(RUNS);
    for _ in 0..RUNS {
        let start = Instant::now();
        black_box(construct_network(expression.as_ref(), &params).unwrap());
        durations.push(start.elapsed());
    }
    durations.sort_unstable();
    let median = (durations[RUNS / 2 - 1] + durations[RUNS / 2]) / 2;

    println!(
        "shape=128x64 power=6 min_module_size=2 warmups={WARMUPS} runs={RUNS} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
        median.as_secs_f64() * 1_000.0,
        durations[0].as_secs_f64() * 1_000.0,
        durations[RUNS - 1].as_secs_f64() * 1_000.0,
    );
}
