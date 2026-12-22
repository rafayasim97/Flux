use flux_core::ops::matmul::multiply;
use flux_core::Result;
use flux_lm::infer::Model;
use flux_lm::{Config, Gpt, Sampling, Vocab};
use rand::{rngs::StdRng, SeedableRng};
use std::hint::black_box;
use std::time::Instant;

/// Fastest of several runs, in seconds.
fn best(mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    let start = Instant::now();
    while start.elapsed().as_secs_f32() < 1.0 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

pub fn run() -> Result<()> {
    println!("Matrix multiplication");
    for n in [64, 256, 1024] {
        let a: Vec<f32> = (0..n * n).map(|i| (i % 100) as f32 * 0.01).collect();
        let secs = best(|| {
            black_box(multiply(black_box(&a), black_box(&a), n, n, n));
        });
        let gflops = 2.0 * (n as f64).powi(3) / secs / 1e9;
        println!(
            "  {n:>4} x {n:<4} {:>9.3} ms {gflops:>7.1} GFLOP/s",
            secs * 1e3
        );
    }

    let config = Config {
        context: 64,
        width: 96,
        layers: 3,
        heads: 4,
    };
    let text: String = (32u8..97).map(char::from).collect();
    let gpt = Gpt::new(
        config,
        Vocab::from_text(&text),
        &mut StdRng::seed_from_u64(1),
    )?;
    let x: Vec<usize> = (0..16 * 64).map(|i| i * 7 % 65).collect();
    let mut result = Ok(());
    let secs = best(|| {
        if let Err(e) = gpt.loss_and_grads(&x, &x) {
            result = Err(e);
        }
    });
    result?;
    println!(
        "GPT with {} weights, default `flux train` batch",
        gpt.num_params()
    );
    println!("  forward and backward {:.1} ms", secs * 1e3);
    let model = gpt.to_inference()?;
    println!(
        "  writing {:.0} characters a second",
        writing_speed(&model)?
    );

    // GPT-2 small's size, with made-up weights, so it needs no download.
    let gpt2 = Model::for_benchmark(50257, 1024, 768, 12, 12)?;
    println!("GPT-2 small sized model, {} weights", gpt2.num_params());
    println!("  writing {:.1} tokens a second", writing_speed(&gpt2)?);
    Ok(())
}

fn writing_speed(model: &Model) -> Result<f64> {
    let mut rng = StdRng::seed_from_u64(1);
    let start = Instant::now();
    model.generate(&[0], 64, Sampling::GREEDY, &mut rng, |_| {})?;
    Ok(64.0 / start.elapsed().as_secs_f64())
}
