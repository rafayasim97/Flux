use flux_core::optim::adamw::{clip_grad_norm, AdamW};
use flux_core::{FluxError, Result};
use flux_lm::{Config, Dataset, Gpt};
use rand::{rngs::StdRng, SeedableRng};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    /// Text file to learn from
    data: PathBuf,
    /// Where to save the model
    #[arg(short, long, default_value = "model.safetensors")]
    out: PathBuf,
    /// Rounds of training
    #[arg(long, default_value_t = 2000, value_parser = clap::value_parser!(u32).range(1..))]
    steps: u32,
    /// Snippets of text per round
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..))]
    batch: u32,
    /// Characters the model can look back at
    #[arg(long, default_value_t = 64)]
    context: usize,
    /// Numbers used to describe each character
    #[arg(long, default_value_t = 96)]
    width: usize,
    #[arg(long, default_value_t = 3)]
    layers: usize,
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// Highest learning rate
    #[arg(long, default_value_t = 0.003)]
    lr: f32,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

/// Starts gently, then slows down along a cosine curve to a tenth of the peak.
fn learning_rate(peak: f32, step: u32, steps: u32) -> f32 {
    let warmup = (steps / 20).clamp(1, 100);
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let done = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
    peak * (0.1 + 0.45 * (1.0 + (done * std::f32::consts::PI).cos()))
}

pub fn run(args: Args) -> Result<()> {
    let text = std::fs::read_to_string(&args.data)
        .map_err(|e| FluxError::Io(format!("{}: {e}", args.data.display())))?;
    let config = Config {
        context: args.context,
        width: args.width,
        layers: args.layers,
        heads: args.heads,
    };
    let data = Dataset::new(&text, args.context)?;
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut gpt = Gpt::new(config, data.vocab.clone(), &mut rng)?;
    println!(
        "{} characters of text, {} different ones, {} weights",
        text.chars().count(),
        data.vocab.len(),
        gpt.num_params()
    );

    // The same held-back snippets every time, so the scores can be compared.
    let mut test_rng = StdRng::seed_from_u64(0);
    let tests: Vec<_> = (0..8)
        .map(|_| data.batch(16, true, &mut test_rng))
        .collect();
    let test = |gpt: &Gpt| -> Result<f32> {
        let mut sum = 0.0;
        for (x, y) in &tests {
            sum += gpt.loss(x, y)?;
        }
        Ok(sum / tests.len() as f32)
    };

    let mut opt = AdamW::new(args.lr);
    let every = (args.steps / 10).max(1);
    let start = Instant::now();
    println!("step 0: held-back loss {:.3}", test(&gpt)?);
    for step in 0..args.steps {
        opt.lr = learning_rate(args.lr, step, args.steps);
        let (x, y) = data.batch(args.batch as usize, false, &mut rng);
        let (loss, mut grads) = gpt.loss_and_grads(&x, &y)?;
        if !loss.is_finite() {
            return Err(FluxError::Autograd(
                "training blew up, try a lower --lr".into(),
            ));
        }
        clip_grad_norm(&mut grads, 1.0);
        opt.step(&mut gpt.params, &grads)?;
        let done = step + 1;
        if done % every == 0 || done == args.steps {
            println!(
                "step {done}: loss {loss:.3}, held-back loss {:.3}, {:.0}s",
                test(&gpt)?,
                start.elapsed().as_secs_f32()
            );
            // Saved as it goes, so stopping early does not lose the work.
            gpt.save(&args.out)?;
        }
    }
    println!("saved {}", args.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::learning_rate;

    #[test]
    fn learning_rate_rises_then_falls() {
        assert!(learning_rate(1.0, 0, 1000) < 0.1);
        assert!((learning_rate(1.0, 50, 1000) - 1.0).abs() < 1e-3);
        assert!((learning_rate(1.0, 1000, 1000) - 0.1).abs() < 1e-3);
        assert!(learning_rate(1.0, 0, 1).is_finite());
    }
}
