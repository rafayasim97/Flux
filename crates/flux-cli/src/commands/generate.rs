use flux_core::Result;
use flux_lm::Gpt;
use rand::{rngs::StdRng, SeedableRng};
use std::io::Write;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    /// Model file made by `flux train`
    model: PathBuf,
    /// Text to continue
    #[arg(short, long, default_value = "\n")]
    prompt: String,
    /// Characters to write
    #[arg(short, long, default_value_t = 500)]
    length: usize,
    /// 0 plays it safe, 1 takes risks
    #[arg(short, long, default_value_t = 0.8)]
    temperature: f32,
    /// Set this to get the same text every time
    #[arg(long)]
    seed: Option<u64>,
}

pub fn run(args: Args) -> Result<()> {
    let gpt = Gpt::load(&args.model)?;
    let mut rng = match args.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };
    // Catch a bad prompt before printing any of it.
    gpt.vocab.encode(&args.prompt)?;
    print!("{}", args.prompt);
    gpt.generate(&args.prompt, args.length, args.temperature, &mut rng, |c| {
        print!("{c}");
        let _ = std::io::stdout().flush();
    })?;
    println!();
    Ok(())
}
