use flux_core::io::safetensors;
use flux_core::{FluxError, Result};
use flux_lm::{Gpt, Gpt2, Sampling};
use rand::{rngs::StdRng, SeedableRng};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct Args {
    /// A model made by `flux train`, or a folder holding GPT-2
    model: PathBuf,
    /// Text to continue
    #[arg(short, long, default_value = "\n")]
    prompt: String,
    /// Characters (or GPT-2 tokens) to write
    #[arg(short, long, default_value_t = 500)]
    length: usize,
    /// 0 plays it safe, 1 takes risks
    #[arg(short, long, default_value_t = 0.8)]
    temperature: f32,
    /// Only choose among this many of the most likely next tokens (0 for all)
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Set this to get the same text every time
    #[arg(long)]
    seed: Option<u64>,
}

fn is_flux_model(path: &Path) -> Result<bool> {
    Ok(path.is_file()
        && safetensors::read_metadata(path)?
            .get("format")
            .map(String::as_str)
            == Some("flux-lm"))
}

pub fn run(args: Args) -> Result<()> {
    if !args.model.exists() {
        return Err(FluxError::Io(format!(
            "{} does not exist",
            args.model.display()
        )));
    }
    let mut rng = match args.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };
    let sampling = Sampling {
        temperature: args.temperature,
        top_k: args.top_k,
    };
    let flush = || {
        let _ = std::io::stdout().flush();
    };

    if is_flux_model(&args.model)? {
        let gpt = Gpt::load(&args.model)?;
        // Catch a bad prompt before printing any of it.
        gpt.vocab.encode(&args.prompt)?;
        print!("{}", args.prompt);
        gpt.generate(&args.prompt, args.length, sampling, &mut rng, |c| {
            print!("{c}");
            flush();
        })?;
    } else {
        let folder = if args.model.is_dir() {
            args.model.as_path()
        } else {
            args.model.parent().unwrap_or(Path::new("."))
        };
        let gpt2 = Gpt2::load(folder)?;
        let prompt = gpt2.tokenizer.encode(&args.prompt);
        print!("{}", args.prompt);
        // A character can be split across two tokens, so print only whole ones.
        let mut pending: Vec<u8> = vec![];
        let mut failed = Ok(());
        gpt2.model
            .generate(&prompt, args.length, sampling, &mut rng, |id| {
                match gpt2.tokenizer.decode_bytes(&[id]) {
                    Ok(bytes) => pending.extend(bytes),
                    Err(e) => failed = Err(e),
                }
                let whole = match std::str::from_utf8(&pending) {
                    Ok(_) => pending.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => pending.len(),
                };
                print!("{}", String::from_utf8_lossy(&pending[..whole]));
                pending.drain(..whole);
                flush();
            })?;
        failed?;
        print!("{}", String::from_utf8_lossy(&pending));
    }
    println!();
    Ok(())
}
