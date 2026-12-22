mod commands;

use clap::{Parser, Subcommand};
use std::process::ExitCode;

/// Train and run small language models with the Flux engine.
#[derive(Parser)]
#[command(name = "flux", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Teach a new model to write like a text file
    Train(commands::train::Args),
    /// Write text with a trained model
    Generate(commands::generate::Args),
    /// Measure how fast Flux runs on this computer
    Bench,
}

fn main() -> ExitCode {
    let result = match Cli::parse().cmd {
        Command::Train(args) => commands::train::run(args),
        Command::Generate(args) => commands::generate::run(args),
        Command::Bench => commands::bench::run(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
