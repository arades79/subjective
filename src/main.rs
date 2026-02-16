use std::{
    error::Error, num::NonZeroUsize, os::unix::process::CommandExt, path::PathBuf, process::Command,
};

use clap::Parser;

#[derive(Parser)]
struct Cli {
    /// The LLM models to compare e.g. ollama://tinyllama
    #[arg(num_args=2.., required=true)]
    models: Vec<String>,

    /// Prompts for each LLM to respond to
    #[arg(short, long)]
    prompts: Vec<String>,

    /// Files containing prompts (including optional context) for LLM to respond to
    #[arg(short, long)]
    files: Vec<PathBuf>,

    /// Number of responses per prompt to collect from each LLM. Cannot be 0.
    #[arg(short, long, default_value_t = NonZeroUsize::new(3).unwrap())]
    samples: NonZeroUsize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Cli::parse();

    for model in args.models {
        let mut server = Command::new(format!("ramalama serve {model}")).spawn()?;
        // do the communicating
        server.kill()?;
    }
    Ok(())
}
