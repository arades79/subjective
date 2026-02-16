use std::{
    collections::HashMap, error::Error, fs, num::NonZeroUsize, path::PathBuf, process::Command,
    time::Duration,
};

use reqwest::blocking::Client;
use serde_json;

use clap::Parser;

#[derive(Parser)]
struct Cli {
    /// The LLM models to compare e.g. ollama://tinyllama - must specify at least 2.
    #[arg(num_args=2.., required=true)]
    model: Vec<String>,

    /// Prompt for each LLM to respond to, can be multiple.
    #[arg(short, long)]
    prompt: Vec<String>,

    /// Files containing prompts (including optional context) for LLM to respond to, can be multiple.
    #[arg(short, long)]
    file: Vec<PathBuf>,

    #[arg(short, long)]
    temperature: Option<f32>,

    #[arg(long)]
    system_prompt: Option<String>,

    /// Number of responses per prompt to collect from each LLM. Cannot be 0.
    #[arg(short, long, default_value_t = NonZeroUsize::new(3).unwrap())]
    samples: NonZeroUsize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Cli::parse();

    let mut prompts = args.prompt;
    prompts.reserve(args.file.len());
    for path in args.file {
        prompts.push(fs::read_to_string(path)?);
    }

    let mut model_responses: HashMap<String, HashMap<String, Vec<String>>> = HashMap::new();
    let client = Client::new();

    for model in args.model {
        const API_URL: &str = "http://127.0.0.1:8080/v1";
        let mut server = Command::new(format!("ramalama serve {model} --port 8080")).spawn()?;

        // Give the server a moment to start
        std::thread::sleep(std::time::Duration::from_secs(5));

        let mut prompt_responses = HashMap::new();
        for prompt in &prompts {
            let mut responses = Vec::new();
            for _ in 0..args.samples.get() {
                let response = client
                    .post(format!("{}/responses", API_URL))
                    .json(&serde_json::json!({
                        "input": prompt,
                    }))
                    .send()?;

                let body: serde_json::Value = response.json()?;

                responses.push(body["output"]["content"]["text"].to_string());
            }
            prompt_responses.insert(prompt.clone(), responses);
        }
        model_responses.insert(model, prompt_responses);

        server.kill()?;
    }

    dbg!(model_responses);

    Ok(())
}
