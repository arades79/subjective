use std::{
    borrow::Cow, collections::HashMap, error::Error, fs, io::Write, num::NonZeroUsize,
    ops::AddAssign, path::PathBuf, process::Command, time::Duration,
};

use itertools::Itertools;
use rand::seq::SliceRandom;
use reqwest::blocking::{Client, Response};
use serde_json::{self, json};

use descape::UnescapeExt;

struct Server {
    container_id: Option<String>,
}

impl Server {
    pub fn new() -> Self {
        Self { container_id: None }
    }
    pub fn start(&mut self, model: &str) -> Result<&mut Self, Box<dyn Error>> {
        // Stop an existing server first to prevent port conflict
        self.stop()?;

        let output = Command::new("ramalama")
            .args(["serve", "-d", "--port", "8080", &model])
            .output()?
            .stdout;

        let container_id = String::from_utf8(output)?;
        self.container_id = Some(container_id);
        Ok(self)
    }
    pub fn stop(&mut self) -> Result<(), Box<dyn Error>> {
        if let Some(id) = self.container_id.take() {
            Command::new("ramalama")
                .args(["stop", id.trim_ascii()])
                .output()?;
        }
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop().expect("Could not stop server!")
    }
}

fn unescaped(input: &impl AsRef<str>) -> Cow<'_, str> {
    input
        .as_ref()
        .to_unescaped()
        .unwrap_or(Cow::from(input.as_ref()))
}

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

    /// Temperature passed to model, higher will create more varied and less accurate results.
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
    const API_URL: &str = "http://127.0.0.1:8080/v1";
    let client = Client::new();
    let mut server = Server::new();

    print!("Collecting responses");
    std::io::stdout().flush()?;

    for model in args.model.iter() {
        server.start(model)?;

        // Wait for server to be ready
        let cutoff_time = std::time::Instant::now() + std::time::Duration::from_mins(1);
        loop {
            match client
                .get(format!("{API_URL}/health"))
                .send()
                .and_then(Response::error_for_status)
            {
                Ok(_) => break,
                Err(_) => {
                    if std::time::Instant::now() > cutoff_time {
                        panic!("Timed out waiting for server!")
                    } else {
                        std::thread::sleep(Duration::from_secs(1))
                    }
                }
            }
        }

        let mut prompt_responses = HashMap::new();
        for prompt in &prompts {
            let mut responses = Vec::new();
            for _ in 0..args.samples.get() {
                let request = json!({
                    "input": prompt,
                    "instructions": args.system_prompt,
                    "temperature": args.temperature,
                });
                let body: serde_json::Value = client
                    .post(format!("{API_URL}/responses"))
                    .json(&request)
                    .timeout(Duration::from_hours(1))
                    .send()?
                    .json()?;
                responses.push(body["output"][0]["content"][0]["text"].to_string());

                print!(".");
                std::io::stdout().flush()?;
            }
            prompt_responses.insert(prompt.to_owned(), responses);
        }
        model_responses.insert(model.to_owned(), prompt_responses);
        server.stop()?;
    }

    let mut scores: HashMap<String, HashMap<String, u32>> = prompts
        .iter()
        .map(|prompt| {
            (
                prompt.to_owned(),
                args.model
                    .iter()
                    .map(|model| (model.to_owned(), 0))
                    .collect(),
            )
        })
        .collect();

    let mut add_score = |prompt, model| -> Option<()> {
        Some(scores.get_mut(prompt)?.get_mut(model)?.add_assign(1))
    };

    let mut matchups: Vec<(&String, &String)> =
        model_responses.keys().tuple_combinations().collect();
    matchups.shuffle(&mut rand::rng());

    println!();

    for (model_a, model_b) in matchups {
        for prompt in &prompts {
            println!("Prompt:\n{prompt}");
            for (response_a, response_b) in model_responses[model_a][prompt]
                .iter()
                .map(unescaped)
                .zip(model_responses[model_b][prompt].iter().map(unescaped))
            {
                let flip = rand::random_bool(0.5);

                let (response_a, response_b) = if flip {
                    (
                        termimad::term_text(response_b.trim_matches('"')),
                        termimad::term_text(response_a.trim_matches('"')),
                    )
                } else {
                    (
                        termimad::term_text(response_a.trim_matches('"')),
                        termimad::term_text(response_b.trim_matches('"')),
                    )
                };
                enum Choice {
                    Neither,
                    A,
                    B,
                    Both,
                }
                println!("\nResponse A:\n{response_a}");
                println!("\nResponse B:\n{response_b}");
                let choice = termimad::ask!(termimad::get_default_skin(),"# Which response do you prefer?", ('n') {
                    ('a', "**A**") => {Choice::A}
                    ('b', "**B**") => {Choice::B}
                    ('n', "**N**either") => {Choice::Neither}
                    ('t', "**T**ie") => {Choice::Both}
                });
                match (choice, flip) {
                    (Choice::Neither, _) => (),
                    (Choice::A, true) | (Choice::B, false) => {
                        add_score(prompt, model_a);
                    }
                    (Choice::A, false) | (Choice::B, true) => {
                        add_score(prompt, model_b);
                    }
                    (Choice::Both, _) => {
                        add_score(prompt, model_a);
                        add_score(prompt, model_b);
                    }
                };
            }
        }
    }
    let mut total_scores: HashMap<String, u32> = HashMap::new();
    for (_prompt, model_scores) in &scores {
        for (model, score) in model_scores {
            total_scores
                .entry(model.clone())
                .or_default()
                .add_assign(score);
        }
    }
    let top_model = total_scores
        .iter()
        .max_by_key(|(_model, score)| *score)
        .unwrap()
        .0;
    termimad::print_inline(&format!("\n\nYour favorite model is:\n**{top_model}**",));
    let render_model_table = |score_map| {
        let mut totals_table = String::from("\n| --- | --- |\n| Model | Score |\n| :-: | :-: |\n");
        for (model, score) in score_map {
            totals_table.push_str(&format!("| {model} | {score} |\n"));
        }
        totals_table.push_str("| --- | --- |\n");
        totals_table
    };
    let print_details_table = || {
        for (prompt, score_map) in &scores {
            let table = render_model_table(score_map);
            let text = format!("\n\t# Prompt:\n**{prompt}**\n{table}");
            termimad::print_text(&text);
        }
    };
    loop {
        termimad::ask!(termimad::get_default_skin(), "\n\n", ('q') {
            ('q', "**Q**uit") => {break}
            ('t', "**T**otals") => {termimad::print_text(&render_model_table(&total_scores));}
            ('d', "**D**etails") => {print_details_table()}
        });
    }

    Ok(())
}
