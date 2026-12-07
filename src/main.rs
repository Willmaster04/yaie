use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use yaie::executor::generate_text;
use yaie::loader::load_model;
use yaie::sampler::{Sampler, SamplingMode};

fn main() -> anyhow::Result<()> {
    let model_path = Path::new(&get_home_dir()).join("models").join("tinyllama");
    let loaded = load_model(&model_path)?;

    let prompt = get_prompt()?;
    let now = Instant::now();
    let mut sampler = Sampler::new(SamplingMode::TopKThenTopP { k: (5), p: (0.2), temperature: (0.3) }, 0)?;
    let output = generate_text(&loaded, &prompt, 100, &mut sampler)?;
    let elapsed = now.elapsed();
    println!("-----");
    println!("Took {:.2?} to generate the response", elapsed);
    println!("-----");
    println!("OUTPUT:");
    println!("{output}");
    Ok(())
}

fn get_prompt() -> anyhow::Result<String> {
    println!("Please enter a prompt:");
    let mut prompt = String::new();
    io::stdin().read_line(&mut prompt)?;
    Ok(prompt)
}

fn get_home_dir() -> PathBuf {
    match std::env::home_dir() {
        Some(path) => path,
        None => panic!("Impossible to get your home dir!"),
    }
}
