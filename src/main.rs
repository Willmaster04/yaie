use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant};

use candle_core::Tensor;
use candle_transformers::models::llama::LlamaEosToks;

use yaie::loader::load_model;

fn main() -> anyhow::Result<()> {
    let model_name = "tinyllama";
    let model_path = Path::new(&get_home_dir()).join("models").join(model_name);
    let loaded = load_model(&model_path)?;
    let model = loaded.model;
    let tokenizer = loaded.tokenizer;
    let mut cache = loaded.cache;
    let config = loaded.config;
    let device = loaded.device;

    let prompt = get_prompt();
    let encoding = tokenizer
        .encode(prompt.as_str(), true) // what does add special tokens do?
        .map_err(anyhow::Error::msg)?; // what is anyhow::Error::msg?

    let mut tokens = encoding.get_ids().to_vec(); // why do we get ids to vec
    if tokens.is_empty() {
        anyhow::bail!("The prompt produced no tokens");
    }
    if tokens.len() > config.max_position_embeddings {
        anyhow::bail!("The prompt is longer than the model's context length");
    }

    let prompt_length = tokens.len();
    let mut position = 0;

    let now = Instant::now();
    // inference loop
    for n in 0..100 {
        // could be clearer
        // context = whole thing if first otherwise most recent one
        let context = if n == 0 {
            tokens.as_slice()
        } else {
            &tokens[tokens.len() - 1..]
        };

        let context_length = context.len();
        let input = Tensor::new(context, &device)?.unsqueeze(0)?; // what is unsqueeze
        let logits = model.forward(&input, position, &mut cache)?; // what is logits

        let next_token = logits.argmax(1)?.squeeze(0)?.to_scalar::<u32>()?; // what is argmax
        let is_eos = match &config.eos_token_id {
            Some(LlamaEosToks::Single(eos)) => next_token == *eos, // why is multiple eos possible
            Some(LlamaEosToks::Multiple(eos_tokens)) => eos_tokens.contains(&next_token),
            None => false,
        };
        if is_eos {
            break;
        }

        // append next token to the prompt
        tokens.push(next_token);
        position += context_length;
        if position >= config.max_position_embeddings {
            break;
        }
    }
    
    // info metrics
    let elapsed = now.elapsed();
    let generated_tokens = tokens.len() - prompt_length;
    let tokens_per_sec = generated_tokens as f64 / elapsed.as_secs_f64();
    println!("-----");
    println!("Took {:.2?} to generate {generated_tokens} tokens ({tokens_per_sec:.2} tokens/sec)", elapsed);
    println!("-----");
    println!("OUTPUT:");

    // decode tokens back to text
    let output = tokenizer
        .decode(&tokens[prompt_length..], true)
        .map_err(anyhow::Error::msg)?;

    println!("{output}");
    Ok(())
}

fn get_prompt() -> String {
    println!("Please enter a prompt:");
    let mut prompt = String::new();
    match io::stdin().read_line(&mut prompt) {
        Ok(_) => prompt,
        Err(error) => panic!("Error: {error}"),
    }
}

fn get_home_dir() -> PathBuf {
    match env::home_dir() {
        Some(path) => path,
        None => panic!("Impossible to get your home dir!"),
    }
}
