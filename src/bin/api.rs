use std::{env, path::PathBuf};

use anyhow::Context;
use yaie::{
    api::{routes::router, state::AppState},
    loader::load_model,
    sampler::{Sampler, SamplingMode},
    scheduler::Scheduler,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model_path = match env::var_os("YAIE_MODEL_DIR") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env::var_os("HOME").ok_or_else(|| {
            anyhow::anyhow!("HOME is not set and YAIE_MODEL_DIR was not provided")
        })?)
        .join("models")
        .join("tinyllama"),
    };
    println!("Loading model in FP16 from {}", model_path.display());
    let loaded = load_model(&model_path)
        .with_context(|| format!("failed to load model from {}", model_path.display()))?;
    println!("Model loaded successfully.");
    let sampler = Sampler::new(SamplingMode::Greedy, 0)?;
    let state = AppState::new(Scheduler::new(loaded, Box::new(sampler)));

    let address = env::var("YAIE_API_ADDR").unwrap_or_else(|_| "127.0.0.1:3000".to_owned());
    let listener = tokio::net::TcpListener::bind(&address).await?;

    println!("YAIE inference API listening on http://{address}");
    axum::serve(listener, router(state)).await?;
    Ok(())
}
