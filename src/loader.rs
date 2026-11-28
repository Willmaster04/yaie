use std::{fs, io, path::Path};

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig};

pub struct LoadedModel {
    pub model: Llama,
    pub tokenizer: tokenizers::Tokenizer,
    pub cache: Cache,
    pub config: Config,
    pub device: Device,
}

// ideally we can run on gpu
pub fn get_device() -> Device {
    Device::Cpu
}

pub fn load_model(model_path: &Path) -> anyhow::Result<LoadedModel> {
    let device = get_device();
    let config_file = fs::File::open(model_path.join("config.json"))?;
    let llama_config: LlamaConfig = serde_json::from_reader(config_file)?;
    let config = llama_config.into_config(false);

    let tokenizer = tokenizers::Tokenizer::from_file(model_path.join("tokenizer.json"))
        .map_err(anyhow::Error::msg)?;
    let mut weight_paths = fs::read_dir(model_path)?
        .map(|entry| entry.map(|entry| entry.path())) // what is map and ||
        .collect::<io::Result<Vec<_>>>()?;
    weight_paths.retain(|path| { // what is retain
        path.extension()
            .is_some_and(|extension| extension == "safetensors")
    });
    weight_paths.sort();
    if weight_paths.is_empty() {
        anyhow::bail!( // what is bail
            "No .safetensors model weights found in {}",
            model_path.display()
        );
    }

    let var_builder =
        unsafe { VarBuilder::from_mmaped_safetensors(&weight_paths, DType::F32, &device)? }; // what is mmaped tensor
    let model = Llama::load(var_builder, &config)?;
    let cache = Cache::new(true, DType::F32, &config, &device)?;

    Ok(LoadedModel {
        model,
        tokenizer,
        cache,
        config,
        device,
    })
}