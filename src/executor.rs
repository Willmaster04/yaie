use candle_core::Tensor;
use candle_transformers::models::llama::{Cache, LlamaEosToks};

use crate::{loader::LoadedModel, sampler::TokenSampler};

pub fn generate_text(
    loaded: &LoadedModel,
    prompt: &str,
    max_new_tokens: usize,
    sampler: &mut dyn TokenSampler,
) -> anyhow::Result<String> {
    anyhow::ensure!(!prompt.trim().is_empty(), "prompt must not be empty");

    let encoding = loaded
        .tokenizer
        .encode(prompt, true)
        .map_err(anyhow::Error::msg)?;
    let mut tokens = encoding.get_ids().to_vec();
    anyhow::ensure!(!tokens.is_empty(), "the prompt produced no tokens");
    anyhow::ensure!(
        tokens.len() <= loaded.config.max_position_embeddings,
        "the prompt is longer than the model's context length"
    );

    let prompt_length = tokens.len();
    let steps = max_new_tokens.min(
        loaded
            .config
            .max_position_embeddings
            .saturating_sub(prompt_length),
    );
    let mut cache = Cache::new(true, loaded.dtype, &loaded.config, &loaded.device)?;
    let mut position = 0;

    for _ in 0..steps {
        let context = if position == 0 {
            tokens.as_slice()
        } else {
            &tokens[tokens.len() - 1..]
        };

        let context_length = context.len();
        let input = Tensor::new(context, &loaded.device)?.unsqueeze(0)?;
        let logits = loaded.model.forward(&input, position, &mut cache)?;
        let next_token = sampler.sample(&logits.squeeze(0)?)?;

        let is_eos = match &loaded.config.eos_token_id {
            Some(LlamaEosToks::Single(eos)) => next_token == *eos,
            Some(LlamaEosToks::Multiple(eos_tokens)) => eos_tokens.contains(&next_token),
            None => false,
        };
        if is_eos {
            break;
        }

        tokens.push(next_token);
        position += context_length;
    }

    loaded
        .tokenizer
        .decode(&tokens[prompt_length..], true)
        .map_err(anyhow::Error::msg)
}
