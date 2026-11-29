# Stage 1 implementation plan

## Goal and agreed scope

Turn the existing demo API into a small Linux inference server that loads one
TinyLlama model, accepts a prompt, generates a response, and returns it to the
waiting client.

The plan follows these decisions:

- `POST /generate` accepts JSON `{"prompt":"..."}` and returns JSON
  `{"text":"..."}`.
- `YAIE_MODEL_DIR` selects the model directory. If unset, use
  `$HOME/models/tinyllama`.
- The scheduler is a bounded, FIFO, single-worker queue. It serializes inference
  requests; it does not batch them in Stage 1.
- Keep the existing CPU device and greedy decoding behavior, loading weights
  and allocating each request's KV cache in FP16 to reduce RAM use. Generate at
  most 100 new tokens, bounded further by the model context length.
- Load model weights once at server startup. Create a fresh KV cache for each
  prompt so one request cannot reuse another request's token history.
- Keep `/` and `/health` behavior unchanged. Do not stream responses.

Batching, sampling, model selection, streaming, GPU selection, and KV-cache
reuse/optimization remain out of scope. The request-local KV cache is only the
minimum lifecycle needed for correct independent requests.

## Current code to build on

- `src/loader.rs` already loads the Llama model, tokenizer, config, device, and
  currently also creates a cache.
- `src/main.rs` already contains a working interactive greedy-generation loop.
- `src/api/routes.rs` currently serves demo routes without shared application
  state.
- `src/api/state.rs`, `src/executor.rs`, and `src/scheduler.rs` are currently
  empty/placeholders.
- `src/bin/api.rs` binds the configured address and starts the demo router.

Preserve the current worktree changes in these files while applying this plan.
In particular, extract the generation logic from `src/main.rs` instead of
reimplementing it for the API.

## Proposed request contract

```http
POST /generate
Content-Type: application/json

{"prompt":"Explain what an inference engine does."}
```

Successful response:

```json
{"text":"...generated text..."}
```

An empty or whitespace-only prompt should return HTTP 400. Malformed JSON is
rejected by Axum's JSON extractor. Model, tokenization, or inference failures
should produce a non-success HTTP response and be logged; they must not be
returned as successful empty output. A disconnected client may cause the
response receiver to be dropped; the worker should still finish that already
queued request and continue serving later requests.

## Implementation sequence

### 1. Extract reusable inference into `src/executor.rs`

Move the current tokenization, autoregressive loop, EOS check, and detokenization
from `src/main.rs` into a function shared by both binaries:

```rust
pub fn generate_text(
    loaded: &LoadedModel,
    prompt: &str,
    max_new_tokens: usize,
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
        let next_token = logits.argmax(1)?.squeeze(0)?.to_scalar::<u32>()?;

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
```

The snippet assumes the corresponding Candle imports and that `LoadedModel`
exposes its model, tokenizer, config, device, and dtype. Remove the
persistent `cache` field from `LoadedModel` in `src/loader.rs`; the cache above
is deliberately constructed per request. Keep the loader responsible only for
loading reusable model assets.

Update `src/main.rs` to call `generate_text` after reading its prompt and print
the returned text and timing as it does today. This preserves the existing CLI
while giving the API the same generation implementation.

### 2. Add the FCFS worker in `src/scheduler.rs`

Use one bounded Tokio MPSC channel and one blocking worker. The worker owns the
loaded model and performs one complete inference before receiving the next
request. This avoids blocking an async runtime thread and keeps access to the
model/cache sequential.

```rust
const QUEUE_CAPACITY: usize = 32;
const MAX_NEW_TOKENS: usize = 100;

struct InferenceRequest {
    prompt: String,
    response: tokio::sync::oneshot::Sender<anyhow::Result<String>>,
}

#[derive(Clone)]
pub struct Scheduler {
    sender: tokio::sync::mpsc::Sender<InferenceRequest>,
}

impl Scheduler {
    pub fn new(loaded: LoadedModel) -> Self {
        let (sender, mut receiver) =
            tokio::sync::mpsc::channel::<InferenceRequest>(QUEUE_CAPACITY);

        tokio::task::spawn_blocking(move || {
            while let Some(request) = receiver.blocking_recv() {
                let result = generate_text(&loaded, &request.prompt, MAX_NEW_TOKENS);
                let _ = request.response.send(result);
            }
        });

        Self { sender }
    }

    pub async fn generate(&self, prompt: String) -> anyhow::Result<String> {
        let (response, receiver) = tokio::sync::oneshot::channel();
        self.sender
            .send(InferenceRequest { prompt, response })
            .await
            .map_err(|_| anyhow::anyhow!("inference worker is unavailable"))?;
        receiver
            .await
            .map_err(|_| anyhow::anyhow!("inference worker dropped the response"))?
    }
}
```

The bounded queue applies backpressure once 32 requests are waiting; it does
not drop requests. FCFS means channel-enqueue order for concurrent handlers,
not a claim about exact network arrival timestamps. Confirm `LoadedModel` is
`Send` for the worker task during compilation; resolve any Candle thread-safety
constraint based on compiler diagnostics rather than adding unsafe sharing.

### 3. Wire application state and routes

Add a cloneable state type in `src/api/state.rs` that contains the scheduler.
Change `router()` to accept that state and install it with Axum's `with_state`.
Add `POST /generate`; leave the existing root and health handlers unchanged.

Request/response data types can be small serde structs:

```rust
#[derive(serde::Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
}

#[derive(serde::Serialize)]
pub struct GenerateResponse {
    pub text: String,
}
```

The handler should validate the prompt, await the scheduler, and return the
response struct. Map invalid prompt input to 400 and scheduler/inference errors
to 500, logging internal errors server-side. Add `serde` with its `derive`
feature to `Cargo.toml` if the direct dependency is not already present; do
not rely on a transitive dependency for derives.

### 4. Load once and start the API

In `src/bin/api.rs`, resolve the model directory, load it before binding the
listener, create the scheduler and state, then serve the stateful router:

```rust
let model_path = match env::var_os("YAIE_MODEL_DIR") {
    Some(path) => PathBuf::from(path),
    None => PathBuf::from(
        env::var_os("HOME").ok_or("HOME is not set and YAIE_MODEL_DIR was not provided")?,
    )
    .join("models")
    .join("tinyllama"),
};
println!("Loading model in FP16 from {}", model_path.display());
let loaded = load_model(&model_path)?;
let scheduler = Scheduler::new(loaded);
let app = router(AppState::new(scheduler));
```

Retain `YAIE_API_ADDR` and the existing default `127.0.0.1:3000`. If model
loading fails, fail startup with the path/error rather than listening in a
nonfunctional state. Update `README.md` with the request/response example and
the `YAIE_MODEL_DIR` override.

## Files expected to change

- `Cargo.toml` and `Cargo.lock`: direct serde derive dependency, if needed.
- `src/loader.rs`: stop creating/storing a shared request cache.
- `src/executor.rs`: shared generation function.
- `src/main.rs`: use the shared executor without changing CLI behavior.
- `src/scheduler.rs`: bounded serial FCFS worker and request/reply API.
- `src/api/state.rs`, `src/api/mod.rs`, `src/api/routes.rs`: stateful route wiring.
- `src/bin/api.rs`: startup model configuration and initialization.
- `README.md`: document how to run real inference and call the endpoint.

## Verification and acceptance criteria

1. `cargo fmt --check` passes.
2. `cargo check --all-targets` passes, including the blocking worker's `Send`
   requirements.
3. Existing tests pass; add focused tests for empty-prompt rejection and API
   request/response/error behavior where the current project test structure
   permits it without requiring downloaded model weights.
4. With a valid TinyLlama model directory, `cargo run --bin api` loads the
   model once and starts at the configured address.
5. `curl -X POST http://127.0.0.1:3000/generate -H "Content-Type: application/json" -d "{\"prompt\":\"Hello\"}"`
   returns JSON containing generated text; `/` and `/health` still work.
6. Empty prompts receive 400; a missing/invalid model prevents startup; queued
   requests are processed one at a time in enqueue order; prompts do not share
   KV-cache state.

Do not treat a successful `cargo check` as proof that model inference works:
the final endpoint smoke test requires locally available model weights.
