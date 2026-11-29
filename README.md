Yet Another Inference Engine
-- pronounced yay

A rust based inference engine

Tokenizer 
↓
Scheduler ⇄ KV Cache Manager
    ↓
Model Executor
    ↓
Sampler
    ↓
Detokenizer / stop checks → Stream to client
    ↑___________________|
(unfinished sequences loop back)

## API

Run the API server with:

```sh
cargo run --bin api
```

The server loads TinyLlama from `$HOME/models/tinyllama` before it starts.
Set `YAIE_MODEL_DIR` to use a different model directory. The directory must
contain `config.json`, `tokenizer.json`, and one or more `.safetensors` weight
files. Weights are loaded as FP16 to reduce RAM use on CPU; this uses less
memory than loading the full-precision weights, at some cost in numerical
precision.

By default, the server listens on `http://127.0.0.1:3000`. Check the endpoints:

```sh
curl http://127.0.0.1:3000/
curl http://127.0.0.1:3000/health
```

Generate a response with a JSON prompt:

```sh
curl -X POST http://127.0.0.1:3000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain what an inference engine does."}'
```

In PowerShell, use `Invoke-RestMethod` to serialize the request body as JSON:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:3000/generate" -Method Post -ContentType "application/json" -Body (@{ prompt = "Explain what an inference engine does." } | ConvertTo-Json -Compress)
```

The response is JSON with a `text` field. Inference uses greedy decoding and
returns up to 100 generated tokens. Empty prompts receive HTTP 400; model or
inference failures return an error response.

Set `YAIE_API_ADDR` to change the bind address, for example
`YAIE_API_ADDR=127.0.0.1:8080 cargo run --bin api`.