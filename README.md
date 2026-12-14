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
returns up to 100 generated tokens. The API formats the supplied prompt as a
TinyLlama user message and adds an assistant generation prefix. Empty prompts
receive HTTP 400; model or inference failures return an error response.

Set `YAIE_API_ADDR` to change the bind address, for example
`YAIE_API_ADDR=127.0.0.1:8080 cargo run --bin api`.

## NVIDIA CUDA on Windows with WSL 2

These steps are for running YAIE from Ubuntu under WSL 2 with an NVIDIA GPU.
CUDA requires a Windows NVIDIA driver and the Linux CUDA Toolkit; the driver
and toolkit are installed in different places.

### 1. Install the Windows NVIDIA driver

Install the latest NVIDIA driver for your GPU from
[NVIDIA's driver downloads](https://www.nvidia.com/drivers/), then restart
Windows. In PowerShell, update WSL if needed:

```powershell
wsl --update
wsl --status
```

Use a WSL 2 distribution. Do **not** install a Linux NVIDIA display driver in
WSL, and do not install packages such as `cuda-drivers` or `nvidia-open`.
WSL uses the Windows driver to provide GPU access.

### 2. Verify GPU access from WSL

Open the Ubuntu terminal and run:

```sh
nvidia-smi
```

The GPU should be listed. If it is not, check the Windows driver and WSL 2
setup before installing anything driver-related inside Ubuntu.

### 3. Install the CUDA Toolkit in Ubuntu

In Ubuntu, check which release you are running:

```sh
cat /etc/os-release
```

Follow NVIDIA's
[CUDA download instructions](https://developer.nvidia.com/cuda-downloads) for
Linux, x86_64, and your Ubuntu release. Use the repository setup commands
shown there.

Install the **toolkit**, not a Linux GPU driver. NVIDIA's
[CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
covers the WSL-specific requirements and troubleshooting. Verify the compiler
is available:

```sh
nvcc --version
```

If `nvcc` is not found, add the toolkit's `bin` directory to your shell's
`PATH`. For example, the CUDA 13.5 packages install a `/usr/local/cuda`
symlink:

```sh
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version
```

Add the `export` line to `~/.bashrc` to keep it for future terminal sessions.

### 4. Build YAIE with CUDA

After the project has its `cuda` Cargo feature enabled, build and run it from
the WSL Ubuntu terminal. Candle currently depends on `cudarc` 0.19.10, whose
CUDA bindings support toolkit versions through 13.4. For CUDA 13.5, set
`CUDARC_CUDA_VERSION=13040` to build against the 13.4 bindings. This lets the
build proceed, but using 13.4 bindings with a 13.5 toolkit is a compatibility
workaround; using a supported toolkit version avoids that caveat.

```sh
# CUDA 13.5 workaround
CUDARC_CUDA_VERSION=13040 cargo check --features cuda
CUDARC_CUDA_VERSION=13040 YAIE_DEVICE=cuda cargo run --bin yaie --release --features cuda
CUDARC_CUDA_VERSION=13040 YAIE_DEVICE=cuda cargo run --bin api --release --features cuda
```

For toolkit versions supported directly by `cudarc`, omit the
`CUDARC_CUDA_VERSION` prefix. Use `YAIE_DEVICE=cpu` to select the CPU.
`nvidia-smi` reporting a CUDA version shows the maximum CUDA level supported by
the driver; use `nvcc --version` to check the toolkit installed in Ubuntu.
