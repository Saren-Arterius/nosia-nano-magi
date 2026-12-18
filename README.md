# Nosia Nano 7.1.0

Run [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on one **NVIDIA DGX Spark GB10**. The Rust/CUDA engine serves a loopback
OpenAI-compatible API and a CLI. It supports streaming, tool calls, up to
eight active sessions and a context limit of 270,336 tokens including output.
Installation and inference need no Python, PyTorch, Docker or vLLM.

## Quick start

Extract `nosia-nano-7.1.0-linux-aarch64.tar.gz` and open its directory.
The same commands work in the source archive or a Git checkout.

```bash
./install.sh
~/.local/bin/nosia-nano serve
```

The installer checks the GPU and libraries, verifies the executable or
compiles it, then checks the model files against [model.sha256](model.sha256).
It uses an existing Hugging Face snapshot if available. Otherwise it asks
before downloading **63.3 GB**. Read the [model license](MODEL-LICENSE.md)
before accepting. Re-run the installer to resume an interrupted transfer.
Checking the weights reads the entire checkpoint once.

No `sudo`, shell profile edits or automatic service startup. The first
server load takes about one minute on the tested system. The server runs
in the foreground; stop it with Ctrl+C. It binds to `127.0.0.1:18765`
without authentication. Keep it private.

Try a request from another terminal:

```bash
curl -fsS http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role":"user","content":"What is a GPU? Answer in one sentence."}],
    "temperature": 0, "max_tokens": 128,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Requirements

| Installation | Required software |
|---|---|
| Both | Linux AArch64, GB10 (SM121, 128 GB unified memory), NVIDIA driver supporting CUDA 13, `nvidia-smi`, CUDA 13 runtime, cuBLAS and cuBLASLt 13, Bash, GNU coreutils, `flock`, `ldd`. Use `curl` for downloads. |
| Binary archive | glibc 2.38+ and libstdc++. No compiler required. |
| Source or Git | CUDA Toolkit 13 with `nvcc`, compatible `g++`, Rust 1.88+ with Cargo, access to crates.io or pre-cached crates. |

Tested with CUDA 13.0, driver 580.196.07, glibc 2.39 and Rust 1.100.
Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. Leave at least
65 GB free for a new model download. Stop other large GPU workloads before
loading the model. The context limit applies per request; available memory
limits how many long conversations can run together.

## Installation options

```bash
./install.sh --help
./install.sh --download                         # noninteractive opt-in
./install.sh --offline --model-dir /data/nano   # local checkpoint only
./install.sh --prefix "$HOME/apps/nano"          # custom destination
./install.sh --uninstall                         # keep the model
```

The default prefix is `~/.local`. Use the same `--prefix` when uninstalling.
The command is in `bin/` and its files are in `lib/nosia-nano/` under the
prefix. Keep or re-extract the installer for removal. To invoke `nosia-nano`
without a path, include the prefix's `bin` directory in `PATH`.

The checkpoint revision is
[`9cd610c3f4de49ebdaed5ca745acee74757713d6`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
`--model-dir` or `MODEL_DIR` selects a directory with the seven files in the
manifest. Otherwise the installer checks `HF_HUB_CACHE`, or `HF_HOME/hub`
(normally `~/.cache/huggingface/hub`), then its own cache under
`${XDG_CACHE_HOME:-$HOME/.cache}/nosia-nano/<revision>`. Downloaded files
are kept in that separate cache. Keep the chosen model directory in place.
For offline source installation, run `cargo fetch --locked` while connected
on the build machine first. If you have the release checksums, verify the
archives with `sha256sum -c SHA256SUMS` before extraction.

## CLI and API

```bash
nosia-nano --version
nosia-nano inspect
nosia-nano encode 'Bonjour'
nosia-nano generate 'Explain prefix caching in two sentences.' 512
printf '%s\n' '{"prompt":"Write a haiku about rain.","max_tokens":512}' | nosia-nano batch
nosia-nano serve 18765
```

`generate` loads the model for one prompt. `batch` keeps it loaded and reads
one JSON request per line with `prompt` or `ids` and `max_tokens`. The
launcher defaults to `NANO_MODE=fp4`. The output limit includes reasoning
tokens. Increase it if generation ends during reasoning.

The HTTP server exposes `GET /v1/models`, `POST /tokenize`,
`POST /v1/completions` and `POST /v1/chat/completions`. It implements a
subset of the OpenAI API: use greedy decoding (`temperature: 0`, `n: 1`).
Pass `stream: true` for SSE. Use distinct `cache_salt` values to isolate
prefix reuse. Port 8888 is excluded.

## Development

From the source distribution:

```bash
cargo build --release --locked
bash tests/install.sh                       # isolated fixtures; no model required
./check.sh                                  # Rust and CUDA checks on a GB10
python3 test_sessions.py                    # against a fresh server on port 18765
```

Python 3 is used by the developer checks. Set `MODEL_DIR` for `check.sh`
if your checkpoint is outside the standard cache. To run the full-model
tests, stop the server, export `NANO_TEST_DIR` pointing to the checkpoint
and run `cargo test --release --locked gpu_tests:: -- --ignored --test-threads=1`.
Maintainers can run `./scripts/package.sh` from a clean Git checkout with
Rust documentation, GNU tar, gzip and binutils installed. It creates both
archives and a checksum list in `dist/`.

## Performance and licensing

The original v7.1 build scored **92.2/100** in a local SparkIndex 2.1
reconstruction. See [measurements and limitations](BENCHMARK.md).

The engine is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE)
and [dependency licenses](THIRD_PARTY_NOTICES.md). NVIDIA software is
provided separately. Model weights are excluded and subject to the
[Mistral 5 Ecosystem Open-Weight License](MODEL-LICENSE.md), including
separate commercial licensing requirements for certain uses and businesses.
