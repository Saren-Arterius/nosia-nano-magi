# Nosia Nano releases

## 7.3.0 — Structured generation and prefix reuse

- Constrain JSON objects, supported JSON Schemas and strict tool arguments
  with a per-token CUDA mask. Force a function by name or require a tool.
  Automatic tool calls check the declared name and JSON object before success.
- Add `min_p`, repetition, frequency and presence penalties, `logit_bias`
  and generated log probabilities with up to 20 alternatives.
- Serve stateless `POST /v1/responses`, including named SSE events,
  reasoning, function calls, structured output and token usage.
- Reuse verified intermediate checkpoints after prompt edits. Preserve
  `cache_salt` separation, fresh prompt scoring and per-request sampling.
- See the [API examples](README.md#structured-output) and
  [roadmap through 8.0](ROADMAP.md).

### Upgrading from 7.2.2

Keep the same model, credentials, addresses and context profile. The new
grammar and validation crates are pinned in `Cargo.lock`. For offline
source builds, refresh the Cargo cache with `cargo fetch --locked` first.
Reinstall native builds with the same options. For Docker, build with
`docker compose build nano`, wait for active requests to finish and run
`docker compose up -d --no-build --wait --wait-timeout 240 nano`.

Review clients that send extra generation controls: unsupported options
can now return HTTP 400. Check the terminal status before using streamed
JSON or executing a tool. Dynamic controls can reduce speculative throughput.
Existing clients can omit the new options to keep the default decoding path.

## 7.2.2 — 2026-12-18

- Both completion endpoints and `batch` support CUDA `top_k` and `top_p`
  filtering. Set a positive temperature and use either filter or both.
  Nano limits the candidate count first, then applies the probability
  threshold to the remaining tokens. See [sampling options](README.md#temperature-and-seeds).
- Requests without filters keep the 7.2.1 sampling path. Temperature zero
  remains greedy. Invalid filter values now fail validation even at zero.
- See the [512K filtered sampling results](BENCHMARK.md#722--filtered-sampling)
  for one and two concurrent streams.

### Upgrading from 7.2.1

Keep the checkpoint, API key and profile. To reproduce the previous sampling
behavior, omit both filters or set `top_k: 0` and `top_p: 1`.

- **Docker:** use the 7.2.2 source tree with your existing `.env` and Compose
  file selection. Run `docker compose build nano`. Once requests finish, run
  `docker compose up -d --no-build --wait --wait-timeout 240 nano`.
  Allow about a minute for the model to reload on GB10.
- **Native:** stop the old server and rerun `./install.sh` with the same
  prefix and model directory. Use the ARM64 archive for 270K or build from
  source with `--long-context` for 512K. Source builds require the CUDA 13
  toolkit with CUB and cuRAND headers. Check `nosia-nano --version` before
  restarting the server.

## 7.2.1 — 2026-12-18

- Both completion endpoints and `batch` support CUDA temperature sampling
  from 0 to 2, with an optional signed integer `seed`. Zero and omitted
  temperatures keep greedy decoding. MTP verifies proposals against the
  sampled target, including when concurrent requests use different settings.
- Use `temperature: 0.7`, `top_p: 1` and thinking enabled for sparkDash
  DecodeBench. Leave `top_k` unset. Each request still produces one choice.
  See [temperature and seeds](README.md#temperature-and-seeds).
- See the [512K DecodeBench results](BENCHMARK.md#721--sparkdash-decodebench)
  for one and two concurrent streams.

### Upgrading from 7.2.0

Keep the existing checkpoint, API key and profile. For Docker, use the same
Compose files and `.env`. Run `docker compose build nano`, then
`docker compose up -d --no-build --wait --wait-timeout 240 nano` once
requests have finished. The service reloads the model during the upgrade.

For a native installation, stop the old server and rerun `./install.sh`
from the new distribution with the original options. Building from source
requires the CUDA 13 toolkit with cuRAND headers. The prebuilt archive is
for 270K; use `--long-context` from source for 512K.

## 7.2.0 — 2026-12-18

### Serving

- Run the Rust/CUDA FP4 + MTP engine on DGX Spark GB10 with Docker Compose.
  Compose defaults to 524,288 tokens and four sessions. Set `NANO_PROFILE=270k`
  for 270,336 tokens and up to eight sessions.
- Choose `--long-context` when installing from source to reserve two to four
  512K caches at startup. `NANO_SESSIONS` controls concurrency. The context
  budget includes the prompt, tools and output.
- Stream function calls over SSE, including incremental JSON arguments, stable
  call IDs and optional usage statistics. See the [OpenCode setup](README.md#tool-calls-and-opencode).
- Read Prometheus counters, gauges and latency histograms at `/metrics` and
  identify the engine at `/version`. The sparkDash integration test runs
  separately from the dashboard.

### Upgrading from 7.1

- The native binary archive retains the 270K profile and loopback port `18765`.
  Use the source archive for Docker or a native 512K build. Both profiles use
  the same checkpoint as 7.1. Weights and API keys are excluded from the archives.
- Compose publishes `127.0.0.1:8888` by default. Generate a key before starting
  it and configure clients to send `Authorization: Bearer <key>`. Native
  non-loopback binds also require `NANO_API_KEY_FILE`. With authentication
  enabled, only `GET /health` is public. HTTP headers and bodies must arrive
  within 30 seconds; generation can take longer.
- Stop the previous server and any relay on the selected port before starting
  Compose. See [installation and LAN access](README.md#docker-compose) and the
  [native and Docker measurements](BENCHMARK.md#720--native-and-docker).

## 7.1.0 — 2026-12-18

Native Linux AArch64 distribution for DGX Spark GB10 with FP4 prefill,
speculative decoding, prefix caching and up to eight concurrent sessions.
See the [original SparkIndex results](BENCHMARK.md#71--sparkindex-21).
