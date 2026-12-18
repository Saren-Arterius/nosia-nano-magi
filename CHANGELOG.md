# Nosia Nano releases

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
