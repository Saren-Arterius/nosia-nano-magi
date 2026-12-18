# Nosia Nano — DGX Spark measurements

## 7.4 candidate — qualification protocol

Use the same `tests/performance.py` from this checkout for both servers.
Point `NANO_BASE_URL` and `NANO_API_KEY_FILE` at an isolated server. Supply
the precise build and checkpoint identifiers as documented by `--help`.
The reference must identify itself as Nosia Nano 7.3.0. With the candidate,
enable only the indicated option. For example, use `NANO_CONSTRAINED_MTP=1`
on the server with `--variant pairs` on the client:

```sh
python3 tests/performance.py --commit "$BASE_SHA" --label 7.3 --output ref.json
python3 tests/performance.py --commit "$TEST_SHA" --label 7.4 --variant pairs --output pairs.json
python3 tests/performance.py --compare ref.json pairs.json --variant pairs --target schema
```

Every run includes one warmup and two series of five rounds. Each round
includes cold 4K and 32K prompts, ordinary decode, code, prose and a strict
schema. Reports record the observed switches, committed prompt and answer
hashes, scheduler timings, cold token counts and MTP counters. The comparison
requires identical outputs and counts, at least 3% median throughput gain on
each target and at most 2% regression elsewhere in each series. Exit 1 means
the timings are inconclusive; exit 2 means invalid evidence. Raw token ID
comparisons on the actual checkpoint remain a separate release requirement.

An initial CPU microbenchmark on the GB10 with the real Tekken vocabulary
(31 trials) measured 278.0 µs for cold compilation and 5.1 µs on a cache hit.
At four clients, mask preparation took 298.9 µs serially and 424.4 µs with
thread startup included. These timings cover only the CPU components. All
experimental optimizations remain disabled by default.

## 7.2.2 — Filtered sampling

On 18 December 2026, the Docker 512K × 4 service ran on one DGX Spark GB10
with FP4 and MTP. Both tests used authenticated streaming chat completions
over loopback, Prose prompts, `temperature: 0.7`, `top_k: 40`, thinking
enabled and no fixed seed. Each test started with a 32-token warmup, then
generated 400 tokens per stream with EOS masked.

| `top_p` | Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 68.50 | 68.50 | 33.82 | 166 / 300 |
| 1 | 2 | 98.67 | 49.93 | 227.24 | 302 / 494 |
| 0.9 | 1 | 67.18 | 67.18 | 35.18 | 167 / 319 |
| 0.9 | 2 | 96.98 | 49.32 | 32.02 | 305 / 492 |

The first test called [sparkDash DecodeBench](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
with `topK: 40`. That collector fixes `top_p` at `1`. The second test used
the same prompt selector and streaming client directly to send `top_p: 0.9`.
All six streams completed with reasoning. Each row represents one run.
Prompt cache reuse and sampled tokens can affect timings, so the differences
between rows do not isolate the cost of filtering.

Decode rates exclude the first token of each stream. Aggregate throughput
uses the time from the earliest first token to the latest last token.
MTP counts come from the change in Prometheus counters during each run.

## 7.2.1 — sparkDash DecodeBench

On 18 December 2026, the [sparkDash DecodeBench collector](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js)
ran against the Docker 512K × 4 service on one DGX Spark GB10. The client
used authenticated streaming chat completions over loopback, Prose prompts,
`temperature: 0.7`, `top_p: 1` and thinking enabled. No seed was specified.
After a 32-token warmup, each stream generated 400 tokens with EOS masked.

| Concurrent streams | Aggregate tokens/s | Mean tokens/s per stream | Mean time to first token (ms) | MTP accepted / proposed |
|---:|---:|---:|---:|---:|
| 1 | 69.92 | 69.92 | 33.94 | 167 / 291 |
| 2 | 96.97 | 48.49 | 229.20 | 288 / 508 |

All three streams completed and included reasoning. Per-stream decode rate
uses 399 tokens divided by the time from the first to the last token.
Aggregate rate uses the earliest first token and the latest last token.
MTP counts are differences between Prometheus scrapes around each run.
This is one run at each concurrency. Sampling and cache reuse can affect
timings. The 7.2.0 comparison below measures end-to-end throughput using
a different workload.

## 7.2.0 — Native and Docker

On 18 December 2026, `tests/serve_bench.py` compared the native server and
the Docker Compose service on one NVIDIA DGX Spark GB10. Both used the same
checkpoint, FP4 + MTP, CUDA 13.0, cuBLAS 13.1.0.3 and driver 580.196.07.
The client used authenticated HTTP on loopback with streamed completions.

Each run warmed up the loaded engine, then measured five pairs of requests
with 4,096 input tokens and 96 output tokens. Each pair used a fresh cache
salt followed by an exact replay. The table shows median time to first
nonempty text and end-to-end throughput (96 divided by median elapsed
seconds through `[DONE]`). Cold means no prefix reuse. Model load time is
excluded.

| Profile | Server | Cold first text (ms) | Cached first text (ms) | Cold tokens/s | Cached tokens/s |
|---|---|---:|---:|---:|---:|
| 270K × 8 | Native | 794.46 | 1.52 | 43.38 | 69.13 |
| 270K × 8 | Docker | 808.34 | 1.91 | 43.08 | 68.94 |
| 512K × 4 | Native | 774.91 | 1.33 | 43.90 | 69.07 |
| 512K × 4 | Docker | 778.03 | 1.57 | 43.73 | 69.07 |

All four runs returned the same completion text (SHA-256
`cfbb9c3816afb335db45440c9af829e89cdef947fa802ea46526d13c301e0715`).
The session counts describe the server configuration. The timing test used
one client and one prompt. These measurements do not establish throughput
under concurrent load or a SparkIndex score for 7.2.0.

In a separate OpenCode 2.6.4 test, the 512K container processed 506,195
input tokens, called `read`, reused 505,856 tokens on the next turn and
returned both the reference at the start of the prompt and the file contents.
The complete tool round trip took 223.6 seconds.

## 7.1 — SparkIndex 2.1

On 18 December 2026, the v7.1 engine completed all seven SparkModelBench
lanes on one NVIDIA DGX Spark GB10, Linux ARM64, CUDA 13.0, driver 580.196.07.
The **local** SparkIndex 2.1 score was **92.2/100**. The result has not
been submitted to the public leaderboard.

### Conditions

- [SparkModelBench](https://github.com/enntity/sparkmodelbench/tree/a569d6d688ce470ed3c6ad17887805106a00448b),
  protocol v2, `sparkmodelbench-v1`, low effort, all default lengths and trials.
- Model `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision
  `9cd610c3f4de49ebdaed5ca745acee74757713d6`, checkpoint Tekken tokenizer.
- FP4 mode: NVFP4 dense and MXFP4 expert prefill, FP32 recurrent state,
  INT4 dense decode with Q8 activations, BF16 candidate rescoring, full
  BF16 first-token and prompt-logprob projections, FP8 K/V stored as BF16.
  Exact top-2048 DSA, ten routed experts, adaptive MTP, eight sessions.
- The local scoring run added four receipts under one package to 167
  published receipts. Both leaderboard selection passes were retained.
  Speed baselines depend on the comparison set. This model family had no
  reference NLL in that leaderboard, so fidelity earned partial credit.

| Pillar | Score |
|---|---:|
| Quality | 21.7 / 25 |
| Fidelity and retrieval | 15.6 / 20 |
| Staggered C4 | 20.0 / 20 |
| Prefill and replay | 14.9 / 15 |
| Decode | 12.0 / 12 |
| Concurrency | 8.0 / 8 |

### Results

- Median decode: 84.42 tokens/s code, 80.75 prose, 111.66 structured;
  geometric mean 91.31. All 15 generation checks passed.
- Aggregate throughput at 1/2/4/8 clients: 74.68/98.92/130.69/171.55 tokens/s.
  Staggered C4: 26.22 s median wall time, 0.85 s maximum visible gap.
- Cold prefill at 8K/32K/64K/128K/256K: 5,285/4,962/4,527/3,934/3,134
  tokens/s. All 15 full-prefix replays were cache hits.
- 24/24 long-context retrievals, 12/12 conversations finished and 10/12
  quality tasks passed. `statement-redact` and `payment-recovery` failed.
- Prompt NLL: 1.499594 short and 0.675491 long, 52,384 scored tokens, no
  non-finite values. On a separate 512-position decode check, mean NLL rose
  by 0.002531 nat/token versus the Q8 baseline. The BF16 argmax was recovered
  on all 512 positions. This finite check does not guarantee exact decoding.

### Provenance

The 7.1.0 distribution executable was rebuilt from the same Rust and CUDA engine
sources with local paths remapped. These measurements refer to the original
benchmark build. The release includes separate SHA-256 checksums.

| Artifact | SHA-256 |
|---|---|
| Original engine | `0f50539d0d80ea5747f7ca0f5210e183364ad1b0ea3144bfbeadec654c730713` |
| Original source archive | `a95c3763f8da13cc370aa7e8396ccd56f811c84683c0a729862ce497747ac68d` |
| Benchmark `result.json` | `529641833e1a56c0321468054a9eb06947dab199159695946c84993e072c903a` |
| Protocol | `93538adaee3c3f03f4031d0d6b176478f2ea9b410fe8c5a9b1b01fbd178bf4cc` |
