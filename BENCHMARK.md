# Nosia Nano 7.1 — DGX Spark measurements

On 18 December 2026, the v7.1 engine completed all seven SparkModelBench
lanes on one NVIDIA DGX Spark GB10, Linux ARM64, CUDA 13.0, driver 580.196.07.
The **local** SparkIndex 2.1 score was **92.2/100**. The result has not
been submitted to the public leaderboard.

## Conditions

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

## Results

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

## Provenance

The distribution executable is rebuilt from the same Rust and CUDA engine
sources with local paths remapped. These measurements refer to the original
benchmark build. The release includes separate SHA-256 checksums.

| Artifact | SHA-256 |
|---|---|
| Original engine | `0f50539d0d80ea5747f7ca0f5210e183364ad1b0ea3144bfbeadec654c730713` |
| Original source archive | `a95c3763f8da13cc370aa7e8396ccd56f811c84683c0a729862ce497747ac68d` |
| Benchmark `result.json` | `529641833e1a56c0321468054a9eb06947dab199159695946c84993e072c903a` |
| Protocol | `93538adaee3c3f03f4031d0d6b176478f2ea9b410fe8c5a9b1b01fbd178bf4cc` |
