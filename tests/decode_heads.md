# Decode attention on GB10

Compile `cuda/test_decode_heads.cu` with the flags for `test_decode_attention`
in `check.sh`, then with `-DNANO_LONG_CONTEXT`. Run both binaries under
memcheck, initcheck and synccheck without the timing variable. With
`NANO_BENCH_HEADS=1`, redirect stdout to a new file per profile and run
`python3 tests/decode_heads.py --log FILE`. Keep the original logs.

The test replays captured graphs with device-side positions and with
independent lane metadata. It checks every score, including unwritten
padding, and all 4,096 output channels against `decode_attention`. Inputs
include uneven lengths and the dense to sparse transition. Timings use a
shared synthetic cache, contiguous positions for widths 1–3 and lane
metadata for widths 4–8. They exclude DSA selection, cache writes and
the projections before and after attention.

Mode 0 uses the existing scorer and mixer. Modes 1–4 limit the grid to
128, 256, 512 and 1,024 keys and reuse each query across successive keys.
Modes 5–7 also change the number of heads per warp or unroll more value
loads. Modes 8 and 9 assign two or four blocks per head. The softmax
sum keeps its 256-thread reduction and every channel accumulates values
in the original order.

Ten rotating trials per width, length and mode produced 12,800 timings on
the two profiles. Each decision maximizes the minimum time saving across
both profiles, both series of five trials and all lengths of that graph.

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense mode | 8 | 6 | 1 | 1 | 1 | 1 | 1 | 1 |
| Minimum saved (%) | 13.50 | 15.43 | 19.99 | 24.15 | 27.58 | 29.60 | 29.87 | 31.68 |
| Mixed mode | 7 | 7 | 7 | 7 | 7 | 1 | 2 | 1 |
| Minimum saved (%) | 17.72 | 19.64 | 21.95 | 19.30 | 19.54 | 19.18 | 18.29 | 18.46 |

These are component timings. Check token IDs, the target logits and MTP
counters with weights, and measure HTTP throughput separately.
