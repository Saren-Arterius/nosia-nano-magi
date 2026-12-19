# BF16 rescoring on GB10

Build `cuda/test_head_projection.cu` like `cuda/test_head.cu` in `check.sh`
for both profiles. Run memcheck, initcheck and synccheck without the timing
flag. Set `NANO_BENCH_HEAD_PROJECTION=1` for the measured run and use
`python3 tests/head_projection.py --log FILE` on each stdout.

Each graph rotates through four lists of 4,096 candidates. Check the entire
logit buffer, guards, minimum-token handling, ties, NaN, infinity and prior
errors. The three timed patterns target 0%, 50% and 100% candidate overlap.
Mode 1 shares input loads across two tokens, modes 2 and 3 also reduce
partial winners with different unrolling, mode 4 shares matching weight
rows, and mode 5 reduces groups of four tokens per warp. The final reduction
uses 256 `sampling::Candidate` entries per row.

Across both builds, two series of six rotations and all overlap patterns
(3,456 timings), the best common modes at widths 1–5 were 5, 2, 2, 2, 2.
Minimum time saved was 8.37%, 5.76%, 4.35%, 3.79% and 3.21%. Keep the
reference at widths 6–8. These numbers cover rescoring and final choice
only. Verify engine outputs and measure service throughput separately.
