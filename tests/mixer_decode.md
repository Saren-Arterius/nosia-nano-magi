# Mixer projections on GB10

Build `cuda/test_mixer_decode.cu` using the standalone CUDA flags in `check.sh`,
once per context profile. Run memcheck, initcheck and synccheck, then set
`NANO_BENCH_MIXER_DECODE=1` for timing. Reconcile each log using
`python3 tests/mixer_decode.py --log FILE`.

The reference uses two BF16 and four INT4 projections, with three independent
convolutions. Mode 1 combines the BF16 projections and groups convolutions;
mode 2 groups only INT4. Modes 3 and 4 do both with four and eight warps
respectively per INT4 block. The test compares all outputs and the entire
history, including intermediate snapshots and unused storage, bit for bit
after a graph replay. Span 0 uses one sequence, span 1 independent sessions,
and span 2 pairs consecutive steps per session.

GB10, CUDA 13: 20 layouts per profile, four layers per graph and two series
of five rotations, 2,000 timings total. Maximizing the lowest median time
saving across layouts, series and both builds selected modes 3, 4, 4, 4, 4,
4, 3, 4 for batches 1–8 respectively. Minimum savings were 5.68%, 4.88%,
5.36%, 6.10%, 6.16%, 6.07%, 7.89% and 8.62%. This measures the projection
and convolution sequence only; verify the full model separately.
