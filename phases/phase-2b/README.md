# Phase 2b: corrected spectral-gate comparisons

[Overview](../../README.md) · [Previous: Phase 2](../phase-2/) · [Next: Phase 3](../phase-3/)

## Why repeat the comparison?

The initial Phase 2 experiment changed normalization, gate input scale, initialization, descriptor, gain range and capacity together. In particular, changing to an orthonormal FFT without compensating the descriptor scale could affect training independently of numerical stability. Phase 2b introduced compensated magnitude statistics and control designs to ask a more focused question: **does adding frequency-specific information help under these short-budget conditions?** These controls improve the comparison but do not make every architecture identical in every respect.

## Setup and results

Runs used the frozen manifest, five epochs, FP32, batch 4, L1 and seeds 42, 43 and 44. Values below are the best mean validation PSNR per seed, in dB. These Advi runs are directly comparable within this table; cross-machine comparisons should be treated cautiously.

| Model | 42 | 43 | 44 | Mean |
|---|---:|---:|---:|---:|
| Original | 22.6890 | 22.1815 | 22.6545 | 22.5083 |
| Band3 | 22.1200 | 21.9742 | 22.0074 | 22.0339 |
| Band1c | 21.8787 | 22.1648 | 22.2742 | 22.1059 |
| Spatial1c | 21.8940 | 21.3947 | 22.0071 | 21.7653 |
| Band8c | 21.9453 | 21.5749 | 22.2348 | 21.9183 |
| Tied3c | 22.2996 | 22.1171 | 22.1533 | 22.1900 |
| Global3c | 21.6325 | 22.1952 | 21.9854 | 21.9377 |

The tied design averages gains across bands; the global design repeats a global Fourier descriptor. Neither should be described as a perfect control for all possible band-selective architectures. On Yuvika's separate corrected runs, phase-enabled `C_phase3c` averaged 22.02480 dB versus 21.86656 dB for its phase-disabled counterpart, with a positive difference in all three seeds. See the [handoff](../../shared/reports/SpectralRepNet_V2_Complete_Research_Handoff.md) for the full table and cross-device caveat.

**Decision:** carry the simple C02 inverse-free Fourier gate into the expert study. This does not prove that frequency selection or phase correction cannot help with other designs or training budgets.

## Evidence and next step

[Advi run configurations, histories and validation](../phase-2/exports/export_20261224_133515/) · [Yuvika compensated runs](../phase-2/results/compensated/) · [Training notebook](../phase-2/notebooks/advi_phase2b_3_4_training.ipynb) · [Numerical stability](../phase-2/README.md)

Next, isolate the spatial, Fourier and wavelet bottleneck transformations and compare wavelet variants in [Phase 3](../phase-3/). Keep the full encoder and decoder in mind: an “F-only” bottleneck is not a spatial-convolution-free network.
