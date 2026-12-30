# Phase 2 and 2b — Spectral designs and numerical stability

**Question:** Which spectral bottleneck works under a common training protocol, and can its computation be made stable in FP16?

Short screening runs compared Fourier and spatial variants using five epochs and validation PSNR. The three-seed summary below is from Yuvika's runs; it is a screening result, not final test performance.

| Variant | Validation PSNR, mean ± seed SD |
|---|---:|
| C02 inverse-free | 22.52 ± 0.12 dB |
| C06 stable3 | 21.01 ± 0.30 dB |
| C03 spatial | 20.87 ± 0.17 dB |

In synthetic FP16 stress tests, naive unnormalised magnitude had nonfinite values in 22/32 cases, while orthonormal FFT plus scaled magnitude had none in 32. A later [full-model validation](results/advi/A1_stable_dft_fp16.csv) reports stable DFT FP32 / FP16 PSNR of 27.31046 / 27.30983 dB, with zero nonfinite images in both, versus 900 nonfinite images for the PerConAI DFT FP16 entry. TensorRT and device deployment validation remain necessary.

Phase 2b identified a confound: orthonormal FFT changed the gate input scale. A compensated gate was constructed to separate the effect of normalisation from this scale change. Its same-weight FP32 check against the corresponding original-scale gate had maximum output difference 2.5×10⁻⁵; the original stable3 comparison was not a clean isolation of normalisation. Training and additional comparisons are recorded in the linked files.

[Work log and Phase 2b checks](../../shared/history/YUVIKA_WORKLOG.md) · [Numerical stability report](reports/numerical_stability_findings.md) · [Seed summaries](results/yuvika/C_seed_summary.csv) · [Phase 2b data](results/yuvika/phase-2b/) · [Notebook](notebooks/02_fourier.ipynb)

The [combined Phase 2b–4 notebook](notebooks/advi_phase2b_3_4_training.ipynb) also contains the training code for the next two phases. [Compensated-gate runs](results/compensated/) · [All Phase 2 results](results/) · [Exports](exports/) · [Handoff archive](archives/)

## Initial screen and correction

The first run compared seven designs with batch 2 and seed 42. Their best validation PSNRs were: C01 original 22.785, C02 inverse-free 22.852, C03 spatial 21.181, C04 band3 22.524, C05 band8 22.268, C06 stable3 21.442 and C07 phase3 21.414 dB. The models differed in several factors besides band count: descriptor scale, initialization, gate range and parameters. In particular the normalized C06 descriptor was initially uncompensated. Therefore these figures do **not** isolate the value of frequency selectivity or show that normalization intrinsically harms quality.

The numeric audit reproduced 6,300 per-image model scores with maximum PSNR discrepancy under 9 × 10⁻⁷ dB, but a correct metric calculation does not make a confounded comparison causal. The corrected three-seed experiment and its decisions are described in [Phase 2b](../phase-2b/).

## Trained-checkpoint FP16 validation

The stable DFT implementation used the trained historical weights, normalized transforms, scaled magnitude and restored gate-input scale. On 900 validation images the PerConAI-style DFT FP16 result contained 900 invalid images, while the stable version had none and produced 27.309833 dB versus 27.310457 dB in FP32. The original FFT implementation raised an unsupported `polar_cuda` error in FP16, a different failure mechanism. These are PyTorch results for this checkpoint and setup, not evidence of a TensorRT or Jetson speedup. [Full table](results/advi/A1_stable_dft_fp16.csv).

**Next:** read the matched controls in [Phase 2b](../phase-2b/), then isolate the selected experts in [Phase 3](../phase-3/).
