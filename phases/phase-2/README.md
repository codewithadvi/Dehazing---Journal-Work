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

**Next:** isolate spatial, Fourier, and wavelet experts and evaluate whether their diversity justifies routing in [Phase 3](../phase-3/README.md).
