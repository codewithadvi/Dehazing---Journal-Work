# Phase 1 — Where does haze appear in frequency?

**Question:** Which frequency components carry the degradation, and what kinds of correction should the models investigate?

On 50 distinct validation scenes, the team replaced selected components of the hazy image with those from its clear reference. These are **ground-truth oracles**, not deployable dehazing models. The hazy input averaged 15.24 dB.

| Ground-truth exchange | Mean improvement | 95% confidence interval |
|---|---:|---:|
| Wavelet LL, level 1 | 22.74 dB | 21.92–23.61 |
| Fourier amplitude, all frequencies | 13.44 dB | 12.38–14.49 |
| Fourier phase | 0.19 dB | 0.15–0.23 |
| Wavelet high bands, three levels | 0.16 dB | 0.13–0.19 |

At a matched 25% coefficient budget, complex low-frequency Fourier replacement reached 39.97 dB versus 37.98 dB for wavelet LL1 and 28.29 dB for Fourier amplitude alone. The result supports investigating low-frequency corrections and shows that amplitude-only and complex exchanges do not answer the same question. Synthetic uniform-haze results are partly dictated by the affine haze construction; the controlled study used only one smooth transmission pattern.

![Examples of frequency exchanges](../../../../results_yuvika/phase_1/B_examples.png)

![Controlled-haze trends](../../../../results_yuvika/phase_1/B_trends.png)

[Detailed findings and caveats](../../../../reports/frequency_findings.md) · [All plots and tables](../../../../results_yuvika/phase_1/) · [Notebook](../../../../01_frequency_analysis.ipynb)

**Next:** train and compare spectral designs and examine numerical stability in [Phase 2](../phase-2/README.md).
