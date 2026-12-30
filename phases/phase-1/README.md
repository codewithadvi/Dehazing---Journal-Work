# Phase 1 — Where does haze appear in frequency?

**Question:** Which frequency components carry the degradation, and what kinds of correction should the models investigate?

On 50 distinct validation scenes, the team replaced selected components of the hazy image with those from its clear reference. These are **ground-truth oracles**, not deployable dehazing models. The hazy input averaged 15.24 dB.

| Ground-truth exchange | Mean improvement | 95% confidence interval |
|---|---:|---:|
| Wavelet LL, level 1 | 22.74 dB | 21.92–23.61 |
| Fourier amplitude, all frequencies | 13.44 dB | 12.38–14.49 |
| Fourier phase | 0.19 dB | 0.15–0.23 |
| Wavelet high bands, three levels | 0.16 dB | 0.13–0.19 |

At a matched 25% coefficient budget, complex low-frequency Fourier replacement reached 39.97 dB versus 37.98 dB for wavelet LL1 and 28.29 dB for Fourier amplitude alone. The additional improvement from complex exchange is conditional on the restored amplitude; it does not mean a fixed number of decibels of haze is physically stored in phase. The result supports investigating low-frequency corrections and shows that amplitude-only and complex exchanges do not answer the same question. Synthetic uniform-haze results are partly dictated by the affine haze construction; the controlled study used only one smooth transmission pattern. The RESIDE benchmark haze is synthetic too, even where an older report calls those pairs “real”.

| Matched-budget condition | Hazy | Wavelet LL1 | Fourier amplitude | Fourier complex |
|---|---:|---:|---:|---:|
| RESIDE, 50 scenes | 15.24 | 37.98 | 28.29 | 39.97 |
| Uniform transmission 0.2 | 7.74 | 32.16 | 34.03 | 34.03 |
| Nonuniform 0.2 ± 0.15 | 7.71 | 32.15 | 21.69 | 33.99 |
| Uniform transmission 0.8 | 19.78 | 44.20 | 46.03 | 46.03 |
| Nonuniform 0.8 ± 0.15 | 19.23 | 43.69 | 29.84 | 45.43 |

The controlled experiment is not evidence that uneven haze requires wavelets or an adaptive router; it motivates testing learned models under controlled variation. [Matched-budget data](results/yuvika/B_matched_budget.csv).

![Examples of frequency exchanges](results/yuvika/B_examples.png)

![Controlled-haze trends](results/yuvika/B_trends.png)

[Detailed findings and caveats](reports/frequency_findings.md) · [All plots and tables](results/yuvika/) · [Notebook](notebooks/01_frequency_analysis.ipynb)

**Next:** train and compare spectral designs and examine numerical stability in [Phase 2](../phase-2/README.md).
