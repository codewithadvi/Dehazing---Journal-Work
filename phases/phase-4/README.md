# Phase 4 — Expert ordering

**Question:** Does applying spatial, wavelet and Fourier operations in sequence improve over parallel combinations, and does order matter?

The team screened all six orders using the same 5-epoch, three-seed validation protocol. S is spatial, W is the LL-only wavelet expert, and F is the Fourier gate.

| Order | Validation PSNR ± seed SD |
|---|---:|
| S → W → F | 22.92 ± 0.13 dB |
| S → F → W | 22.89 ± 0.21 dB |
| W → S → F | 22.87 ± 0.15 dB |
| F → W → S | 22.69 ± 0.23 dB |
| W → F → S | 22.66 ± 0.40 dB |
| F → S → W | 22.64 ± 0.23 dB |

The mean of six orders exceeded the parallel S+F+W model by 0.28 dB [0.21, 0.35], paired per image. S → W → F exceeded F alone by 0.26 dB [0.19, 0.34]. The best order was selected after inspecting results, and the top three are close; these are short validation screens.

![Six sequential orders and seed standard deviations](results/order-screen.svg)

The error bars are sample standard deviations across three training seeds; the paired confidence intervals above describe a different source of uncertainty. All six three-expert sequences have 525,555 parameters, compared with 230,387 for F-only. Phase 4 did not test all two-expert sequences; an efficient pair may be a useful future candidate. The 900-image validation set was used for selection and is not independent confirmation of the chosen order. [Figure-generation script](../../docs/make-result-figures.ps1).

[Full conclusions and context](../../shared/reports/phase3_4_conclusions_and_next_steps.md) · [Summary CSV](exports/phase4_export_20261225_104731/Phase4_summary.csv) · [Export](exports/phase4_export_20261225_104731/)

[Phase 4 run results](results/) · [Handoff archive](archives/) · [Combined Phase 2b–4 notebook](../phase-2/notebooks/advi_phase2b_3_4_training.ipynb)

**Next:** directly train routers and run matched gate controls in [Phase 5](../phase-5/README.md).
