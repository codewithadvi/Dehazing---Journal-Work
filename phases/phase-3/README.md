# Phase 3 — Expert ablations and routing oracle

**Question:** What does each expert contribute, and is there enough complementary performance to motivate routing?

Spatial (S), Fourier-gate (F), and wavelet (W) experts were tested separately and in parallel combinations. The shared Phase 3–4 report describes 5-epoch screens over seeds 42, 43 and 44, evaluated on 900 validation images.

| Design | Mean validation PSNR ± seed SD |
|---|---:|
| Fourier alone | 22.65 ± 0.31 dB |
| Spatial + Fourier | 22.51 ± 0.17 dB |
| Spatial + Fourier + wavelet | 22.50 ± 0.22 dB |
| Spatial alone | 20.87 ± 0.18 dB |

The report estimates F alone minus S alone at +1.78 dB (paired per-image 95% CI 1.61–1.96). The pre-agreed Gate B diversity criterion failed: the best mixed-expert oracle scored 23.09 dB versus 23.48 dB for the same-expert oracle, a difference of −0.40 dB [−0.46, −0.33]. Oracles use reference quality to choose a model and are not deployable routing results.

The Fourier path also passes input through as a gate, so these ablations alone cannot establish that its advantage comes from the Fourier domain. Phase 5 adds controls for this confound.

[Full conclusions, protocol and intervals](../../shared/reports/phase3_4_conclusions_and_next_steps.md) · [Phase 3 export](exports/phase3_export_20261224_180725/)

[Phase 3 run results](results/) · [Handoff archive](archives/) · [Combined Phase 2b–4 notebook](../phase-2/notebooks/advi_phase2b_3_4_training.ipynb)

**Next:** test whether applying experts sequentially changes the result in [Phase 4](../phase-4/README.md).
