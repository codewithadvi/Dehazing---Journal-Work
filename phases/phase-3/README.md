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

## Individual experts

An expert here is a bottleneck transformation in a complete encoder–decoder trained end to end. F-only does not mean that the full network has no spatial convolutions. W-wll processes the coarse Haar band and zeros the high-frequency bands within that block; the rest of the network still has skip paths. W-wall processes all subbands, while W-wgd gates the high bands using coarse features.

| Bottleneck | Parameters | Seed 42 | Seed 43 | Seed 44 | Mean ± seed SD |
|---|---:|---:|---:|---:|---:|
| F-c02 | 230,387 | 22.84540 | 22.29186 | 22.81853 | 22.65193 ± 0.31212 |
| W-wll | 373,731 | 21.21178 | 20.86150 | 21.06872 | 21.04733 ± 0.17612 |
| W-wgd | 423,267 | 21.20652 | 20.83756 | 21.04654 | 21.03021 ± 0.18503 |
| W-wall | 423,267 | 21.15720 | 20.83763 | 21.06851 | 21.02111 ± 0.16497 |
| S | 373,731 | 20.97362 | 20.66285 | 20.96979 | 20.86875 ± 0.17833 |

All values are five-epoch best validation PSNR in dB. W-wll was chosen for simplicity; differences among the wavelet variants were small and do not establish a robust winner. F-only has approximately 39% fewer parameters than the 377,971-parameter original model, but parameter count alone does not establish latency.

![F, W-wll, and S bottleneck scores and seed standard deviations](results/expert-screen.svg)

The chart shows a subset of the table; error bars are sample standard deviations across three training seeds, not confidence intervals. [Figure-generation script](../../docs/make-result-figures.ps1).

[Full conclusions, protocol and intervals](../../shared/reports/phase3_4_conclusions_and_next_steps.md) · [Phase 3 export](exports/phase3_export_20261224_180725/)

[Phase 3 run results](results/) · [Handoff archive](archives/) · [Combined Phase 2b–4 notebook](../phase-2/notebooks/advi_phase2b_3_4_training.ipynb)

**Next:** test whether applying experts sequentially changes the result in [Phase 4](../phase-4/README.md).
