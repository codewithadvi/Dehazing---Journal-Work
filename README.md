# SpectralRepNet V2: evidence-driven image dehazing

How can a small image dehazing model restore useful detail while remaining practical for edge cameras? This project studies that question through controlled experiments on **spatial convolutions, Fourier-informed channel gating and wavelet transforms**. It also tests a tempting hypothesis: can a model improve restoration by adapting the contribution of these operations to each image or region?

The research extends the earlier SpectralRepNet architecture and its deployment study. The current work is **image-only research in progress**, by Advithiya Duddu and Yuvika. A final V2 architecture and journal contribution have not yet been established.

> **Current result:** a lightweight Fourier-gated bottleneck is competitive; a fixed spatial → wavelet → Fourier sequence improves short-budget validation quality at higher parameter cost. The tested soft routers use their adaptive weights, but did not satisfy the project's predeclared superiority rule at five epochs. Longer matched training and independent evaluation remain necessary.

## The problem and approach

Haze reduces contrast and shifts colors toward atmospheric light. A common model is `I(x) = J(x)t(x) + A(1 − t(x))`, where `I` is the observed image, `J` the unknown clear scene, `t` transmission, and `A` atmospheric light. Recovering `J` from `I` alone is ill-posed: different scenes and haze conditions can produce similar inputs.

We start with a lightweight RepVGG encoder–decoder and change its bottleneck while holding the surrounding protocol as consistent as possible. Spatial convolutions process local features; the Fourier gate uses global frequency magnitude statistics to scale feature channels; wavelets separate coarse and detail components. A Fourier-informed gate is **not** automatically a frequency-selective filter: the C02 gate applies one real gain per feature channel across the whole feature map.

```text
Hazy image → RepVGG encoder → candidate S / F / W bottleneck → decoder + skips → restored image
                                      ↑
                  compare individual, parallel, sequential and soft-weighted designs
```

## Research map

Phases 0–5 are complete as described below, with **Phase 2b** a corrective subphase. Each page explains the question, experiments, evidence, limitations and next step.

| Phase | Research question | Outcome | Guide |
|---|---|---|---|
| 0 | Can we establish a reliable baseline and data split? | Audited manifest; verified equivalent spectral formulations and a fresh baseline. | [Baseline](phases/phase-0/) |
| 1 | Where does haze-related information appear in image frequencies? | Ground-truth exchange experiments emphasize coarse information; matched-budget tests qualify the wavelet comparison. | [Frequency analysis](phases/phase-1/) |
| 2 | Do spectral variants and phase improve restoration? | Initial screening identified a confound; FP16 stability was studied separately. | [Fourier screening and stability](phases/phase-2/) |
| 2b | Do better-controlled spectral gates change the decision? | Three-seed controls supported carrying C02 forward; no universal claim that band selection cannot help. | [Corrected experiments](phases/phase-2b/) |
| 3 | What does each bottleneck expert contribute? | F-only led the individual screens; W-wll was selected as the simpler wavelet candidate. | [Expert ablations](phases/phase-3/) |
| 4 | Do combinations and order matter? | S → W → F had the best observed mean among six tested orders; selected after viewing results. | [Composition and order](phases/phase-4/) |
| 5 | Do adaptive weights improve over fixed alternatives? | The tested routers adapt, but do not meet the practical gain and repeatability rule at this budget. | [Routing and controls](phases/phase-5/) |

## Findings at a glance

| Comparison | Observation | Interpretation |
|---|---|---|
| F-only vs S-only | 22.652 vs 20.869 dB | Five-epoch validation means across three seeds; F-only still has a spatial encoder and decoder. |
| S → W → F vs F-only | 22.916 vs 22.652 dB | A quality/capacity tradeoff: 525,555 vs 230,387 parameters. |
| Region router vs learned fixed sequence | 22.992 vs 22.960 dB | Mean gain ≈0.032 dB, with one negative seed; below the project's 0.2 dB rule. |
| Stable DFT, historical checkpoint | FP32 27.310457 vs FP16 27.309833 dB | PyTorch validation on 900 images; TensorRT and target-device validation remain outstanding. |

These are **validation screening results**, not final held-out test scores. Models were selected on validation, three seeds do not fully characterize training uncertainty, and the historically trained checkpoint may have seen images in the current validation split. Phase 1 coefficient exchanges use the clear reference and are diagnostic oracles, not deployable dehazing results. Do not compare these five-epoch L1 screens directly to historical 50-epoch test scores.

## Protocol and data

The frozen RESIDE-6K manifest contains **5,100 train, 900 validation and 1,000 held-out test pairs**. Scene grouping and exact clear-image hashes were used to avoid cross-split overlap; exact hashes cannot rule out all near duplicates. Manifest SHA-256: `cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113`.

From Phase 2b onward the main screen uses 256 × 256 RGB inputs, L1 loss, AdamW (learning rate `1e-4`, weight decay `1e-2`), batch size 4, FP32, five epochs and seeds 42, 43 and 44. Select checkpoints using validation PSNR; report SSIM at that checkpoint. Initial Phase 0/2 runs used batch size 2 and one seed. See [Phase 0](phases/phase-0/) and the [research handoff](shared/reports/SpectralRepNet_V2_Complete_Research_Handoff.md) for the audit and exceptions.

## What comes next

1. **Analyze specialization without retraining:** use existing checkpoints, paired per-scene metrics and controlled haze conditions to test whether expert advantages are predictable.
2. **Compare selected finalists fairly:** run matched longer-budget static models, consider omitted two-expert sequences, and add a matched fixed/region pair if a routing claim remains a goal. The supplied 30-epoch notebook has no confirmed results in the handoff.
3. **Freeze the design and evaluate:** study losses and external generalization with clean splits, then evaluate the held-out test set after choices are fixed.
4. **Measure deployment:** validate exported precision, latency, memory and energy on the actual target device; investigate downstream detection and failure cases.

The detailed [research roadmap](docs/ROADMAP.md) distinguishes proposals from completed work.

## Find the evidence and run the work

Each phase contains its notebooks, results and original figures where available. The [full research handoff](shared/reports/SpectralRepNet_V2_Complete_Research_Handoff.md) preserves the wider research history, decisions and numerical appendix; its historical claims are transcribed from prior reports rather than independently reproduced here. CSVs and notebook outputs take precedence when checking an exact result.

The dataset and trained checkpoints are excluded from Git and must be obtained separately. Notebooks originally shared a working directory containing `phase_results/`; configure their paths or run from that working directory and inspect each notebook before executing. Later notebooks depend on earlier checkpoints. A pinned environment and one-command reproduction are not yet available. See the [original handoff](shared/history/training-handoff.md) and individual phase pages for files and limitations.
