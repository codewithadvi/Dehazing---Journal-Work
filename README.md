# Image dehazing research: spatial, Fourier and wavelet experts

This repository records research into how spatial convolutions, Fourier gates and wavelet processing restore hazy images, and whether adaptive routing improves on fixed combinations. It brings together notebooks, experiments, figures and conclusions so a new reader can follow the work from the baseline to the latest router test.

**Current status:** phases 0–5 have local results. Most model comparisons are five-epoch validation screens, not final test results. Longer finalist training and deployment checks were planned; the available records do not establish their completion. The guides are based on local files and still need reconciliation with the full research conversation.

## Research journey

| Phase | Question | Main result | Guide |
|---|---|---|---|
| 0 | Establish a baseline and leakage-controlled split? | 5,100 training, 900 validation and 1,000 held-out test pairs; baseline and equivalence measurements. | [Baseline](docs/research-draft/phases/phase-0/README.md) |
| 1 | Which frequency components does haze affect? | Diagnostic ground-truth exchanges indicate large low-frequency effects. | [Frequency analysis](docs/research-draft/phases/phase-1/README.md) |
| 2 and 2b | Which spectral gate works, and is it stable in FP16? | Screening comparisons, a scale-confound correction and FP16 validation. | [Spectral designs](docs/research-draft/phases/phase-2/README.md) |
| 3 | What do the spatial, Fourier and wavelet experts contribute? | Fourier alone outperformed spatial alone; the pre-agreed mixed-expert oracle gate failed. | [Expert ablations](docs/research-draft/phases/phase-3/README.md) |
| 4 | Does expert order matter? | Sequential S → W → F reached 22.92 ± 0.13 dB across three seeds; the order was selected after viewing scores. | [Expert ordering](docs/research-draft/phases/phase-4/README.md) |
| 5 | Does a learned router improve on fixed weights? | Routers adapted but did not meet the pre-agreed gain and repeatability criteria at this budget. | [Routing and controls](docs/research-draft/phases/phase-5/README.md) |

The [research guide](docs/research-draft/README.md) provides a compact overview; each phase guide links to its underlying tables and reports. S, W and F denote spatial, wavelet and Fourier experts. Confidence intervals and comparison details are in the phase guides and source files.

## Data and evaluation

The experiments use RESIDE-6K and a shared manifest. The documented split groups near-duplicate scenes to prevent cross-split overlap. Checkpoints are selected using validation PSNR; the test split is held out from model selection. Phase 1 uses clear reference images to construct diagnostic oracles: those values are **not** deployable model scores. See the [work log](YUVIKA_WORKLOG.md), [frequency findings](reports/frequency_findings.md), and [Phase 3–4 conclusions](phase3_4_conclusions_and_next_steps.md) for procedures and caveats.

## Repository map

- [Phase guides](docs/research-draft/phases/) — purpose, methods, results and next steps.
- [phase_results](phase_results/) — manifests, validation outputs, histories and Phase 5 comparisons.
- [results_yuvika](results_yuvika/) and [reports](reports/) — findings, plots and numerical stability analysis.
- [Phase 2b](export_20261224_133515/), [Phase 3](phase3_export_20261224_180725/) and [Phase 4](phase4_export_20261225_104731/) exports — experiment configurations, histories and per-image validation data.
- [Phase 5 execution log](phase5_finish_log.txt) and [results archive](Phase5_share_with_yuvika_20261229_130523.zip) — router verdict and handoff results.

The local RESIDE-6K dataset and training checkpoints are excluded from Git because of their size; obtain the dataset separately and set notebook paths for your environment. The included manifests describe the recorded splits. A pinned environment and one-command reproduction are not yet provided.

## Notebooks

1. [00_baseline.ipynb](00_baseline.ipynb) — baseline, manifest and equivalence checks.
2. [01_frequency_analysis.ipynb](01_frequency_analysis.ipynb) — frequency exchange analysis.
3. [02_fourier.ipynb](02_fourier.ipynb) — spectral variants and stability experiments.
4. [advi_phase2b_3_4_training.ipynb](advi_phase2b_3_4_training.ipynb) — later screening experiments.
5. [advi_phase5_router_test.ipynb](advi_phase5_router_test.ipynb) — router and control experiments.
6. [advi_finalists_30ep.ipynb](advi_finalists_30ep.ipynb) — planned longer finalist runs; its presence does not establish completion.

Before running, inspect each notebook's configuration, dataset paths and compute requirements. The original [training handoff](docs/research-draft/training-handoff.md) records the intended run order.
