# Dehazing research: working guide

This guide is assembled from the local experiment records. The shared research conversation was not readable when this draft was written, so its full context still needs to be reconciled with these records.

The project investigates efficient image dehazing using spatial, Fourier and wavelet processing, including whether adaptive routing between these components improves results. Experiments use RESIDE-6K and reserve the test split from model selection. Five-epoch validation screens are exploratory, not final test results.

Read the phase guides in order: [0: baseline](phases/phase-0/README.md) → [1: frequency analysis](phases/phase-1/README.md) → [2 and 2b: spectral designs](phases/phase-2/README.md) → [3: experts](phases/phase-3/README.md) → [4: expert ordering](phases/phase-4/README.md) → [5: routing](phases/phase-5/README.md).

| Phase | Question | Local evidence |
|---|---|---|
| 0 | Establish a baseline and reproducible data split | [Notebook](../../00_baseline.ipynb); [work log](../../YUVIKA_WORKLOG.md) |
| 1 | Where does haze damage appear in frequency? | [Findings](../../reports/frequency_findings.md); [plots and data](../../results_yuvika/phase_1/) |
| 2 and 2b | Compare spectral designs and numerical stability | [Stability report](../../reports/numerical_stability_findings.md); [Fourier notebook](../../02_fourier.ipynb); [2b results](../../results_yuvika/phase_2b/) |
| 3 | Compare individual and combined experts; test the routing oracle | [Phase 3–4 conclusions](../../phase3_4_conclusions_and_next_steps.md); [results](../../phase3_export_20261224_180725/) |
| 4 | Compare sequential expert orders | [Phase 3–4 conclusions](../../phase3_4_conclusions_and_next_steps.md); [results](../../phase4_export_20261225_104731/) |
| 5 | Test trained routers and controls | [Phase 5 log](../../phase5_finish_log.txt); [results archive](../../Phase5_share_with_yuvika_20261229_130523.zip) |

The manifest described in the work log has 5,100 training, 900 validation and 1,000 test images, with scene groups separated across splits. Phase 1 uses 50 distinct validation scenes. Results described as oracles use the ground truth and are diagnostic rather than deployable dehazing methods.

## Key observations

* Phase 1: exchanging clear level-1 wavelet LL coefficients improved PSNR by 22.74 dB over the hazy inputs. At a matched 25% coefficient budget, complex Fourier low-band exchange reached 39.97 dB versus 37.98 dB for wavelet LL1. These are oracle measurements, not model performance. [Details](../../reports/frequency_findings.md).
* Phase 2: in a synthetic FP16 stress test, an orthonormal transform and scaled magnitude had 0/32 nonfinite cases; the unnormalised naive calculation had 22/32. The block-level FP16 rewrite still required full-model and deployment validation. [Details](../../reports/numerical_stability_findings.md).
* Phases 3–4: Fourier alone averaged 22.65 dB, while spatial → wavelet → Fourier averaged 22.92 dB across three seeds. The latter order was selected after inspecting scores. The pre-agreed Gate B oracle criterion failed. [Details and confidence intervals](../../phase3_4_conclusions_and_next_steps.md).
* Phase 5: the execution log reports that the tested routers adapted but did not achieve the required gain consistently; its verdict was routing not needed at this training budget. This does not prove routing is impossible. [Log](../../phase5_finish_log.txt).

## Next work recorded locally

Validate the Phase 5 export and its comparison criteria, complete and validate the 30-epoch finalist runs, freeze the design using validation data, and assess deployment before opening the held-out test set. The available local records do not establish that these later steps are complete.
