# Phase 0 — Baseline and data protocol

**Question:** Can the baseline be evaluated on a reproducible, leakage-controlled split before comparing model changes?

The baseline notebook establishes the data manifest and evaluates baseline and equivalent spectral-block variants. The shared manifest contains 5,100 training, 900 validation and 1,000 held-out test pairs. The work log reports zero scene-group or ground-truth hash overlap between splits and verification of all 7,000 pairs on the second machine. Model selection uses validation, not the test split.

The manifest and baseline records are available in [phase_results](results/advi/); implementation is in [00_baseline.ipynb](notebooks/00_baseline.ipynb). See the [work log](../../shared/history/YUVIKA_WORKLOG.md) for the split audit and its SHA-256.

**Next:** use the agreed manifest to investigate where haze affects image frequencies in [Phase 1](../phase-1/README.md).

## Historical-checkpoint equivalence

The same historical weights were evaluated on 900 validation images. Maximum output difference was measured on the first 50; latency is a short batch-one laptop forward-pass measurement (10 warmups, 30 timed passes), not end-to-end throughput.

| Variant | Maximum absolute difference | PSNR / SSIM | Parameters | Median / p95 ms |
|---|---:|---:|---:|---:|
| Original | 0 | 27.310456 / 0.923866 | 377,971 | 3.562 / 4.110 |
| Fused | 0.001350 | 27.308988 / 0.923837 | 360,115 | 2.691 / 2.910 |
| DFT | 0.000110 | 27.310456 / 0.923866 | 377,971 | 6.210 / 9.412 |
| Inverse-free | 0.000092 | 27.310456 / 0.923866 | 377,971 | 3.286 / 3.452 |
| Normalized equivalent | 0.000092 | 27.310456 / 0.923866 | 377,971 | 3.418 / 7.716 |

The gate applies one scalar per channel, so the inverse transform of the scaled spectrum equals that scalar times the input. Removing the inverse FFT preserves the function up to floating-point effects. Fusion and inverse-free are separate measurements; their speedups should not be added. The older checkpoint may have seen images in the current validation split, so this is an equivalence reference rather than an independent generalization result. [Raw table](results/advi/A_equivalence.csv).

## Fresh training and split limitations

The fresh L1 baseline used batch 2 and seed 42: its best validation PSNR was **22.785435 dB at epoch 4**, with SSIM 0.846348; epoch 5 was 22.203442 dB. [History and configuration](results/advi/A05_original_retry1_seed42_5ep_l1_retry2/). It does not share the historical training budget or loss, so its score is not directly comparable with the historical checkpoint.

The manifest groups exact duplicate ground-truth hashes and scene identities across splits. The file's SHA-256 is `cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113`; verification on the second machine found no missing files or GT hash mismatches. Exact-byte grouping does not rule out semantically similar scenes or all pairing errors. [Manifest](results/advi/manifest.csv) · [Verification](results/yuvika/manifest_verification.json) · [Full audit](../../shared/reports/SpectralRepNet_V2_Complete_Research_Handoff.md).
