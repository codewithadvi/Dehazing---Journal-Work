# Phase 0 — Baseline and data protocol

**Question:** Can the baseline be evaluated on a reproducible, leakage-controlled split before comparing model changes?

The baseline notebook establishes the data manifest and evaluates baseline and equivalent spectral-block variants. The shared manifest contains 5,100 training, 900 validation and 1,000 held-out test pairs. The work log reports zero scene-group or ground-truth hash overlap between splits and verification of all 7,000 pairs on the second machine. Model selection uses validation, not the test split.

The manifest and baseline records are available in [phase_results](results/advi/); implementation is in [00_baseline.ipynb](notebooks/00_baseline.ipynb). See the [work log](../../shared/history/YUVIKA_WORKLOG.md) for the split audit and its SHA-256.

**Next:** use the agreed manifest to investigate where haze affects image frequencies in [Phase 1](../phase-1/README.md).

This guide is based on local research records; the shared conversation has not yet been reconciled.
