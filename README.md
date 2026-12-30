# Image dehazing research

This project investigates efficient image dehazing with spatial, Fourier and wavelet processing, and tests whether adaptive routing improves on fixed combinations. Each phase folder contains its own research guide and the notebooks, experiment results, figures and handoff material associated with that phase.

## Follow the research

| Phase | Question | Main finding | Read |
|---|---|---|---|
| 0 | How do we establish a reproducible baseline? | A shared split contains 5,100 training, 900 validation and 1,000 held-out test pairs. | [Baseline and data](phases/phase-0/README.md) |
| 1 | Where does haze appear in frequency? | Ground-truth exchange experiments show large low-frequency effects. | [Frequency analysis](phases/phase-1/README.md) |
| 2 and 2b | Which spectral designs work, and are they stable in FP16? | Spectral variants were screened, a normalization-scale confound corrected, and an FP16 rewrite evaluated. | [Spectral designs and stability](phases/phase-2/README.md) |
| 3 | What does each expert contribute? | Fourier alone outperformed spatial alone in short screens; the mixed-expert oracle criterion failed. | [Expert ablations](phases/phase-3/README.md) |
| 4 | Does expert order matter? | Spatial → wavelet → Fourier reached 22.92 ± 0.13 dB across three seeds, selected after viewing scores. | [Expert ordering](phases/phase-4/README.md) |
| 5 | Does adaptive routing outperform fixed weights? | Routers adapted but did not meet the pre-agreed gain and repeatability criteria at this budget. | [Routing and controls](phases/phase-5/README.md) |

Most reported model comparisons are five-epoch validation screens, not final test results. Phase 1 ground-truth exchanges are diagnostic oracles, not deployable dehazing scores. Longer finalist training and deployment checks were planned, but completion is not established by the available records. The phase guides are based on local files; the full shared research conversation could not be read and remains to be reconciled.

## Repository structure

```text
phases/
  phase-0/     baseline notebook, split and validation results
  phase-1/     frequency notebook, figures and analysis
  phase-2/     Fourier notebooks, stability results and Phase 2b exports
  phase-3/     expert ablation results and handoff archive
  phase-4/     sequential-order results and handoff archive
  phase-5/     router notebook, tests, results and planned finalists
shared/        cross-phase work log, conclusions and historical handoffs
```

Each phase's `README.md` connects the research question, evidence and next step. The [combined Phase 2b–4 training notebook](phases/phase-2/notebooks/advi_phase2b_3_4_training.ipynb) contains work spanning those phases; it is kept in Phase 2 and referenced from the relevant guides. Historical reports describe the original handoff layout and may contain old paths.

## Running the notebooks

The local RESIDE-6K dataset and model checkpoints are excluded from Git. Obtain them separately and edit each notebook's dataset and checkpoint paths. The original notebooks use a **shared working directory** containing `phase_results/`, and later runs depend on earlier outputs and checkpoints there. Notebook locations in this repository are for browsing; when executing, copy the required notebook into the working directory used for the original experiments (or configure the kernel's working directory and paths explicitly). See the [original handoff](shared/history/training-handoff.md) and the phase guides before running. A pinned environment and one-command reproduction are not yet provided.

The [work log](shared/history/YUVIKA_WORKLOG.md) and [Phase 3–4 conclusions](shared/reports/phase3_4_conclusions_and_next_steps.md) describe the original protocol and remaining work. Model selection uses validation data; the test split is held out.
