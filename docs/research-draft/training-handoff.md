# For Advi: next two notebooks

**Setup:** copy both notebooks into the same folder as your Phase 3/4 notebook (they reuse that folder's `phase_results`).
In each, edit `ROOT` in the first code cell to your dataset path. Plug in and turn off sleep. Then *Run All*.

| Order | Notebook | Runs | Time | Send back |
|---|---|---|---|---|
| 1 | `advi_phase5_router_test.ipynb` | 27 x 5 epochs | ~5 h | `Phase5_share_with_yuvika_<date>.zip` |
| 2 | `advi_finalists_30ep.ipynb` | 12 x 30 epochs | ~12 h | `Finalists_share_with_yuvika_<date>.zip` |

- Run one at a time, not both together.
- If one stops, *Run All* again. Finished runs are skipped.
- Notebook 1 compares with your existing `X_...` runs, so keep them in `phase_results`. If the verdict says INCOMPLETE, check that they are there.
- Please don't change the pass rule in the verdict cell. We fixed it before training so that the result counts.
- Keep every `best.pt`.

**Why:** Phases 3 and 4 showed that Fourier alone gives 22.65 dB, S→W→F is best at 22.92 dB, and Gate B failed (−0.40 dB, needed +0.30).
Notebook 1 is the direct final test of routing, plus a check that the Fourier gain is really from Fourier. Notebook 2 gives the paper's main results.
Details: `phase3_4_conclusions_and_next_steps.md`.
