# SpectralRepNet V2 — Yuvika's work log (Phases 0–2)

This log records what Yuvika did, in order, so that Advi (and Yuvika later) can see
what was run, with which settings, what came out, and why each decision was made.
Newest entries go at the **bottom** of the "Log" section. Never delete old entries; add corrections as new entries.

---

## 1. Who does what (from the agreed plan, ChatGPT "Research Extension Plan", Dec 2026)

In the notebooks, **Person 1 = Advi** and **Person 2 = Yuvika**.

| | Advi | Yuvika |
|---|---|---|
| GPU | RTX 5050 laptop, 8 GB | RTX 3050 laptop, 4 GB |
| `00_baseline.ipynb` | Entire notebook (Phase 0) | **Skip** |
| `01_frequency_analysis.ipynb` | Skip | **Entire notebook (Phase 1)** |
| `02_fourier.ipynb` | C01 original, C04 band3, C05 band8, C07 phase3, final long training | **C02 inverse_free, C03 spatial, C06 stable3 + numerical stability (N01–N08)** |

Handoff: Advi creates and approves `manifest.csv` in Notebook 00 and sends it **with its SHA256**.
Yuvika must use exactly that file (copied into `phase_results/`), never a self-made one.

### Yuvika's checklist

**Phase 1 — `01_frequency_analysis.ipynb` (CPU is fine, no training)**
- [x] B01 Replace hazy LL with clear LL (`LL1/2/3` rows)
- [x] B02 Replace hazy high-frequency bands with clear (`High1/2/3`)
- [x] B03 Replace LH, HL, HH individually (`single_LH/HL/HH`, plus `single_LL`)
- [x] B04 Compare 1, 2, 3 DWT levels
- [x] B05 Exchange Fourier amplitude (`amplitude`)
- [x] B06 Exchange Fourier phase (`phase`)
- [x] B07 Low / mid / high amplitude replacement (`amp_low/mid/high`)
- [x] B08 16 controlled haze conditions per scene (4 mean transmissions × 4 variation amplitudes)
- [x] B09 Repeat all exchanges across controlled conditions
- [x] B10 Graphs + short written findings (`reports/frequency_findings.md`)

**Phase 2 — `02_fourier.ipynb`**
- [x] N01–N08 Numerical stability stress test (unnormalized / ortho / forward FFT; naive vs scaled magnitude; feature sizes 16–128; activation scales 0.1–16; FP16 non-finite counts)
- [x] N09 (extra) Real FP16 run of the PerConAI DFT block vs the new StableDFTGate
- [x] B11 (extra) Matched-budget wavelet vs Fourier oracle
- [x] C02 inverse_free — train 5 epochs
- [x] C03 spatial — train 5 epochs
- [x] C06 stable3 (normalized 3-band Fourier) — train 5 epochs
- [ ] Share `C_*` folders and CSVs with Advi (everything is ready in `results/yuvika/` + `reports/`); joint decision on Fourier design

Notebook 02 variant names ↔ plan IDs: `original`=C01, `inverse_free`=C02, `spatial`=C03,
`band3`=C04, `band8`=C05, `stable3`=C06, `phase3`=C07.

### Shared training settings (must match Advi for a fair comparison)
256×256, effective batch 4 (physical 2 × accumulation 2), AdamW, lr 1e-4, weight decay 1e-2,
L1 loss, seed 42, 5 screening epochs, same manifest, checkpoint chosen by **validation** PSNR.
Never look at test-split metrics to choose anything.

---

## 2. Environment (Yuvika's laptop)

| Item | Value (checked 2026-12-21) |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 4GB Laptop GPU, driver 555.97 |
| Python | 3.13.14 |
| PyTorch | 2.14.0+**cpu** — CUDA not available yet (needs a CUDA build before C02/C03/C06 training) |
| numpy, pandas, pillow, scikit-image, matplotlib, torchvision | installed |
| Jupyter | **not installed** |

---

## 3. Notes on the notebook code (found while reviewing, 2026-12-21)

1. **The RepVGG blocks have no BatchNorm.** So physical batch 2 × accumulation 2 is mathematically the
   same as batch 4 (the earlier BatchNorm warning does not apply to this code). If batch 4 fits in 4 GB,
   it is equally fair.
2. `train_variant` in Notebook 02 has **no gradient accumulation or AMP** yet, and defaults to batch 4.
   It also doesn't record peak VRAM or GPU name per run. To be added before Yuvika trains (and given to Advi so both use identical code).
3. The run folders are named `C_<variant>_seed42_5ep_l1` with `mkdir(exist_ok=False)`, so Advi's and
   Yuvika's folders don't collide (different variants). Merge by copying folders; never overwrite.
4. The stress test (N-experiments) only counts non-finite values. It doesn't measure how far finite FP16
   magnitudes drift from the FP32 reference. A relative-error column would make it stronger (optional extension).
5. Phase 1 exchanges use the clear image, so they are **diagnostic oracles**, not dehazing methods,
   and must never be reported as such.
6. The C02 vs C01 "same weights, no retraining" equivalence check needs the original AVSS checkpoint.
   It is already part of Advi's Notebook 00 (`inverse_free` variant in `A_equivalence.csv`).

---

## 4. Project folder layout (`C:\Users\Yuvika\Downloads\Journal`)

```
Journal/
├── YUVIKA_WORKLOG.md            ← this file
├── notebooks/
│   ├── original/                ← the 3 handoff notebooks + README, untouched (read-only)
│   └── yuvika/                  ← Yuvika's working copies, executed with outputs saved inside
│       ├── 01_frequency_analysis_yuvika.ipynb
│       └── 02_fourier_yuvika.ipynb
├── scripts/
│   ├── build_yuvika_notebooks.py  ← makes notebooks/yuvika from notebooks/original (all edits listed here)
│   ├── run_notebook.py            ← runs a notebook top to bottom and saves its outputs
│   └── verify_manifest.py         ← checks manifest.csv against the local dataset
├── shared/manifest.csv          ← Advi's manifest, exactly as received
├── phase_results/               ← the notebooks' OUT folder (manifest copy, B_*/C_* CSVs, plots, training run folders + checkpoints)
├── results/yuvika/              ← clean copies of everything to send to Advi (no checkpoints)
│   ├── manifest_verification.json
│   ├── phase_1/
│   ├── numerical_stability/
│   └── C_<variant>_seed42_5ep_l1/  (config, history, best_validation)
├── reports/                     ← written findings (frequency_findings.md, ...)
└── .venv/                       ← CUDA PyTorch environment for training (not shared)
```

How to re-run (PowerShell, from the Journal folder):
```
python scripts\build_yuvika_notebooks.py          # only if the originals or the edits change
python scripts\run_notebook.py notebooks\yuvika\01_frequency_analysis_yuvika.ipynb journal-cpu
.venv\Scripts\python scripts\run_notebook.py notebooks\yuvika\02_fourier_yuvika.ipynb journal-gpu
```
Or open them in Jupyter / VS Code and choose the matching kernel.

---

## 5. Log

### 2026-12-21 — Setup and code check
- Read all three notebooks, the README, and the full ChatGPT plan. Confirmed Yuvika's tasks (table above).
- Checked the laptop: GPU present but PyTorch is CPU-only, and Jupyter is missing.
- Ran Notebook 02's model smoke test and stress-test cells on CPU, as a code check only
  (in a temporary folder, **not the official results**). All 7 variants build, run forward and backward, and give finite gradients.
  Parameter counts: original 377,971 · inverse_free 377,971 · spatial 373,731 · band3 386,419 ·
  band8 407,539 · stable3 386,419 · phase3 392,947.
  First look at the FP16 stress test (non-finite counts summed over all cases): backward/naive 72,325 ·
  backward/scaled 12 · ortho/naive 24 · ortho/scaled 0 · forward/naive 0 · forward/scaled 0.
  → Early sign: orthonormal FFT + scaled magnitude removes the FP16 overflow in these synthetic tests.
  This is to be re-run officially and saved to `phase_results/C_stress.csv`.
- Waiting on: RESIDE-6K on disk, `manifest.csv` + SHA256 from Advi, and a CUDA PyTorch.

### 2026-12-21 — Project folder, dataset, manifest check
- **Project folder:** `C:\Users\Yuvika\Downloads\Journal` (layout in section 4 above).
- **Dataset:** the local RESIDE-6K copy at `C:\Users\Yuvika\Downloads\Dehazing_Project\RESIDE-6K`
  (train 6,000 hazy + 6,000 GT, test 1,000 + 1,000). Used read-only and not copied into the project.
  (`Downloads\archive (3).zip`, attached at first, turned out to be `framingham.csv`, which is unrelated, so it was not used.)
- **Manifest from Advi:** `shared/manifest.csv`, copied to `phase_results/manifest.csv`.
  SHA256 = `cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113`. 7,000 rows.
  Advi's version has an extra `scene_group` column, which groups near-duplicate GT scenes.
- **Verified** with `scripts/verify_manifest.py` → `results/yuvika/manifest_verification.json`:
  0 missing files, 0 GT hash mismatches. Splits: train 5,100 (5,086 groups) / val 900 (898 groups) / test 1,000 (550 groups).
  Zero scene-group or hash overlap between any pair of splits. Hazy and GT filenames are identical in every row.
  → **Yuvika's dataset matches Advi's manifest exactly.**
- **Working notebooks:** created with `scripts/build_yuvika_notebooks.py` from the untouched originals in `notebooks/original/`.
  Every change is marked `# [Yuvika]` in the notebook:
  - Both: ROOT now points to the local dataset; OUT is the project's `phase_results/`; the manifest SHA256 is printed at start.
  - 01: the 50 validation scenes are de-duplicated by `scene_group`, not `scene`, so near-duplicate scenes can't both be picked.
    Added a **B04/B10 statistics cell** with paired per-scene gains over the hazy input: mean, median, bootstrap 95% CI,
    % of scenes improved and Wilcoxon p for each exchange; a 1/2/3-level wavelet table; and, for each controlled
    condition, the best exchange plus how often each exchange is best per scene; then trend plots.
    The last cell copies everything to `results/yuvika/phase_1/`.
  - 02: the stress test now also records Re/Im FP16 overflow and the relative error vs FP32.
    Added an activation-range cell: real bottleneck features on 8 validation images, and a pure FP16 bottleneck forward pass.
    `train_variant` gained `accum`, `amp` (the bottleneck is kept in FP32), a benchmark mode, and logging of GPU / peak VRAM / time.
    Its defaults are still identical to the original. Added a 30-batch VRAM/speed benchmark for C02/C03/C06, and a guarded run cell for the 3 screening runs.
- **Environment:** a separate project venv `.venv` (CUDA PyTorch 2.14.0+cu126 + Jupyter) is being installed. The global
  CPU PyTorch is left untouched. Phase 1 runs on the CPU (global Python + nbclient).

### 2026-12-21 — Phase 1 done (B01–B11) → `reports/frequency_findings.md`
- Ran `01_frequency_analysis_yuvika.ipynb` on the CPU (global Python, kernel `journal-cpu`, ~5 min). Outputs are in the notebook,
  `phase_results/B_*`, and copies in `results/yuvika/phase_1/`.
- Headline (50 val scenes, hazy = 15.24 dB): swapping in the clear **wavelet LL1** → +22.7 dB; **Fourier amplitude** → +13.4 dB;
  phase or any high-frequency band → ≤ +0.2 dB. **Haze is a low-frequency degradation.**
- **Added B11** (matched budget, 25% of coefficients each): Fourier low band *complex* 39.97 dB ≥ wavelet LL1 37.98 dB ≫
  Fourier low band *amplitude-only* 28.29 dB. So the wavelet advantage is bandwidth, not localisation, and real haze also
  corrupts the **low-frequency phase**. With controlled haze: uniform haze = amplitude only; non-uniform haze also corrupts the phase.
- Controlled haze: the best oracle flips from Fourier amplitude (uniform) to LL1 (any spatial variation). First evidence that different
  haze conditions need different corrections. Caveats in the report: the uniform-haze amplitude result is exact by construction,
  and the constant LL1 gain comes from the affine haze model.
- Implication for Phase 2: amplitude-only gates (original, band3, stable3) can't fix the phase part. Watch C07 (phase3, Advi).

### 2026-12-21 — Numerical stability N01–N09 → `reports/numerical_stability_findings.md`
- Ran notebook 02's test cells on the GPU (kernel `journal-gpu`, `.venv`, PyTorch 2.14.0+cu126; works with driver 555.97).
- N01–N08: unnormalised+naive magnitude fails in 22/32 FP16 cases; **orthonormal + scaled magnitude 0/32**, ≤0.15% error.
- Activation ranges (untrained): unnormalised max magnitude 1,539 (magnitude² = 36× FP16 max); orthonormal 24.
- **N09 (added):** the PerConAI DFT export block in real FP16 → **100% NaN/Inf** at every scale (reproduces "goes dark").
  A new **StableDFTGate** (orthonormal DFT + scaled magnitude + pool-then-rescale + no inverse DFT; same weights) is
  exact in FP32 (3e-7) and **fully finite in FP16, ≤0.17% error up to magnitude 49k**. → Likely removes the need for FP32 pinning.
  Needs confirming on the trained checkpoint (Advi) and in TensorRT.
- Note: the earlier "pure FP16 forward" check in the activation cell was removed because it was not meaningful (the variants
  cast to FP32 internally, so it only raised dtype errors). N09 replaced it.

### 2026-12-21 — Training setup for C02 / C03 / C06
- 30-batch benchmark (`results/yuvika/C_train_benchmark.csv`): batch 4 in FP32 peaks at ~0.49–0.51 GB of VRAM, ~0.15–0.22 s/batch.
  → The 4 GB GPU is fine. **Used exactly the original notebook settings: batch 4, accumulation 1, FP32 (no AMP),** AdamW lr 1e-4,
  wd 1e-2, L1, seed 42, 5 epochs, best checkpoint by validation PSNR. These match Advi's unmodified `train_variant`
  (and, with no BatchNorm, are identical to batch 2 × accumulation 2).
- Training is switched on with the env var `YUVIKA_RUN_TRAINING=1` (the notebook's RUN flag reads it):
  `$env:YUVIKA_RUN_TRAINING=1; .venv\Scripts\python scripts\run_notebook.py notebooks\yuvika\02_fourier_yuvika.ipynb journal-gpu`
  Finished variants are skipped on re-run. Checkpoints: `phase_results/C_<variant>_seed42_5ep_l1/{best,last}.pt`.
- Training started 2026-12-21 (~19:30). ~6.5 min per epoch on the RTX 3050 (train + 900-image validation), peak VRAM ~0.56 GB.
  Note: in `history.csv` the `train_seconds` column is the full epoch wall time *including* validation (naming slip, harmless).

### 2026-12-21 — C02 / C03 / C06 screening runs done (seed 42, 5 epochs)
- Total ~69 min for the three runs (notebook 02 executed end-to-end with `YUVIKA_RUN_TRAINING=1`; no error cells).
- Best validation PSNR / SSIM: **C02 inverse_free 22.66 / 0.847 (epoch 4)** · C06 stable3 21.18 / 0.820 · C03 spatial 20.99 / 0.822.
- Paired over 900 val images: C02 − C03 = +1.67 dB [1.51, 1.83]; C06 − C03 = +0.19 dB; C02 − C06 = +1.48 dB
  (`results/yuvika/C_paired_comparison.csv`).
- Checked C06's learned gates on 32 val images: low/mid/high gains average 1.05 / 1.37 / 1.27, with min 0.105 and max 1.90,
  i.e. hitting the ±0.9 tanh bounds. The gate learns, but the bound may be limiting it.
- Caveat: single seed, short training, noisy curves. Seed-variance runs (43, 44) started next.
- Full table and requests for Advi: `reports/for_advi.md`.

### 2026-12-21 — Seed-variance runs started (seeds 43, 44)
- Why: the seed-42 differences between C02/C03/C06 need a training-variance estimate before anyone calls a winner
  (the plan says repeat with seeds 42/43/44).
- Executed notebooks are now kept under `notebooks/yuvika/runs/`:
  `01_frequency_analysis_yuvika_executed.ipynb`, `02_fourier_yuvika_seed42_executed.ipynb` (the seed-42 training run, with outputs),
  and `02_fourier_yuvika_seeds43_44.ipynb` (this run). `notebooks/yuvika/` holds the clean builder output.
- The builder no longer overwrites a notebook whose code hasn't changed (so executed outputs aren't wiped), and the run cell
  takes seeds from `YUVIKA_SEEDS` (default 42). Command:
  `$env:YUVIKA_RUN_TRAINING=1; $env:YUVIKA_SEEDS='43,44'; .venv\Scripts\python scripts\run_notebook.py notebooks\yuvika\runs\02_fourier_yuvika_seeds43_44.ipynb journal-gpu`
- Expected ~2.3 h on the RTX 3050. The notebook also re-runs the deterministic stress/N09 cells (same results).

### 2026-12-22 — Seed-variance runs done (seeds 43, 44) → three-seed result
- The run took ~4.2 h (slower than seed 42, because epochs slowed from ~4.3 to ~16 min mid-run, probably CPU throttling on battery/power-saver;
  the GPU itself was fine). No error cells. Notebook: `notebooks/yuvika/runs/02_fourier_yuvika_seeds43_44.ipynb`.
- Summarised with `scripts/summarize_seeds.py` → `results/yuvika/C_seed_runs.csv`, `C_seed_summary.csv`, `C_seed_paired.csv`.
- Best val PSNR, mean ± std over 3 seeds: **C02 22.52 ± 0.12** · C06 21.01 ± 0.30 · C03 20.87 ± 0.17.
- C02 − C03 = +1.65 dB [1.50, 1.80] (positive on all 3 seeds). C06 − C03 = +0.13 dB (sign flips on seed 43). C02 − C06 = +1.52 dB.
- **Decision input for the joint meeting:** keep a spectral gate (C02 ≫ spatial-only); C06 in its current form is out. Possible fixes
  (wider bound, combine with a channel gate) are listed in `reports/for_advi.md`. Compare against Advi's C04/C05/C07 next.

### 2026-12-22 (later): shared docs + a correction
- Made two Claude Docs: a findings doc to share with Advi ("SpectralRepNet V2: Yuvika's findings for Advi") and a private
  plain-language study guide ("My study guide: explaining my handoff to Advi").
- **Correction after re-reading the BandGate code:** C04/C05/C06/C07 learn a gain per band **and per channel**
  (gate outputs dim×bands), all bounded to 0.1–1.9 by `1+0.9·tanh`, starting at 1 (zero-init last layer). C04 and C06 differ
  only in FFT normalisation, which changes the gate's input scale and FP16 safety, not the output for the same gains.
  The original/C02 gate is a sigmoid (0–1) per channel applied equally to all frequencies. An earlier chat explanation saying
  C06 learns "3 numbers shared by every channel" was wrong; the findings doc was corrected.

## Phase 2b (started 2026-12-22): compensated stable gates (C06c, C07c, phase-off control)
Plan doc: "SpectralRepNet V2: where we stand and the plan forward" (Claude Doc). Matches Advi's D05 (backward vs compensated ortho)
and D06 (amplitude vs amplitude+phase, matched control).

**Why:** Advi's Phase 2 output showed C06 (stable3) lost 1.08 dB to C04 (band3) even though both use the same gate and bounds.
The only difference is the orthonormal FFT, which makes the gate's input log1p(|X|/sqrt(HW)) — 64x smaller at the 64x64 bottleneck.
So the old C06 result measured that missing scale, not normalisation. C07 (phase3) is built on C06 and inherits it.

**What I built** (`notebooks/yuvika/03_phase2b_yuvika.ipynb`, made by `scripts/build_yuvika_notebooks.py`; setup/model/train cells
copied unchanged from notebook 02):
- `CompBandGate`: ortho FFT; gate input log1p(sqrt(HW)·|X_ortho|) computed as log(sqrt(HW)) + log(|X_ortho| + 1/sqrt(HW)) so the large
  number is never formed; |X| via scaled magnitude a·sqrt((re/a)²+(im/a)²).
- Variants: `stable3c` (C06c), `phase3c` (C07c = C06c + bounded phase rotation), `phase3c_off` (C07c with the rotation switched off:
  same parameters and identical initial weights → isolates phase).

**Checks** (`results/yuvika/phase_2b/`, executed notebook `notebooks/yuvika/runs/03_phase2b_checks.ipynb`):
- `D05_equivalence.csv` (random gate weights, 8 val images): C06c vs C04 with the same weights → max output diff 2.5e-5 on outputs up to
  0.34, relative gradient diff 7.8e-7 (float32 rounding). Old C06 vs C04 → 7.6e-3 output diff (300x larger: the Phase 2 bug).
  phase3c_off vs C06c with the same amplitude weights → identical (0.0).
- `D05_init_match.csv`: band3 vs stable3c, stable3 vs stable3c, and phase3c vs phase3c_off start from identical weights at the same seed.
- `D05_fp16_gate_input.csv` (real bottleneck features ×1/4/16/32, Re/Im in FP16): C04's gate input overflows on 0.02–0.79% of
  coefficients; C06c's has 0 non-finite values, max error 0.004–0.007 in log units. (Emulation, not TensorRT.)

**Training** (shared protocol: batch 4, FP32, L1, AdamW 1e-4/1e-2, 5 epochs, seeds 42/43/44), started 2026-12-22 in the background:
`YUVIKA_RUN_TRAINING=1 YUVIKA_SEEDS=42,43,44 .venv/Scripts/python scripts/run_notebook.py notebooks/yuvika/runs/03_phase2b_training.ipynb journal-gpu`
Log: `results/yuvika/phase_2b_training_log.txt`. Runs land in `phase_results/C_{stable3c,phase3c,phase3c_off}_seed*_5ep_l1`.
Comparisons to make when done: C06c vs old C06 (same init: pure effect of the fix), C06c vs C04 (Advi's batch-4 re-run),
C07c vs phase3c_off (phase effect).
- **First training attempt failed at batch 1 (non-finite loss).** Cause: in `safe_mag`, an all-zero feature channel (common after ReLU)
  gives sqrt(0), whose gradient is infinite → NaN. Fix: clamp (re/a)²+(im/a)² at 1 before the sqrt (it is always in [1,2] when a>0, so
  values are unchanged). Added a check row "all-zero channels: gradients finite" to `D05_equivalence.csv` (passes). The failed run
  folder (config only) was deleted and training restarted.
