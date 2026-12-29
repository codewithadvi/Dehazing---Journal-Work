# Handoff to Advi — Yuvika's Phase 1 + Phase 2 share (2026-12-21)

Full detail is in `YUVIKA_WORKLOG.md`, `reports/frequency_findings.md` and `reports/numerical_stability_findings.md`.
Everything to send is in `results/yuvika/` (no checkpoints; ask if you want `best.pt` files).

## 1. Your manifest checks out on my machine
SHA256 `cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113`. All 7,000 files present, all GT hashes match,
splits 5,100 / 900 / 1,000, zero scene-group or hash overlap (`results/yuvika/manifest_verification.json`).

## 2. Phase 1 in five lines
1. Haze is a **low-frequency** degradation: the clear wavelet LL1 swapped in → +22.7 dB; any high band → ≤ +0.2 dB.
2. At a **matched budget** (25% of coefficients), a Fourier low-band complex swap (40.0 dB) ≥ wavelet LL1 (38.0 dB), and
   **amplitude-only drops to 28.3 dB**. Real haze also corrupts the **low-frequency phase**.
3. Uniform synthetic haze = amplitude-only damage. Any spatial variation in transmission → phase damage too, and the best oracle flips
   from Fourier amplitude to LL1.
4. ⇒ Amplitude-only gates (original, band3/C04, band8/C05, stable3/C06) can't correct the phase part. **C07 (phase3) is the
   variant to watch** in your runs.
5. Caveats: oracle only; one smooth transmission pattern; uniform-haze amplitude result is exact by construction.

## 3. Numerical stability in three lines
1. Orthonormal FFT + scaled magnitude is the only combination with 0/32 FP16 failures in the stress test.
2. The PerConAI DFT export block run in real FP16 gives 100% NaN/Inf (reproduces "goes dark").
3. **New `StableDFTGate`** (in notebook 02, N09 cell): same weights, exact in FP32, fully finite in FP16 (≤0.17% error).
   It may remove the need for FP32 pinning with **no retraining**.

## 4. Requests for you
- [ ] Add `StableDFTGate(128, SIZE//4, SIZE//4)` as an extra variant in your `A_equivalence` cell (it loads your checkpoint with
      `strict=True` via `swap`). Then compare FP32 vs `.half()` validation PSNR on the **trained** model. This is the key confirmation.
- [ ] Training settings check: I used your notebook's original `train_variant` defaults (batch 4, no accumulation, FP32, L1,
      AdamW 1e-4, seed 42, 5 epochs). The model has **no BatchNorm**, so batch 4 = batch 2 × accumulation 2 exactly. Please use the same,
      or tell me what you used, so C01–C07 are comparable.
- [ ] Send me your `C_original`, `C_band3`, `C_band8`, `C_phase3` `history.csv` + `config.json` so we can build one comparison table.

## 5. My training results (C02 / C03 / C06, 5 epochs, best validation epoch)
Settings: batch 4, accumulation 1, FP32, L1, AdamW 1e-4 / wd 1e-2, seed 42, 5 epochs, RTX 3050 (~4.4 min/epoch incl. validation, ≤0.57 GB VRAM).
Validation = the 900 `val` images of your manifest. Best epoch by validation PSNR.

| Run | Params | Best epoch | Val PSNR | Val SSIM | PSNR by epoch 1→5 |
|---|---|---|---|---|---|
| **C02 inverse_free** | 377,971 | 4 | **22.66** | **0.847** | 20.32 / 20.37 / 22.09 / 22.66 / 22.63 |
| C06 stable3 | 386,419 | 5 | 21.18 | 0.820 | 20.28 / 20.08 / 20.56 / 20.42 / 21.18 |
| C03 spatial | 373,731 | 5 | 20.99 | 0.822 | 20.26 / 20.04 / 20.53 / 20.32 / 20.99 |

Paired per-image differences (900 val images, `results/yuvika/C_paired_comparison.csv`):
C02 − C03 = **+1.67 dB** [1.51, 1.83], better on 76% of images; C06 − C03 = +0.19 dB [0.12, 0.26]; C02 − C06 = +1.48 dB [1.34, 1.62].

Reading (provisional):
- The spectral channel gate (C02 = the original model's function, without the inverse FFT) clearly helps over spatial-only at this budget.
- The normalised 3-band gate (C06) is barely better than spatial-only. Its learned band gains are **not** dead (low ≈1.05, mid ≈1.37,
  high ≈1.27 on average), but some reach the hard bounds 0.1 / 1.9. **The ±0.9 tanh bound looks binding.** Worth a wider bound or
  a different init before writing C06 off.
- Caveats: 1 seed, 5 epochs, curves still rising and noisy (±0.5 dB epoch-to-epoch). The CIs reflect image sampling only, **not
  training-seed variance**. Seeds 43 and 44 were run to measure that; see below.

### Three-seed result (seeds 42 / 43 / 44, finished 2026-12-22)
`results/yuvika/C_seed_runs.csv`, `C_seed_summary.csv`, `C_seed_paired.csv` (made by `scripts/summarize_seeds.py`).

| Run | Best val PSNR per seed (42 / 43 / 44) | Mean ± std | SSIM mean |
|---|---|---|---|
| **C02 inverse_free** | 22.66 / 22.46 / 22.45 | **22.52 ± 0.12** | **0.840** |
| C06 stable3 | 21.18 / 20.66 / 21.18 | 21.01 ± 0.30 | 0.815 |
| C03 spatial | 20.99 / 20.67 / 20.96 | 20.87 ± 0.17 | 0.817 |

Paired per-image differences (per seed, and on the seed-averaged per-image PSNR with a 95% bootstrap CI over the 900 images):

| Comparison | seed 42 | seed 43 | seed 44 | seed-averaged | images better | same sign every seed |
|---|---|---|---|---|---|---|
| C02 − C03 | +1.67 | +1.78 | +1.49 | **+1.65** [1.50, 1.80] | 79% | yes |
| C06 − C03 | +0.19 | −0.02 | +0.22 | +0.13 [0.09, 0.18] | 54% | **no** |
| C02 − C06 | +1.48 | +1.80 | +1.27 | **+1.52** [1.38, 1.64] | 80% | yes |

**Conclusions at the 5-epoch screening budget**
- **The spectral channel gate helps, robustly:** C02 beats spatial-only by ~1.65 dB on every seed (about 10× the seed std).
  So the Fourier bottleneck is earning its place; dropping it is not an option.
- **C06 (normalised, bounded 3-band gate) does not beat spatial-only reliably** (+0.13 dB on average, negative on seed 43) and is
  ~1.5 dB behind C02 on every seed. In its current form it is **not** a candidate. Before discarding the idea, test
  (a) a wider gain bound than ±0.9, (b) adding C02's channel gate alongside the band gains. Your C04 (same gate, unnormalised)
  tells us whether the normalisation or the band design is the problem.
- Remember C02 is functionally the original model, so this also means none of my variants improves on the original yet.
  The candidates for improvement are on your side (C04/C05/C07). Phase 1 points at C07.
- Still a short budget: the plan's 20–30-epoch runs of the finalists (yours) are needed before any final claim.
