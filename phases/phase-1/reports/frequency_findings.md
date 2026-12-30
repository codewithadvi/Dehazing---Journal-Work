# Phase 1 — Frequency analysis of haze (Yuvika)

**Notebook:** `notebooks/yuvika/01_frequency_analysis_yuvika.ipynb` (executed, outputs saved inside)
**Data:** 50 distinct validation scenes (de-duplicated by `scene_group`) from Advi's manifest
(SHA256 `cc8c99a3…f113`), at 256×256, seed 42. The scene list is in `results/yuvika/phase_1/run_info.json`.
**All CSVs/plots:** `results/yuvika/phase_1/`
**Date:** 2026-12-21

> **Important:** every experiment here is an *oracle*. It copies part of the **clear** (ground-truth) image into the hazy one
> to see *where* the haze damage lives. None of these are dehazing methods, and they must never be reported as such.
> They tell us what a learned expert needs to be able to correct.

PSNR gain = PSNR(exchanged image) − PSNR(hazy image), paired per scene. The hazy input averages **15.24 dB / SSIM 0.751**.

---

## 1. Real RESIDE-6K haze (B01–B07)

| Exchange (clear part copied in) | Mean gain (dB) | 95% CI | Scenes improved | ΔSSIM |
|---|---|---|---|---|
| Wavelet LL, level 1 (B01) | **+22.74** | 21.92 – 23.61 | 100% | +0.222 |
| Wavelet LL, level 2 | +18.45 | 17.63 – 19.30 | 100% | +0.183 |
| Wavelet LL, level 3 | +15.70 | 14.86 – 16.54 | 100% | +0.138 |
| Fourier amplitude, all frequencies (B05) | +13.44 | 12.38 – 14.49 | 100% | +0.102 |
| Fourier amplitude, low band r<0.1 (B07) | +12.03 | 11.19 – 12.89 | 100% | +0.075 |
| Fourier phase (B06) | +0.19 | 0.15 – 0.23 | 100% | −0.000 |
| Wavelet high bands, 3 levels (B02/B04) | +0.16 | 0.13 – 0.19 | 100% | +0.037 |
| Fourier amplitude, mid band (B07) | +0.05 | 0.04 – 0.06 | 96% | −0.015 |
| Wavelet high bands, level 1 (B02) | +0.03 | 0.03 – 0.04 | 100% | +0.017 |
| Single LH / HL / HH (B03) | +0.015 / +0.012 / +0.002 | — | 100% | ≤ +0.009 |
| Fourier amplitude, high band (B07) | +0.01 | 0.01 – 0.02 | 96% | −0.002 |

(Wilcoxon signed-rank p < 1e-6 for every row. Full table: `B_paired_stats.csv`.)

**Findings**
1. **Haze is almost entirely a low-frequency degradation.** Replacing only the level-1 LL band (¼ of the coefficients)
   restores 15.2 → 38.0 dB. Replacing all the high-frequency detail bands gains only 0.03–0.16 dB.
2. **Across wavelet levels (B04):** the deeper the swapped LL (LL1 > LL2 > LL3), the smaller the gain. That's because a deeper
   LL leaves more of the hazy mid-frequencies in place. The damage spans low *and* lower-mid frequencies, not only the DC/very coarse part.
3. **Among single detail bands (B03)**, LH > HL > HH (diagonal band smallest). All three are negligible in absolute terms.
4. **Fourier phase on its own carries little haze information** (+0.19 dB), while amplitude carries a lot (+13.4 dB).

## 2. Matched-budget check (B11, added by Yuvika)

The table above is not a fair wavelet-vs-Fourier comparison: LL1 swaps 25% of the coefficients, `amp_low` about 3%.
B11 swaps a Fourier low-pass box with the same 25% share (|fx|,|fy| < 0.25), either **amplitude only** or **complex
(amplitude + phase)**. File: `B_matched_budget.csv`.

| Condition | hazy | Wavelet LL1 | Fourier box, amplitude only | Fourier box, complex |
|---|---|---|---|---|
| Real RESIDE-6K (50 scenes) | 15.24 | 37.98 | 28.29 | **39.97** |
| Controlled t=0.2, uniform | 7.74 | 32.16 | 34.03 | 34.03 |
| Controlled t=0.2, non-uniform (±0.15) | 7.71 | 32.15 | **21.69** | 33.99 |
| Controlled t=0.8, uniform | 19.78 | 44.20 | 46.03 | 46.03 |
| Controlled t=0.8, non-uniform (±0.15) | 19.23 | 43.69 | **29.84** | 45.43 |

**Findings**
5. **At equal budget, the Fourier low band (complex) is as good as or better than wavelet LL1.** So the wavelet's
   advantage in section 1 came from swapping *more* coefficients (and the phase), **not** from spatial localisation.
   (The Haar LL is a less sharp low-pass than the box, which explains its small deficit.)
6. **Uniform haze only scales amplitudes; non-uniform haze also corrupts the low-frequency phase.** With uniform haze, amplitude-only
   = complex. As soon as transmission varies across the image, amplitude-only drops by 12–16 dB, while the complex swap barely moves.
7. **Real RESIDE-6K haze behaves like the non-uniform case.** Amplitude-only recovers 28.3 dB vs 40.0 dB for complex:
   about 12 dB of the damage sits in the low-frequency phase.

## 3. Controlled haze (B08–B09)

16 conditions per scene: mean transmission t ∈ {0.2, 0.4, 0.6, 0.8} × spatial variation ∈ {0, 0.05, 0.10, 0.15}
(one smooth sinusoidal transmission pattern, airlight 0.9). Files: `B_controlled.csv`, `B_controlled_stats.csv`,
`B_best_counts.csv`, heatmaps `B_<exchange>.png`, trends `B_trends.png`.

| | variation 0 | 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|
| Best oracle (all t) | Fourier amplitude (50/50 scenes) | LL1 (35–48 of 50) | LL1 (48–50 of 50) | LL1 (50/50) |
| Fourier amplitude gain, t=0.8 | (exact, see caveat) | +19.3 | +13.8 | +10.8 |
| Phase gain, t=0.8 | 0.00 | +0.05 | +0.18 | +0.38 |

8. **Which oracle wins depends on the type of haze.** Global Fourier amplitude wins for uniform haze; wavelet LL1 wins as soon as
   the haze is uneven. Amplitude gains fall steadily as the variation grows, and phase gains grow, most of all for light haze (t=0.8).
   This is the first evidence that *different haze conditions need different corrections*, the premise of the adaptive-routing idea.
9. Combined with finding 5, the precise statement is: **uniform haze → a global amplitude gain suffices; non-uniform
   haze → the correction must also act on the phase / be spatially varying** (a complex Fourier correction, or a spatial/wavelet expert).

### Caveats on the controlled results (must be stated in the paper)
- With variation 0, the hazy image is exactly `t·clear + A(1−t)`. Its Fourier amplitude is `t·|clear|` (except DC) and its
  phase is unchanged, so the amplitude swap recovers the image **exactly** (gain >100 dB, capped by the numerical floor).
  That is a property of the synthetic model, not an experimental discovery.
- The LL1 gain (~24.4 dB) is constant across all 16 conditions for the same reason: the haze model is affine, so the ratio of
  errors doesn't depend on t. Absolute PSNR (`B_summary.csv`) is the more informative view there.
- Only one smooth, low-frequency transmission pattern (one sinusoidal period) was tested. It's controlled transmission,
  **not measured depth**. Real depth-driven haze has sharper transmission edges; that's a planned follow-up.

## 4. What this means for Phase 2 and the experts

| Design question | Evidence | Implication |
|---|---|---|
| Should the Fourier expert focus on low frequencies? | Findings 1, 2, 5 | Yes. A 3-band gate (C04/C06) should give its low band the most capacity. High-band gains should stay near 1. |
| Is an amplitude-only (real-gain) gate enough? | Findings 6, 7 | **No, not for real or non-uniform haze.** The original block, band3 and stable3 only scale amplitudes. **C07 (phase3)** or a spatial path is needed for the remaining ~12 dB. Watch whether C07 beats C04/C06 in Advi's runs. |
| Does the wavelet expert add something Fourier can't? | Finding 5 | Not through localisation per se, at matched budget. Its case must rest on efficiency, FP16 safety (no large DFT coefficients) or learned behaviour, not on this oracle. |
| Is adaptive routing justified? | Finding 8 | Weak-to-moderate support: the best correction changes with haze uniformity. Still needs the Phase 4 route experiments with *learned* experts. |

## 5. Not done / follow-ups
- Haze with depth-like transmission (sharp edges), and real non-uniform data (NH-HAZE), to check that findings 6–8 hold.
- Phase-only swap restricted to the low band at matched budget (to separate the phase contribution more cleanly).
- These are oracle results only. Whether a *learned* bottleneck can exploit them is decided by the Phase 2 training runs.
