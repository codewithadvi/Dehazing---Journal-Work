# Phase 2 — Numerical stability of the spectral bottleneck (Yuvika, N01–N09)

**Notebook:** `notebooks/yuvika/02_fourier_yuvika.ipynb` (stress-test, activation-range and N09 cells; executed on the RTX 3050, PyTorch 2.14.0+cu126)
**Files:** `results/yuvika/numerical_stability/` → `C_stress.csv`, `C_activation_ranges.csv`, `C_fp16_dft_blocks.csv`
**Date:** 2026-12-21

FP16 largest finite value = 65,504. A magnitude computed as `sqrt(re² + im²)` overflows once |re| or |im| > 256,
even though the magnitude itself would fit. That is the "FP16 goes dark" mechanism from PerConAI.

## 1. Synthetic stress test (N01–N08)

FFT computed in FP32, then Re/Im stored in FP16 and the magnitude computed in FP16 (an emulation, not TensorRT).
32 cases per row: feature size 16/32/64/128 × activation scale 0.1/1/4/16 × constant or random input.

| FFT normalisation | Magnitude | Cases with Inf/NaN | Worst relative error (finite) | Why it fails |
|---|---|---|---|---|
| unnormalised (`backward`, the original model) | naive | **22 / 32** | 0.12% | squares of large coefficients overflow |
| unnormalised | scaled | 3 / 32 | 0.15% | the DC coefficient itself > 65,504 (constant input, side² × scale ≥ 65,536) |
| orthonormal (`ortho`) | naive | 6 / 32 | 1.1% | squares overflow when side × scale > 256 (constant inputs only) |
| **orthonormal** | **scaled** | **0 / 32** | **0.15%** | — |
| forward-normalised | naive | 0 / 32 | **2.9%** | tiny coefficients lose precision (FP16 underflow) |
| forward-normalised | scaled | 0 / 32 | 0.15% | — |

→ **Orthonormal + scaled magnitude is the only combination with no failures and full precision.** Forward normalisation
avoids overflow but trades it for precision loss on small coefficients. Normalisation alone (ortho/naive) isn't enough.

## 2. Real activation ranges (untrained bottleneck, 8 validation images)

| | max \|Re/Im\| | max magnitude | max magnitude² |
|---|---|---|---|
| unnormalised FFT | 1,539 | 1,539 | 2.37 M (**36× the FP16 max**) |
| orthonormal FFT | 24 | 24 | 578 (safe) |

These are *untrained* weights. PerConAI reported coefficients of ~7,000 for the trained model, so the real margin is worse.
N09 covers that by scaling the features up to 32×.

## 3. N09 — real FP16 execution of the deployable gate (main result)

Both blocks load the same weights (`strict=True`). Reference = the original `torch.fft` block in FP32.
Feature scale k multiplies the real bottleneck features (k = 4 ≈ the trained-model range reported in PerConAI).

| k | max FFT magnitude | PerConAI DFT block, FP32 | PerConAI DFT block, **FP16** | Stable rewrite, FP32 | Stable rewrite, **FP16** |
|---|---|---|---|---|---|
| 1 | 1,539 | exact (6e-7) | **100% NaN/Inf** | exact (3e-7) | finite, 0.09% error |
| 4 | 6,156 | exact | **100% NaN/Inf** | exact | finite, 0.10% |
| 16 | 24,624 | exact | **100% NaN/Inf** | exact | finite, 0.11% |
| 32 | 49,247 | exact | **100% NaN/Inf** | exact | finite, 0.17% |

(error = max absolute error / max absolute reference output)

**Stable rewrite (`StableDFTGate`, defined in the N09 cell):**
1. orthonormal DFT matrices (÷√H, ÷√W);
2. scaled magnitude `a·sqrt((re/a)² + (im/a)²)`, with a = max(|re|, |im|);
3. average-pool *first*, then multiply by √(HW). Pooling is linear, so the gate receives exactly the original value;
4. no inverse DFT: the gate is a single scalar per channel, so `irfft2(g·X) = g·x` (the same idea as C02 inverse_free).

**Findings**
- The PerConAI export block fails completely in FP16 even with untrained weights. This reproduces the "goes dark" failure.
- The rewrite matches the original exactly in FP32 and runs fully finite in FP16, with ≤0.17% error up to magnitudes
  of ~49,000. It also drops the inverse DFT (two fewer large matmuls).
- **Implication:** the V1 spectral bottleneck can probably run in FP16 **without FP32 pinning**, with no retraining.
  This is a direct, architecture-level fix for the PerConAI limitation.

## 4. Limitations / next steps
- Tested on the bottleneck block alone, with untrained weights scaled up, on PyTorch CUDA FP16. **Not yet** tested:
  (a) the trained AVSS checkpoint (Advi has it; swap `StableDFTGate` into the full model and compare FP32 vs FP16 PSNR on validation),
  (b) ONNX export + TensorRT FP16 engine, (c) the Jetson.
- The pooled gate input (mean magnitude × √HW) is the original value and must itself stay below 65,504. It does here,
  but for very large trained activations it should be checked, or the first 1×1 conv rescaled.
- Ask Advi to add `StableDFTGate` as an extra variant in her `A_equivalence` table on the real checkpoint.
