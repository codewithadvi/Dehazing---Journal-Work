# Phases 3 and 4: what happened, what we learned, what to do next (2026-12-26)

Data: Advi's 45 runs (15 designs x seeds 42/43/44, 5 epochs, batch 4, RTX 5050), all validated. Scores are PSNR on the 900 validation images.
Test split not used. These are 5-epoch screening results. S = spatial conv, F = Fourier gate (C02's), W = wavelet (LL only).

## 1. Scores

| Design | PSNR (dB), mean ± seed SD | Parameters |
|---|---|---|
| S→W→F | **22.92 ± 0.13** | 525,555 |
| S→F→W | 22.89 ± 0.21 | 525,555 |
| W→S→F | 22.87 ± 0.15 | 525,555 |
| F→W→S | 22.69 ± 0.23 | 525,555 |
| W→F→S | 22.66 ± 0.40 | 525,555 |
| **F alone** | 22.65 ± 0.31 | **230,387** |
| F→S→W | 22.64 ± 0.23 | 525,555 |
| F+W | 22.61 ± 0.16 | |
| S+F (= C02, the baseline) | 22.51 ± 0.17 | 377,971 |
| S+F+W | 22.50 ± 0.22 | 525,555 |
| W alone (LL / LL+all bands / LL-guided) | 21.05 / 21.02 / 21.03 | |
| S+W | 21.04 ± 0.19 | |
| S alone | 20.87 ± 0.18 | 373,731 |

## 2. Conclusions with numbers (95% CI, seed-averaged, paired per image)

1. **The Fourier gate does most of the work.** F alone beats S alone by 1.78 dB [1.61, 1.96] and W alone by 1.61 [1.44, 1.77], on every seed.
2. **Adding S or W beside F does not help.** S+F − F = −0.14 [−0.23, −0.05]; F+W − F = −0.05 [−0.12, 0.03]; S+F+W − F = −0.16 [−0.25, −0.06].
   F alone also has 39% fewer parameters than C02.
3. **Applying experts one after another does help.** Mean of 6 orders − S+F+W = +0.28 [0.21, 0.35], every seed.
   S→W→F − F alone = +0.26 [0.19, 0.34], every seed. (S→W→F was picked after seeing the scores; the top three orders are nearly tied.)
4. **The wavelet variant does not matter:** the three differ by under 0.03 dB. Keep the smallest, W-wll.
5. **Gate B FAILS** (rule fixed before Phase 3: mixed oracle ≥ 0.3 dB above the same-expert oracle).
   Best of S/F/W per image = 23.09 dB; best of three F runs per image = 23.48 dB. Difference **−0.40 dB [−0.46, −0.33]**.
6. **Ceiling for whole-image routing between separately trained S, F, W: 0.31 dB [0.25, 0.37]** with a perfect chooser. F is the best expert on 73% of images.

## 3. Is dynamic routing possible / needed?

Possible: yes, it can be built, and our router learns routing on a synthetic task that needs it (section 5).
Needed: **not supported by the evidence so far.** The agreed rule said to stop here (Gate B fail → no routing claim).
Phase 5 is therefore a direct final test, added after Gate B failed, and the paper must say so. An oracle on separately trained
models is only indirect evidence; Phase 5 trains the router jointly with the experts.

## 4. What must be shown to claim routing (rule fixed before training)

All three, for the same router:
1. beats the same model with fixed weights by ≥ 0.2 dB, 98.75% CI above 0, on every seed;
2. beats S→W→F by ≥ 0.2 dB, 98.75% CI above 0, on every seed;
3. its own weights beat both its average weights and another image's weights, CI above 0, on every seed.
A pass must then be confirmed at 30 epochs. A fail means "not needed at this budget", not "impossible".

## 5. A gap found in our own argument

F is the only expert that passes its input straight through (g·x); S and W replace it. So "F is essential" could mean
"a channel gate / skip path is essential", not "Fourier is essential". Phase 5 adds controls: no bottleneck, the same gate reading a plain
spatial average, and S→W→(that gate). **Until these are in, do not write that the gain comes from the Fourier domain.**

## 6. Next steps

| # | Who | What | Time |
|---|---|---|---|
| 1 | Advi | `advi_phase5_router_test.ipynb` (27 runs) → send zip | ~5 h |
| 2 | Advi | `advi_finalists_30ep.ipynb` (12 runs) → send zip | ~12 h |
| 3 | Yuvika | validate both zips, record the verdict | after each |
| 4 | Both | freeze the final design from the 30-epoch validation scores | |
| 5 | Both | deployment (FP16, ONNX/TensorRT, Jetson), then open the test split once | |

Files: `results/yuvika/phase_3/` (`all_expert_designs`, `paired`, `gate_B`), script `scripts/phase3_gate_b.py`; Phase 4 in `results/yuvika/phase_4/`.
