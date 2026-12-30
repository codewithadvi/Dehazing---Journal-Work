# SpectralRepNet V2 | Complete research handoff

**Snapshot: 30 December 2026 | Researchers: Advithiya (Advi) Duddu and Yuvika**

Purpose: a self-contained, condensed memory of our entire dehazing journal project, from the original AVSS/PeRConAI work to the completed Phase 5 and planned follow-ups. Attach this file to a fresh chat to continue. Keep original code, checkpoints, dataset, and CSVs separately. Do not treat preliminary findings or proposed experiments as final paper claims.

## 0. Current project status, in one page

| Stage | Status and finding |
|---|---|
| AVSS historical V1 | Accepted; lightweight RepVGG encoder-decoder + spectral channel gate. RESIDE-6K test 25.03 dB / .9315 SSIM; .38M params; 244 FPS desktop, 80 FPS Jetson Nano |
| PeRConAI prior work | DFT-based ONNX/TensorRT export on Jetson Orin Nano Super; default FP16 failed, pinning bottleneck FP32 fixed quality; calibrated INT8 faster |
| Phase 0 | Complete; frozen audited dataset; same-weight equivalence, eliminate redundant inverse FFT, fresh L1 baseline |
| Phase 1 (Yuvika) | Complete; GT oracle shows low/coarse information useful, phase matters jointly in nonuniform haze, complex Fourier matches/beats wavelet LL at comparable coefficient budget |
| Phase 2 | Complete, audited; C02 inverse-free best in initial single-seed screen (22.851524 dB). More bands didn't help; initial experiment confounded |
| Phase 2b | Complete; corrected gate normalization and controls, 3 seeds. C02 chosen as Fourier expert; stable DFT on trained checkpoint succeeds in actual PyTorch FP16 |
| Phase 3 | Complete; F-only bottleneck 22.652 dB, 230387 params; W-wll selected among close wavelet alternatives |
| Phase 4 | Complete; S→W→F best mean fixed sequence, 22.916 dB, 525555 params; F-only stronger than tested parallel mixtures; oracle indicates some per-image headroom |
| Phase 5 | All 27 training runs and 12 corrected swap tests complete; R_seq_region 22.992 vs R_seq_fixed 22.960, +.032 dB, one seed negative; learned adaptive weights matter but fail predeclared practical improvement gate |
| 30ep finalists | Claude notebook supplied, inspected; 4 fixed designs, 3 seeds, 30 epochs; NO longer-training results reported |
| Next work | Evaluation-only haze specialization using existing checkpoints; matched 30ep fixed/region routers if pursuing routing claim; omitted two-expert sequence tests; final selection, loss, external data and deployment |

Our original hypothesis was that haze type can inform selection, order and early stopping of spatial, Fourier and wavelet experts. **Phase 5 only tested soft input-dependent weighting, not dynamic order, conditional execution or physics-aware routing.** Negative result is for tested routers at 5 epochs, not all possible adaptive mechanisms.

Current leading directions: (1) very lightweight F-only model (39% fewer trainable parameters than V1), (2) fixed S-W-F quality-vs-compute candidate, (3) stable numerical reformulation of V1 spectral gating. Final architecture, novelty and Transactions readiness remain undecided.

Advi prefers intuitive explanations from first principles and graduate-level scientific depth, exact steps/cells, clear priorities, no emojis or em dashes. Avoid overwhelming with unrelated options. Do not rerun complete experiments. Keep experimental variables and split fixed.

## 1. Origins, objective and original research plan

### 1.1 AVSS 2026 historical paper

File: avssfianal(2).pdf (also avssfianal.pdf). Title: *SpectralRepNet: Real-Time Image Dehazing for Edge Surveillance via Structural Reparameterization and Spectral Frequency Gating*. IEEE AVSS 2026 accepted, CORE B as reported. Objective: practical single-image dehazing front-end for surveillance/edge cameras, rather than absolute best PSNR.

Historical reported metrics:
- RESIDE-6K 25.03 dB PSNR / .9315 SSIM, .38M params (actual code 377,971 unfused), 4.48 GFLOPs at 256×256.
- Desktop 5.10 ms / 196.2 FPS multi-branch, fused 4.09 ms /244.4 FPS, 19.7% latency reduction. Old Jetson Nano PyTorch 80 FPS, mean 12.50ms P99 16.50ms, 20 warmups and 200 measured passes. Different hardware from later Orin Nano Super.
- Historical training 50 epochs, batch8, AdamW LR4e-4 weight decay1e-2, composite objective. Real-haze fine-tuning 15epochs LR5e-6 using 20% RESIDE replay per epoch, reported I-HAZE 15.97/.7454 and O-HAZE 16.56/.7436. Audit real splits before using as clean test results.
- Historical component ablation (10 epochs): A U-Net21.59/.8737, B RepVGG21.23/.8684, C +spectral21.87/.8857, D +full loss23.47/.9113. Edge Preservation Index example .9829 (Sobel magnitude Pearson correlation; not necessarily dataset-wide).
- Downstream YOLOv8n: RESIDE 500-image proxy detection count4.44→5.16 per image, 237 improved; actual labeled RTTS (4322 images, five classes) mAP50 raw .3736, dehazed .3529, real-haze fine-tuned .3566. **Real detection fell**, though fine-tune partly recovered. Counts can include false positives; an open weakness for journal.
- Review risks: independently sorted pairs/modulo indexing, evaluation used for model selection, best vs last ambiguity, potential real-haze training/test overlap, unused fusion branches. Risks to audit, not proof all previous results invalid.

### 1.2 Prior PeRConAI deployment paper

File final PERCON(1).pdf. Title: *When FP16 Goes Dark: Mixed-Precision Deployment and Energy Profiling of Spectral Dehazing at the Edge*. Architectural model unchanged, deployment work. Submission shared; acceptance status not established here.

FFT operator export issues led to separable real DFT matrix multiplications. Naive squared magnitude overflowed FP16, silent black output; pin spectral bottleneck FP32, remaining layers reduced precision. INT8 calibration improves quality. These findings already belong to prior work.

At MAXN SUPER, Jetson Orin Nano Super, 256×256 batch1:
| Engine | FPS | Mean ms | P99 ms | board W | mJ/frame | dynamic mJ/frame | engine MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 162 | 6.31 | 10.33 | 16.1 | 99 | 64.2 | 2.0 |
| FP16 pinned | 271 | 3.82 | 6.14 | 18.6 | 69 | 47.6 | 1.6 |
| Calibrated INT8 | 310 | 3.32 | 3.33 | 15.6 | 50 | 31.9 | 1.5 |
| Placeholder INT8 | 284 | 3.61 | 5.85 | 17.1 | 60 | n/a | 1.5 |

- Dataset-level GT restoration on 1000 RESIDE test images: FP32 25.10/.9711, pinned FP16 25.09/.9710, calibrated INT8 24.84/.9692. 0.07 dB vs PyTorch attributed to preprocessing. Reconcile SSIM discrepancy vs AVSS .9315. Uncalibrated 17.8 dB is engine-vs-FP32 on ONE example, not dataset-level GT PSNR.
- FP16 pinned FPS MAXN/25W/15W 271/219/241, mJ/frame69/77/46. INT8 310/321/315, 50/48/32 mJ/frame (last two profiles CV>13% after reboot). 201 calibration images, 25s measurements unless flagged, assumed idle5.7W, 5-minute stress test at15W FP32 no throttling reported.
- Desktop fake quant: W8A8 24.80, W6A6 22.27, W4A4 16.95, W3A3 9.91 vs25.03 FP32. Most sensitive 4-bit layers final and first encoder.
- These speeds are not current V2 results. Stable pure-half new implementation and actual Jetson gains must be established separately.

### 1.3 Original journal plan and subsequent direction

Initially considered spatial-frequency-wavelet network, haze-aware selection/order/early exit, RepVGG efficiency, multi-scale wavelet decomposition, optional Mamba/SSM for global context, transmission map/atmospheric-scattering-grounded routing, better reconstruction/perceptual/frequency/edge/color/physics losses, distillation, channels/backbone/activation ablations, mixed precision/quantization, target-device evaluation, real haze/downstream generalization. Earlier pipeline PNG captured a hypothesis. **Image-only first** chosen over video because manageable scope; future video would require temporal consistency, alignment, flicker evaluation, video-specific datasets. Do not implement every idea as a package before evidence.

Physics-guided dynamic routing idea: estimate severity/spatial variation from input, decide which domain operations are most useful, possibly choose their sequence and execute only necessary steps; compare fixed strategies under real cost budget. Maintain existing encoder/decoder initially to isolate bottleneck. Research should determine if routing is needed, not assume it.

Earlier literature discussion (candidate topics/names, not all bibliographically verified here): AOD-Net, GridDehazeNet, FFA-Net, DehazeFormer, Dehamer, FFTFormer, TCL-Net (ACCV 2024), SFIR, EENet, amplitude/phase disentanglement papers, FrDiff/frequency diffusion, Wavelet U-Net, EMRA-Net, WaMaIR, WDMamba, Laplace-Mamba, VMamba, MambaIR, UVM-Net, VAMamba. Study low/high-frequency fusion, complex phase refinement, localized multiscale representations, state-space models, physically guided restoration, dynamic inference, lightweight hardware. Original discussion asked for detailed explanations of six similar papers; available notes include candidates but not a verified canonical six-item bibliography. Read actual papers and independently verify titles/authors/claims/benchmarks. Early sweeping claims that no one had used Mamba, log-frequency, physics constraints or adaptive routing/task-driven losses in dehazing were speculative or contradicted later. **Do not claim first-ever without dedicated prior-art search.** Any journal submission must cite and distinguish our earlier papers, obey extension policies. Transactions submissions often rolling, special issues may have deadlines; verify target journal policy/review times separately. No acceptance guarantee/confirmed journal venue.

## 2. Essential scientific and implementation concepts

### 2.1 Atmospheric model
I(x)=J(x)t(x)+A(1−t(x)), I observed, J clear, t transmission [0,1], A airlight, often t=exp(−βd) in homogeneous medium. Example J=.2,t=.3,A=1 gives I=.76. Object washed toward A and attenuated. Inverse J=(I−A)/t+A unstable near zero; unknown t,J,A, ill-posed inverse problem. True depth/airlight not identifiable from haze alone; a physics layer is not a guarantee against artifacts. Uniform t and constant A scale non-DC Fourier coefficients by positive t, preserving their phase (DC changes). Spatially varying t multiplies J, hence convolves spectrum and mixes components. Low frequency means slow spatial variation, high means fast, not brightness. Haze isn't literally a frequency; no universal suppress-bright/increase-dark rule.

### 2.2 Domains and learned features
Spatial convolution combines neighboring spatial values and channels; stacked/downsampled layers increase receptive field. Fourier representation X=F(x)=|X|exp(jφ) describes global spatial sinusoids; magnitude strength, phase alignment. FFT efficiently computes DFT; rFFT stores half-spectrum by conjugate symmetry for real inputs. At 64×64 the rFFT has 64×33=2112 stored frequency positions. Wavelets reorganize into localized coarse/detail components; not new information. Orthogonal Haar on a 2×2 patch (a b; c d):
- LL=(a+b+c+d)/2 (coarse); LH=(a−b+c−d)/2; HL=(a+b−c−d)/2; HH=(a−b−c+d)/2.
- Inverse a=(LL+LH+HL+HH)/2; b=(LL−LH+HL−HH)/2; c=(LL+LH−HL−HH)/2; d=(LL−LH−HL+HH)/2.
- One level maps 128×64×64 → 4 tensors of 128×32×32; recursively LL2/LL3 for more coarse analysis. LL not simple mean (orthonormal factor). Dropping details loses information; skip paths may help reconstruct but need measurement.

V1 actual architecture:
~~~
Hazy RGB 3x256x256
 -> RepVGG 3->32, MaxPool2, RepVGG 32->64, MaxPool2, RepVGG 64->128
 -> bottleneck 128x64x64
 -> Conv1x1 channel expansion, PixelShuffle2 + skip64 + RepVGG
 -> Conv1x1, PixelShuffle2 + skip32 + RepVGG
 -> RGB final conv/Tanh
~~~
Learned 128 channels (524288 feature values/image) are NOT RGB channels; they may encode edge/color/texture/haze-related features without assigned semantics. The original block uses biased 3×3 + 1×1 + optional identity summed before ReLU (no batchnorm in actual code). Fuse K3+pad(K1)+identity-delta; biases b3+b1; remove original branches after deploy. Algebraic equivalence, slight floating-point differences possible.

Original bottleneck S(x)+IFFT(g(x)FFT(x)): S=3×3 Conv128→128, g = mean_frequency(abs(rfft2(x))) → small MLP 128→16→128 → sigmoid (0..1). Gate multiplies every coefficient in one channel by the SAME real number. Descriptor mixes channels, adapts to image, but not frequency-selective inside channel. **F^-1(gF(x))=gx** if g constant over frequencies. C02 retains forward FFT for global spectral descriptor but applies gain directly to x, removes inverse FFT, complex angle/polar. More than one frequency gain requires inverse transform in general. Fourier descriptor is mean magnitude not squared spectral energy. Distinguish channel attention, frequency selection and expert routing.

### 2.3 Mamba/SSM and other brainstorm options
Recurrent state h_n=A_n h_(n−1)+B_n x_n, y_n=C_n h_n; selective SSM lets input influence B,C and step-size Δ; state compactly summarizes previous sequence, scans linear in length for fixed state/width vs full attention pairwise quadratic. 2D directional scans are explanatory, not exact paper implementation. Laplacian/wavelet coarse paths + Mamba global context and CNN fine detail are investigated in literature. We were not using global self-attention, so Mamba is not necessary to fix quadratic attention in our model. Our actual bottleneck 64×64, not the illustrative 16×16 in earlier discussion. Mamba, large-kernel variants, GNN patch routing, physics layer, multiscale encoder and distillation remain OPTIONS, not implemented here. Test only when tied to specific evidence.

### 2.4 Metrics and research methodology
L1 mean absolute reconstruction error (training objective); PSNR=-10log10(MSE) for [0,1] images, per image then averaged; +3dB roughly halves MSE for an image, +.2dB about4.5% reduction, not normal percentages. SSIM local luminance/contrast/structure; EPI edge correlation; PSNR doesn't guarantee downstream task improvement. Train raw Tanh output, eval clamp [0,1]; noted as a controlled future check. Save best by validation PSNR and last separately; SSIM reported at best-PSNR checkpoint. Declining train loss can coexist with fluctuating val PSNR.
- Train learns, val chooses, final test untouched until selection frozen. Repeated seeds estimate training variability. Paired per-image difference avoids difficulty confound; scene-group bootstrap for related observations; three seeds don't fully characterize stochastic uncertainty.
- Inductive bias = architecture assumptions about good processing. Extra expressiveness need not converge better. Ablation changes one relevant factor; confounding changes multiple. Oracle uses GT to replace/select, only diagnostic. Counterfactual intervention changes internal variables of SAME trained model. Functional dependence distinct from outperforming another trained design. Pareto quality/cost tradeoff: parameters, buffers, FLOPs, true latency/FPS, memory, energy separate.

## 3. Team, dataset, files, protocol

Advi: Windows/Ubuntu, Lenovo LOQ AMD Ryzen, RTX5050 Laptop 8GB, 24GB RAM; project D:\Work\journalwork, Python 3.11.9 pyenv-win; reported nightly PyTorch 2.11.0.dev20260201+cu128, driver 595.95, nvidia-smi CUDA13.2 driver field. Yuvika RTX3050 Laptop 4GB; report PyTorch2.14.0+cu126. Both capable of batch4. Different hardware/software mean cross-machine comparisons approximate. Advi ran initial phase0/2, phase2b 21 runs and trained checkpoint stability, phase3/4/5. Yuvika phase1 oracle/stress, prior C02/C03/C06 on 3 seeds, corrected3 designs×3 seeds, collaborative analysis. Keep runs on same protocol.

Dataset root RESIDE-6K with train/hazy, train/GT, test/hazy, test/GT. 6000 official train pairs, 1000 official test pairs. Initially scanner included two .ipynb_checkpoints JPGs (0002_0.8_0.08-checkpoint.jpg and 0014_0.8_0.12-checkpoint.jpg); fixed ignore hidden dirs. Pair exact stem then initial scene stem before underscore. Exact GT SHA256 grouping revealed 66 duplicate-content groups (not 66 individual duplicated images). Examples 3161/3409, 4270/4271, 3401/4598. Group identity + exact hash connected components before validation split (15% target, seed42), official test kept. Zero exact content and scene overlap. No files deleted.

| Split | Pairs | Scene IDs | Groups/unique GT |
|---|---:|---:|---:|
| train | 5100 | 5100 | 5086 |
| val | 900 | 900 | 898 |
| test | 1000 | 1000 | 550 |
| total | 7000 | 7000 | 6534 |

Frozen phase_results/manifest.csv columns hazy,clear,scene,split,clear_hash,scene_group. SHA256 **cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113**. Yuvika verified same GT hashes/path availability. Audit visual pairs/near-duplicate semantic scenes still required; exact-byte hashes not exhaustive. No need to regenerate frozen file. unmatched.csv,duplicate_gt.csv preserved.

Protocol: initial Phase0/2 batch2, seed42, 2550 batches/epoch, 5 epochs. Phase2b onwards batch4/effective4, no accumulation/AMP, FP32, 1275 batches/epoch, 5epochs, seeds42/43/44, L1-only, AdamW lr1e-4 wd1e-2, seed+zero-based epoch shuffle; RGB resized256×256 normalized [0,1]. Eval same preprocessing, batch1, CPU clamped PSNR/SSIM. Keep best.pt,last.pt,config.json,history.csv,best_validation.csv. 30ep notebook same except epochs. No comparisons of validation five-epoch L1 vs old test fifty-epoch composite as if matched.

Dataset plans: RESIDE-6K sufficient initial controlled screening, not sufficient alone for strong broad real-haze claim. Consider external Haze4K and real paired I-HAZE, O-HAZE, NH-HAZE, Dense-HAZE (verify splits/licenses), RTTS labeled downstream. Do not train on all datasets indiscriminately: train one defined source, val for choice, held-out test and other benchmarks for generalization; separate fine-tune with disjoint splits. nuScenes/UAVScenes discussed for driving/drone relevance; not automatically clean/hazy paired. Use measured labels/no-reference/task metrics or controlled synthetic haze on suitable clear/depth inputs; verify exact dataset capabilities, no arbitrary PSNR without aligned GT. Video deferred.

## 4. Phase 0: baseline, equivalence, provenance

Original local files proposed_best.pth, proposed_best_CLEAN.pth both found checkpoint dict epoch49/best_psnr28.19043758532274, model_state_dict, strict compatibility 377971 params. Tensor identity not confirmed. Successful old checkpoint SHA256 be368745cebaa326155de62ce560de722e5d0dfa8a9ee7a7396cfe95eb4a01a5; confirm exact file corresponding to hash locally. proposed_best_WEIGHTS_ONLY.pth also exists in checkpoints, used later A1. Weights-only loading error unsupported NumPy scalar; only use own trusted checkpoint and convert/allowlist safely, avoid arbitrary pickle. FileNotFoundError on A1 due path, not deserialization; actual D:\Work\journalwork\checkpoints\proposed_best_WEIGHTS_ONLY.pth.

900 val images with same historical weights, max output diff first50, median/P95 first image batch1, 10warmup+30 synchronized forward timings (not full streaming throughput):

| Variant | max abs diff | PSNR | SSIM | Params | median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| original | 0 | 27.310456 | .923866 | 377971 | 3.56160 | 4.110010 |
| fused | .001350 | 27.308988 | .923837 | 360115 | 2.69060 | 2.910095 |
| dft | .000110 | 27.310456 | .923866 | 377971 | 6.21020 | 9.412250 |
| inverse_free | .000092 | 27.310456 | .923866 | 377971 | 3.28620 | 3.452145 |
| normalized_equivalent | .000092 | 27.310456 | .923866 | 377971 | 3.41805 | 7.716355 |

Fusion removes17856 params, -24.46% median; inverse-free -7.73%; DFT slower on laptop but portability; normalized P95 worse in short test. Separate variants, no additive speedup claim. No bitwise equality claim. Ortho FFT in this test float32, not proof FP16 safe. Old checkpoint may have seen new val images; 27.31 only equivalence reference.

Fresh baseline A05 (folder A05_original_retry1_seed42_5ep_l1_retry2), L1 batch2 FP32:

| Epoch | L1 | PSNR | SSIM | elapsed s |
|---:|---:|---:|---:|---:|
|1|.10712616505868294|20.35557307639975|.81048095|156.699157|
|2|.09059785032243121|20.795593982129915|.82617027|291.611120|
|3|.08054873050427905|21.486904475479985|.8362486|422.527049|
|4|.0749703327354555|22.78543498427376|.8463475|553.723519|
|5|.07128132983896078|22.20344192057151|.84080964|683.219091|

Best ep4, last ep5, ~11m23s. Files best.pt,last.pt 4572765 bytes each, config/history/validation present. Browser crash but successful saved. Direct PowerShell torch import once failed WinError1455 paging file loading cufft64_11.dll before deserialization, not checkpoint corruption; later audit reproduces valid baseline. Expected original A05 retry folder earlier no completed epochs, don't include partial. Compare old stored28.19, old reevaluation27.31, fresh22.79 only in proper context.
Outputs phase_results/A_equivalence.csv, A_original_validation.csv, A_fused_validation.csv, A_dft_validation.csv, A_inverse_free_validation.csv, A_normalized_equivalent_validation.csv, manifest, unmatched, duplicate_gt.

Learning: inverse FFT mathematically redundant; original gate is frequency-informed channel weighting, not independent frequency filtering. Leads to study degradation and genuinely band-selective variants.

## 5. Phase 1: Yuvika's oracle frequency analysis

50 distinct validation scene groups, seed42, RGB256. Hazy baseline 15.24dB/.751 SSIM. Oracle copies clean transform coefficients into hazy image. Not a deployable method, not learned feature-level behavior. Report's "real RESIDE" means benchmark pairs vs controlled synthetic re-hazing; benchmark itself synthetic haze, not measured real-world haze.

| B experiment | mean PSNR gain | 95% CI | % improved | ΔSSIM |
|---|---:|---|---:|---:|
| Wavelet LL1 (B01) |22.74|21.92–23.61|100|+.222|
| LL2 |18.45|17.63–19.30|100|+.183|
| LL3 |15.70|14.86–16.54|100|+.138|
| Fourier magnitude all B05 |13.44|12.38–14.49|100|+.102|
| Low magnitude r<.1 B07 |12.03|11.19–12.89|100|+.075|
| Phase alone B06 |.19|.15–.23|100|~0|
| All wavelet details 3 levels B02/B04 |.16|.13–.19|100|+.037|
| Fourier mid amplitude |.05|.04–.06|96|−.015|
| Wavelet L1 details |.03|.03–.04|100|+.017|
| Individual LH/HL/HH B03 |.015/.012/.002|n/a|100|≤+.009|
| Fourier high magnitude |.01|.01–.02|96|−.002|

Report Wilcoxon p<1e-6 for rows. LL1 restoration15.24+22.74=37.98. Coarse info important for PSNR, details can affect SSIM/edge restoration. LL1 covers broader frequencies than LL3; haze not solely DC.

B11 matched budget: LL1 25% coefficients vs narrow low FFT ~3%, so initial comparison unfair. Replaced ~25% Fourier low-pass box |fx|,|fy|<.25. Absolute PSNR:
| Condition | Hazy | LL1 | Fourier amp | Fourier complex |
|---|---:|---:|---:|---:|
| RESIDE50 |15.24|37.98|28.29|39.97|
| t=.2 uniform |7.74|32.16|34.03|34.03|
| t=.2 nonuniform ±.15 |7.71|32.15|21.69|33.99|
| t=.8 uniform |19.78|44.20|46.03|46.03|
| t=.8 nonuniform ±.15 |19.23|43.69|29.84|45.43|

Complex FFT actually best at matched budget here. Difference of 11.68dB between magnitude vs complex on RESIDE is conditional improvement in presence of restored amplitude, NOT 11.68dB of haze physically stored in phase.

B08-10: I=J*t+.9(1−t), t mean {.2,.4,.6,.8} × spatial variation {0,.05,.10,.15}, 50 scenes =800 conditions; only one smooth transmission pattern family, not depth-measured. Uniform amplitude swap exact by construction. t=.8 amplitude gain +19.3/+13.8/+10.8 for variation .05/.10/.15; phase gain 0/.05/.18/.38 with variation0/.05/.10/.15. Earlier oracle LL1 wins 35–48/50,48–50/50,50/50 for nonuniform levels vs selected amplitude-only oracle; B11 complex matched budget qualifies that claim. **No proof uneven haze requires wavelets or routers**. Need learned expert condition analysis. Motivation: low/coarse and phase and nonuniformity investigate in network, not hard-code conclusions.

## 6. Phase 2: actual first Fourier screen and mistake

Designs at bottleneck, same encoder/decoder:
| ID | Factory | Params | Change |
|---|---|---:|---|
|C01|original|377971|S + original scalar sigmoid FFT/IFFT gate|
|C02|inverse_free|377971|S+g(x)x; forward FFT|
|C03|spatial|373731|S only, no extra branch|
|C04|band3|386419|3 radial independent gains/backward FFT|
|C05|band8|407539|8 radial gains/backward FFT|
|C06|stable3|386419|ortho normalized 3band, initially uncompensated|
|C07|phase3|392947|C06 plus bounded phase rotation|

C04–07 equal-width radial masks from0 to sqrt(.5); descriptor per band/channel mean log1p magnitude; 3×128=384 or8×128=1024 gains, MLP hidden16; tanh gain1+.9tanh(z), ~.1..1.9, initialized exactly1 via zero final layer. C07 phase ±.25rad with symmetry sign handling. Different from original sigmoid 0..1.

Single seed42 batch2 actual validation best:
| ID | epoch1/2/3/4/5 PSNR | Best ep | Best PSNR | best SSIM | duration min |
|---|---|---:|---:|---:|---:|
|C01|20.3556/20.7956/21.4869/22.7854/22.2034|4|22.785435|.846348|11.39|
|C02|20.3547/21.0026/21.6858/22.8515/22.5854|4|22.851524|.846415|10.76|
|C03|20.2786/19.9518/20.4046/20.8913/21.1815|5|21.181492|.825208|10.50|
|C04|20.3678/20.7835/21.3442/22.5242/22.2319|4|22.524229|.840869|11.14|
|C05|20.3838/20.7564/21.7328/22.2679/22.0322|4|22.267879|.839739|11.12|
|C06|20.3024/20.0163/20.5111/21.4419/21.0888|4|21.441940|.824564|11.18|
|C07|20.3185/20.0099/20.5218/21.0723/21.4139|5|21.413947|.826432|11.41|

C02 +.066 vs original; more bands not better in these runs. C06 −1.082 vs C04, C07 −.028 vs C06 but SSIM+.001868. Cannot infer intrinsic usefulness.

Validation re-run audit:
- Checked manifest, paths, checkpoint shapes/best/last epochs, inverse-free math, PSNR known-answer, FFT roundtrip backward/ortho/forward max1.67e-6. Mask counts three [374,1091,647], eight [56,158,247,366,462,500,244,79] =2112.
- All 6300 per-model/image scores reproduced max PSNR gap <9e-7dB, SSIM gap <3e-8. Raw hazy full val15.339589. Preclamp negative pixels C01 .053620%, C02 .029257%, C03 .011535%, C04 .062577%, C05 .056086%, C06 .018602%, C07 .043129%, >1 0. Clipping tiny effect.
- Band gain means C04 [1.030247,1.377819,1.295813], C05 [.858491,1.363488,1.406891,1.416297,1.378107,1.322048,1.233669,1.119401], C06 [1.032494,1.406610,1.305548], C07 [1.143347,1.459754,1.281982]. Mean band variation .348/.493/.288/.327 and image variation .079/.075/.078/.081; C07 mean abs phase .152478rad. Some gains near saturation. Variation isn't proof physical meaning.
- Per-image oracle 23.775081 (C02 best fixed22.851524, improvement .923557). Winners across7: C02 205,C01 186,C07 159,C04 134,C05 106,C03 88,C06 22. Relative to C02, #beating (≥.5,≥1dB): C01 437(211,89); C03 220(156,97); C04 347(188,100); C05 291(174,102); C06 206(127,73); C07 285(222,148). #beats raw haze C01..C07 865,870,821,869,865,836,811. Some worse than raw. Audit folder phase_results/phase2_audit.
- Valid numeric audit is not proof of fair causal interpretation.

**What assistant did wrong, user objected:** initial C04 ≠ C01 with only 3 independent gains. Changed sigmoid range, init (random sigmoid vs exactly1), global mean vs band log statistics, parameter count, construction/weight assignment; C06 also changed normalization scale without compensating. Arbitrary bands; zero final weights initially block upstream gate gradients; training budget 5ep single seed, raw Tanh vs eval clamp; C03 removes entire gated path not just FFT descriptor. No conclusion that frequency selection inherently inferior or orthonormal FFT intrinsically lower quality. Real runs not fake; design/interpretation was insufficiently controlled. Phase2b corrects comparison.

## 7. Numerical stability (stress and A1 trained checkpoint)

FP16 max finite65504; component >~256 squares can overflow before sqrt despite representable magnitude. Unnormalized DC can also overflow. Stable magnitude a=max(|re|,|im|), a*sqrt((re/a)^2+(im/a)^2), handle zero. Ortho FFT scale /sqrt(HW), factor64 at64×64. For pooled mean restore s after mean; linear. For log compensation log(1+s*m)=log(m+1/s)+log(s), avoid huge intermediate; retain descriptor scale.

- Advi stress FP32 FFT cast half for magnitude, nonfinite coefficient counts backward naive72325/scaled12; ortho24/0; forward0/0.
- Yuvika32 cases sizes16/32/64/128×scale.1/1/4/16×random/constant: backward22/32 naive,3/32 scaled; ortho6/32 naive,0 scaled; forward0/0. Emulated half transform intermediate pattern, NOT native FFT/TensorRT. Yuvika N09 tested untrained scaled weights old DFT fails, stable DFT finite, ≤.17% error reported; no universal overflow guarantee.

A1: trained historical weights, real model.half() on 900 val images PyTorch CUDA. StableDFTGate uses normalized explicit DFT, safe magnitude, pool then restore original magnitude scale, direct gain*x (no inverse DFT), same S, loads original weights with strict=True.

| version | FP32 PSNR / SSIM | FP16 PSNR / SSIM | invalid FP16 images |
|---|---|---|---:|
| original_torch_fft |27.310456/.923866|NotImplementedError polar_cuda|−1 sentinel|
| perconai_dft |27.310456/.923866|NaN/NaN|900|
| stable_dft |27.310457/.923866|27.309833/.923845|0|

FP32 all0 invalid. Gap stable .000624dB. No retraining. Saves A1_stable_dft_fp16.csv + _per_image.csv. Promising new improvement over PeRConAI FP32 pinning, but **not yet exported TensorRT/Jetson or benchmarked FP16 speed/energy**, and verify on final V2 feature scales. Old FP16 original op unsupported different from numeric overflow. Phase2/3 training float FFT separate from stable export.

## 8. Phase 2b: corrected experiment and Gate A

Shared notebook advi_phase2b_3_4_training(3).ipynb current attached version; settings batch4 FP32 L1 5ep seeds42/43/44. Separate P2b_ names avoid mixing old batch2. CompBandGate uses ortho transform, compensated log1p, stable magnitude with zero guard. Matched controls:
- Original C01 and band3 C04 rerun.
- band1c one compensated log band (NOT same function as sigmoid original).
- spatial1c same gate except spatial abs statistic; not identical statistic distribution.
- band8c eight compensated bands.
- tied3c same 3-band architecture/descriptor, average gains apply shared value across frequencies to test selectivity.
- global3c same 3 gains/parameters but repeat global Fourier descriptor rather than band stats.
- stable3c compensated3, phase3c rotation, phase3c_off matching parameters but phase disabled.

Advi21/21 complete, 105ep, all five files present, terminal per-seed best (rounded):
| model | seed42 |43|44|mean|
|---|---:|---:|---:|---:|
| P2b_original |22.6890|22.1815|22.6545|22.5083|
| P2b_band3 |22.1200|21.9742|22.0074|22.0339|
| P2b_band1c |21.8787|22.1648|22.2742|22.1059|
| P2b_spatial1c |21.8940|21.3947|22.0071|21.7653|
| P2b_band8c |21.9453|21.5749|22.2348|21.9183|
| P2b_tied3c |22.2996|22.1171|22.1533|22.1900|
| P2b_global3c |21.6325|22.1952|21.9854|21.9377|

Local export share_with_yuvika_20261224_133515.zip (65files,428204 bytes:21×3 CSV/config+2 A1 CSV). Typical ~10–11 min per5ep run, initial epoch on new session ~230s and later ~124s. All completed after Jupyter output crash.

Yuvika prior (3seeds batch4): C02 22.66/22.46/22.45 mean22.5221±.1186 / SSIM.840, C03 20.99/20.67/20.96 mean20.87377±.17 /.817, C06 old21.18/20.66/21.18 mean21.00616±.30 /.815. C02−C03 +1.65 [1.50,1.80] CI,79% images better, all seeds; C06−C03 +.13 [.09,.18], not all seeds; C02−C06 +1.52 [1.38,1.64], all seeds.

Yuvika corrected9 runs (zip directly read):
| model |42|43|44|mean ± sample SD|
|---|---:|---:|---:|---:|
|C_phase3c|22.08638|21.98221|22.00581|22.02480±.05462|
|C_stable3c|21.94286|21.86882|21.91898|21.91022±.03779|
|C_phase3c_off|21.84177|21.91110|21.84681|21.86656±.03865|

Correcting normalization +.9041dB vs her old C06. Phase enabled vs off +.1582, all3 seeds positive; not huge. Tied3 mean above independently weighted controls; cross-device caveat. Fourier descriptor vs spatial1c +.34066 2/3 seeds. No monotonic band count improvement. **Gate A C02 selected**; simple, exact original-equivalent branch, simpler inverse-free deployment, not intrinsic impossibility of selective filtering.

Smoke checks for all45 candidate designs finite forward/backward; Haar roundtrip4.8e-7, S vs C03 zero, par S+F-c02 vs C02 zero (copy weights). Params original/inversefree/band1c/spatial1c377971, band3/stable3c/tied3c/global3c386419, band8c407539, phase3c/phase3c_off392947. With c02 F-only230387,S/W-wll373731,S+F/F+W377971,S+W521315,triple525555, W-wall/wgd423267. With c06c F-only238835,pair386419,triple534003; c07c F-only245363,pair392947,triple540531. Verification not proof of learning superiority.


---

## 9. Phase 3: isolate one expert at a time

### 9.1 Why do this after Phase 2b?

We originally wanted a three-domain image restoration network: spatial (S), Fourier (F) and wavelet (W). The danger was adding everything because it sounded sophisticated, without knowing which branch actually helped. Phase 2b chose C02 as the Fourier implementation to carry forward. Phase 3 asks whether each domain individually contributes useful information and which wavelet implementation should be used. An expert means a particular **bottleneck transformation of the shared feature map**, not a standalone pretrained network with some independently certified specialty. All models still have the encoder and decoder; they are trained from scratch end to end. In particular, F-only does not mean a pure Fourier network with no spatial convolutions.

Child-level picture: give the same blurry picture to three different kinds of cleaning tools, one at a time. S sees local patterns. F summarizes the strength of different sinusoidal patterns in the whole feature map. W separates coarse structure and local directional differences. See how well a complete network learns when we give it only one of these tools. This avoids assuming that a tool is useful simply because its mathematics is attractive.

### 9.2 The five designs

- S: spatial 3×3 convolution processing the 128-channel bottleneck features, 147,584 bottleneck parameters.
- F-c02: inverse-free spectral channel gate, 4,240 trainable gate parameters. Fourier magnitude statistics inform an input-dependent per-feature-channel gain; the same gain is applied across positions of each channel. It is not frequency-bin-specific reconstruction. C02 is algebraically equivalent to the original spectral gate when weights are copied, not necessarily identical when trained independently.
- W-wll: Haar DWT separates LL, LH, HL, HH. Process the LL band using a convolution, set high-frequency subbands to zero, apply inverse transform. This variant operates at half the feature-map spatial size within the wavelet block. Details can still be handled by the rest of the network, including skip connections. It is not a guarantee that fine details survive the wavelet block itself.
- W-wall: process all four subbands; LL convolution plus separate learnable 1×1 processing of the high bands.
- W-wgd: LL processing plus LL-conditioned sigmoid gating of the high bands. Motivation: do not treat every high-frequency detail as noise, since edges and textures can be important.

The W-wall and W-wgd models have the same parameter counts but different operations. None of these three directly estimates physical depth or haze transmission. Haar round-trip error was 4.8e-7; that confirms transform correctness before training, not effectiveness as a dehazer.

### 9.3 Actual results (verified against Phase3 ZIP)

All 5 designs × 3 seeds (42,43,44), 5 epochs per run, L1, frozen manifest. 15/15 runs completed, 75/75 epochs. Each run's best checkpoint was selected by mean validation PSNR. Table is mean and sample SD across seed-specific best PSNR values.

| Design | Parameters | Seed 42 | Seed 43 | Seed 44 | Mean ± SD (dB) |
|---|---:|---:|---:|---:|---:|
| X_par_F-c02 | 230,387 | 22.84540 | 22.29186 | 22.81853 | 22.65193 ± .31212 |
| X_par_W-wll | 373,731 | 21.21178 | 20.86150 | 21.06872 | 21.04733 ± .17612 |
| X_par_W-wgd | 423,267 | 21.20652 | 20.83756 | 21.04654 | 21.03021 ± .18503 |
| X_par_W-wall | 423,267 | 21.15720 | 20.83763 | 21.06851 | 21.02111 ± .16497 |
| X_par_S | 373,731 | 20.97362 | 20.66285 | 20.96979 | 20.86875 ± .17833 |

The complete epoch histories available in the ZIP appear in the numerical appendix.

### 9.4 What this taught us

- Fourier-only was strongest on this short training protocol, beating S-only by about 1.783 dB on average, with substantially fewer parameters (about 38% fewer than S-only, 39% fewer than the original 377,971-parameter V1).
- LL-only was the best mean among the three wavelet variants, but the differences are only hundredths of a dB. We chose it for simplicity, not because the experiment established a robust wavelet winner.
- Wavelet alone and spatial alone do not outperform F-only. That does NOT imply they cannot add complementary information to F.
- A peak PSNR around 22 is not a failed reproduction of the old ~27–28 checkpoint. The old checkpoint had roughly 50 epochs and a historical training protocol. Here the new networks are evaluated after only five epochs of from-scratch training under a common L1 protocol.
- We now have candidate architectures to combine. Phase 3 establishes a screening result, not causally identified specialization by image type. Averages alone cannot tell us if S, F or W handles dense haze, patchy haze, texture, or edges better.

Gate B decision used WAVELET_EXPERT = 'W-wll'. Gate A had already selected FOURIER_EXPERT = 'c02'.

---

## 10. Phase 4: combine experts, then check the order

### 10.1 Question and architecture

Having observed F-only was strong, we ask whether S and W add anything beyond F. The hypothesis is that the representations may be complementary: S for local structure, W for localized multiresolution information, F for global spectral channel summaries. This is an intuition to test, not a fact established by naming the experts.

Two ways to combine:

**Parallel:** everyone receives the same bottleneck feature tensor x, then their outputs are added. For example, S+F+W = S(x) + F(x) + W(x). All branches are executed. A single expert configuration is the corresponding Phase 3 model. The original architecture corresponds to parallel S+F with the equivalent C02 gate.

**Sequential:** the output of one expert becomes the input of the next. S→W→F means F(W(S(x))). Changing the order can change results: these functions do not generally commute. A sequential chain can allow one transformation to condition the next. This is only a possible explanation; no mechanism has been isolated yet.

Encoder → bottleneck combination → decoder with skip connections → restored image.

### 10.2 Actual runs

The list contained seven nonempty parallel subsets of S,F,W and all six permutations of the triple sequential combination. Three single-expert designs (9 runs) were reused from Phase 3. Thus Phase 4 had **30 new runs, 150 new epochs**, not 39 new runs. Phase 3 separately had 15 runs; together there were 45 unique runs / 225 epochs. The six ordered two-expert chains (S→F, F→S, S→W, W→S, F→W, W→F) were **not** included, despite earlier discussion of all possible ordered subsets. This is an important missing experiment if we want to claim the best topology.

| Parallel combination (additional designs) | Parameters | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---:|---:|---:|---:|---:|
| X_par_F-c02_W-wll | 377,971 | 22.50466 | 22.79075 | 22.52670 | 22.60737 ± .15919 |
| X_par_S_F-c02 | 377,971 | 22.66427 | 22.33207 | 22.53186 | 22.50940 ± .16724 |
| X_par_S_F-c02_W-wll | 525,555 | 22.61707 | 22.23978 | 22.62829 | 22.49505 ± .22114 |
| X_par_S_W-wll | 521,315 | 21.20260 | 20.83737 | 21.06557 | 21.03518 ± .18450 |

| Sequential order | Parameters | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---:|---:|---:|---:|---:|
| X_seq_S_W-wll_F-c02 | 525,555 | 22.98059 | 22.76595 | 23.00035 | 22.91563 ± .13000 |
| X_seq_S_F-c02_W-wll | 525,555 | 22.98908 | 22.64505 | 23.02104 | 22.88506 ± .20846 |
| X_seq_W-wll_S_F-c02 | 525,555 | 22.92233 | 22.98365 | 22.70796 | 22.87131 ± .14475 |
| X_seq_F-c02_W-wll_S | 525,555 | 22.95386 | 22.55823 | 22.54454 | 22.68554 ± .23247 |
| X_seq_W-wll_F-c02_S | 525,555 | 23.06801 | 22.26428 | 22.63378 | 22.65536 ± .40230 |
| X_seq_F-c02_S_W-wll | 525,555 | 22.87865 | 22.42040 | 22.61763 | 22.63889 ± .22987 |

These are verified from the respective ZIP exports. The single expert comparisons are in Section 9. The top three sequential means are close; no universal best order follows from these numbers.

Training interruption: at one point PowerShell reported 28/30 folders,27/30 finished,135/150 epochs (90%), latest completed history at 22:59:58 on Dec 24 while the system clock was 00:06 on Dec 25. NVIDIA-SMI showed P8,6W,7% GPU use, 2,989/8,151MiB and a Python process. This was evidence that progress had stalled, not proof from GPU memory alone. The notebook skipped complete runs, archived incomplete X_seq_F-c02_W-wll_S seed44 and retrained it from epoch1. Then W→S→F and W→F→S seed44 finished. All Phase 4 exported histories are complete; do not restart the whole phase.

### 10.3 What we learned and why it motivated routing

- Strongest parallel design in the full Phase 3/4 table is actually F-only at 22.652 dB. Adding all three in parallel (22.495) does not improve that.
- Best sequential triple (22.916) exceeds the best F-only mean by about 0.264 dB. But it uses 2.28× as many parameters. This is a potential quality/efficiency trade-off, not an obvious win for a real-time small model.
- Sequential orders beat the corresponding tested triple parallel combination on mean. The best order S→W→F was chosen as the fixed sequential parent for Phase 5. Some other orders are almost as good, and seed variation is non-negligible. Independent training changes all weights and initialization assignments, so order effects cannot be reduced to a particular physical cause.
- Per-image comparison matters more than just the averages. The Phase 3/4 per-image oracle (15 distinct design candidates within each seed, computed from the available validation exports) could gain about 1.664, 1.308, 1.009 dB over that seed's best fixed design, averaging 1.327 dB. This means the best complete network is not always the same one for each image. Fourier seed variants alone also give an oracle gain of about .639 dB in an alternative comparison. Number of candidates, diversity, and model training randomness can inflate such oracle gaps. Never interpret them as attainable performance of a router. Oracle selection uses ground truth, which is unavailable at deployment. Earlier Phase 2 seven-design oracle likewise gave about .924 dB.
- **This was the motivation for adaptive routing:** if different transformations help different inputs or different regions, perhaps the network can learn how strongly to use them rather than always applying the same composition. But oracle variation between entire separately trained networks is not proof that the individual bottleneck experts have distinct specialties. To establish that, we need controlled perturbations and within-network analyses.

---

## 11. Phase 5: does adaptive routing actually help?

### 11.1 What do we mean by routing?

Think of a photograph with a clear foreground but a hazy background. A global model might apply the same strength of correction everywhere. A router could decide how much of each expert to use for this particular image or region. We tested this as **soft adaptive weighting**, not hard choice of which expert is executed.

There are three granularities:
- Fixed: one set of learned mixing gains shared by all images and locations, optimized during training.
- Image-adaptive: the gains depend on the current image's bottleneck features but are constant across spatial positions.
- Region-adaptive: the gains depend on the local regions of one image, so different places can get different amounts.

The word fixed does not mean untrained: Phase 5 fixed gains are learned parameters. Nor does adaptive routing mean selecting a new architecture or expert order dynamically. All expert operations still run, even if the gain is near zero. Consequently the experiments do not establish compute savings.

### 11.2 The actual implementation

Parallel router: y = wS*S(x) + wF*F(x) + wW*W(x). Gains are 3×softmax(logits), so the three add to 3 and equal 1 each at initialization, exactly matching the original sum.

Sequential router with fixed order S→W→F: for each expert E, update x_next = x + a*(E(x)-x). The gain a = 1+tanh(logit), between 0 and 2, equals 1 initially; near 0 makes that transformation close to identity, 1 uses it normally, and above 1 extrapolates along its residual direction. Experts are still computed. The three gains are calculated from the original bottleneck input, not a new decision at each processing step. Image/region routers do not learn different permutations.

For the adaptive variants the descriptor is constructed from per-channel means, standard deviations and global mean of bottleneck features (384 channels total for 128 feature channels). Layer normalization then small 1×1 convolutions 384→16→3 make logits. Region router uses 8×8 grid (192 gain values before resize), then interpolation to the feature resolution; image router uses grid 1×1. The global and local mean are redundant for the 1×1 image case. The final router layer was zero-initialized. These are learned feature statistics, not estimated atmospheric transmission, depth or physics-based haze severity. The routers were trained end to end with the rest of the model through L1 loss; they were not assigned expert labels.

Initial forward equivalence checks against the Phase 4 parents: parallel zero difference, sequential 8.94e-8. This is a useful control: adaptive variants do not start with a random arbitrary mixture. It does not imply equivalent optimization trajectories.

Learned fixed router has 525,558 total parameters; image/region routers 532,534 (6,976 more than fixed). Three controls:
- K_identity 226,147 parameters: remove the bottleneck transformation (the rest of encoder-decoder remains).
- K_spatialgate 230,387: F-only capacity-matched spatial statistic gate; replaces the Fourier descriptor with mean absolute spatial features scaled by sqrt(HW). The same small gate network is retained. Similar dimensions/scale do not make the descriptor distributions identical.
- K_seq_S_W_spatialgate 525,555: replace F in S→W→F with spatial-statistic gate.

These controls test a separate question: does the spectral statistic add something compared with generic gating or just using the backbone?

### 11.3 Phase 5 training results

27/27 runs (9 designs × 3 seeds), 135/135 epochs, same five-epoch L1 screening. All 27 folders contained best.pt, last.pt, history.csv, best_validation.csv and config.json. Values below are best validation PSNR and corresponding SSIM in source table, not independent test-set scores.

| Model | Seed42 PSNR / SSIM | Seed43 PSNR / SSIM | Seed44 PSNR / SSIM | PSNR mean ± SD |
|---|---|---|---|---|
| R_seq_region | 23.1813 / .8472 | 22.8479 / .8426 | 22.9456 / .8400 | 22.992 ± .171 |
| R_seq_fixed | 23.0603 / .8460 | 22.8218 / .8366 | 22.9980 / .8413 | 22.960 ± .124 |
| R_seq_image | 22.9548 / .8438 | 22.6048 / .8393 | 22.8652 / .8366 | 22.808 ± .182 |
| R_par_fixed | 22.4818 / .8410 | 22.2657 / .8380 | 22.6498 / .8394 | 22.466 ± .193 |
| R_par_region | 22.7440 / .8481 | 22.0752 / .8365 | 22.3245 / .8337 | 22.381 ± .338 |
| R_par_image | 22.5358 / .8458 | 22.2127 / .8217 | 22.2028 / .8334 | 22.317 ± .189 |
| K_spatialgate | 22.6285 / .8485 | 21.9996 / .8248 | 22.2446 / .8355 | 22.291 ± .317 |
| K_seq_S_W_spatialgate | 22.5981 / .8405 | 22.1090 / .8296 | 22.0941 / .8281 | 22.267 ± .287 |
| K_identity | 20.7894 / .8257 | 20.6015 / .8143 | 20.8432 / .8188 | 20.745 ± .127 |

Interpretation:
- R_seq_region has the highest mean, but only +0.032 dB over matched R_seq_fixed and +0.076 dB over the unweighted S→W→F parent.
- Region sequential minus fixed sequential per seed: +.121,+.026,-.052 dB. Not consistently positive and not sufficient for the preselected .2dB criterion.
- Image adaptive sequential and both adaptive parallel variants have lower means than their matched fixed variants.
- F-only (22.652) exceeds K_spatialgate (22.291) by about .361 dB; S→W→F (22.916) exceeds sequential spatialgate (22.267) by .649 dB. Both all three seeds positive. These are useful controls indicating that the Fourier statistic helped in these tested models, even though explicit FFT-mask frequency bands did not win.
- Identity baseline was weakest. This shows benefit of training a bottleneck transformation versus removing it, but the models have different capacities.
- It is not enough to say the region router gives the largest number. We must ask whether the gain is meaningful and repeatable under fair controls.

### 11.4 Swap tests: does the network actually use its adaptive decisions?

A router could learn nearly constant weights (so no real adaptation) or learn weights that vary but are irrelevant. To test functional dependence we take the trained model, freeze all learned weights and intervene only on the gains. This is a different type of experiment from training a different architecture. It is akin to a causal intervention within the trained model.

- Own: allow the trained router to compute its normal gains for the input.
- Mean: replace those gains by a constant average of gains on 510 training reference images (every tenth training row); no validation ground truth used to construct the average.
- Swap: give an image gains produced for a different validation scene. Three randomized scene-disjoint permutations, with PSNR averaged across swaps.
- Flat (region only): average that image's own region gains over the spatial grid, thereby keeping image-level preference but deleting spatial variation.

Compute PSNR on the same 900 validation inputs. Compare paired per-image results. Preserve original image preprocessing, evaluation precision and batch shape. In the first version, the uint8 re-encoding and GPU batch evaluation did not exactly reproduce stored validation PSNR: R_par_image seed42 maximum gap .0263666 dB versus assertion .02. Corrected cell used the original float image reading/evaluation path with batch1 and same metric as training. The new cell initially failed due to missing tqdm import. After correction and restart, all 12 swap tests finished and repro check passed (displayed zero gaps). The local notebook has changed since its earlier uploaded copy, so do not assume the old file already contains the corrected cell.

Actual swap results, positive delta means normal own gains beat the intervention. Numbers are mean per-image PSNR differences in dB; from Pasted markdown(8).md.

| Router | Seed | Own PSNR | Own minus mean | Own minus swap | Own minus flat |
|---|---:|---:|---:|---:|---:|
| R_par_image |42|22.535832|2.210751|3.174716| n/a |
| R_par_image |43|22.212655|2.227966|3.110394| n/a |
| R_par_image |44|22.202796|1.580944|2.238185| n/a |
| R_par_region |42|22.743958|1.343352|2.137196|.151403|
| R_par_region |43|22.075199|2.298305|3.180615|.214368|
| R_par_region |44|22.324506|1.078803|1.375924|.181889|
| R_seq_image |42|22.954811|.488560|1.749229| n/a |
| R_seq_image |43|22.604822|1.040439|1.903401| n/a |
| R_seq_image |44|22.865173|1.272908|1.920568| n/a |
| R_seq_region |42|23.181328|.532917|1.025123|.149898|
| R_seq_region |43|22.847948|.661813|1.044274|.126214|
| R_seq_region |44|22.945624|1.011226|1.493570|.147750|

| Router | Mean own-minus-mean | Mean own-minus-swap | Mean own-minus-flat |
|---|---:|---:|---:|
| Parallel image |2.00655|2.84110|n/a|
| Parallel region |1.57349|2.23125|.18255|
| Sequential image |.93397|1.85773|n/a|
| Sequential region |.73532|1.18766|.14129|

Every adaptive model depends on its own gains: on average all seeds suffered when those gains were replaced by average or mismatched gains. Region gains also helped versus flattening them. So routers are not merely meaningless numbers. But co-adaptation of the backbone, expert weights and gain network during training means disrupting one part of an adaptive model can hurt it substantially even when a separately trained simpler fixed model performs equally well or better. Own vs swap is not an estimate of the improvement over the fixed architecture.

Example: a student learns to solve problems using a personal set of notes. Swapping their notes for someone else's hurts their score. That proves the notes matter to the student's learned method, not that this method outperforms an equally trained student who never uses personalized notes.

### 11.5 Statistics and actual decision rule

Notebook Cell 10 says the verdict rule was fixed on 2026-12-26 before router training. This was a documented project rule, not an independently registered clinical-style preregistration. An adaptive router must satisfy all of:
1. Beat the corresponding fixed learned mixture by at least 0.2 dB on average, with positive paired bootstrap CI and a positive improvement in every seed.
2. Beat the best unweighted S→W→F fixed architecture by the same criterion.
3. Own gains beat the average and swapped gains, with positive CI and positive result in every seed.

The code averages matched per-image differences over seeds and resamples scene groups (4,000 bootstrap replicates). It uses 98.75% confidence intervals for adaptive comparisons (four candidates) and 95% for controls, also reports paired Wilcoxon results and fractions of wins. Scene-group resampling avoids treating duplicates as automatically independent. It does not fully capture uncertainty in new training seeds. The 0.2dB threshold is a project-chosen practical effect size, not a universal publication standard. Repeated architecture selection on the same validation set induces a selection bias; held-out evaluation still required. Exact CI/p-values were not fully printed in the chat, so use saved phase5_comparisons.csv if needed rather than inventing them.

Final Cell10 printed:
- R_par_image adapts, but the gain is too small or not repeatable
- R_par_region adapts, but the gain is too small or not repeatable
- R_seq_image adapts, but the gain is too small or not repeatable
- R_seq_region adapts, but the gain is too small or not repeatable
- ROUTING VERDICT: NOT NEEDED at this training budget -> report as a negative result

This is a legitimate negative result for **the specific soft routing mechanism at five epochs on RESIDE-6K under L1 training**. It is not a universal impossibility theorem for adaptive routing. It also does not establish the physical reason that one image needs one expert more than another, or that adaptive routing is unnecessary across different datasets/severity conditions/longer training.

### 11.6 What is saved and what was completed?

Local roots: D:\Work\journalwork\phase_results; 27 R_*/K_* folders with all five checkpoint/metric/config files. 12/12 adaptive swap_test.csv files saved in their corresponding run folders. The Jupyter frontend crashed several times, but the local disk runs were verified. Backup D:\Work\journalwork\Phase5_backup_20261229_103706 contained all27 run directories plus manifest (created before swaps). The final PowerShell-driven execution of notebook cells 1–7,9–11 finished successfully.
- phase5_designs.csv
- phase5_comparisons.csv
- phase5_verdict.json
- D:\Work\journalwork\Phase5_share_with_yuvika_20261229_130523.zip (97 files, export metrics without checkpoints).

Keep all best.pt files in original phase_results for longer analysis. The ZIP was created on Advi's machine and its name/count reported in chat; this particular ZIP was not available to inspect during creation of the handoff, so detailed numbers come from displayed results and pasted swap logs.

---

## 12. The two later notebooks, what they cover, and what they miss

The two notebooks provided from Claude were advi_phase5_router_test.ipynb and advi_finalists_30ep.ipynb. Phase 5 is already done. The finalist notebook was supplied but not run to completion in the available conversation. Do not confuse a planned experiment with a result.

### 12.1 What Phase 5 did well

It defined an actual falsifiable routing hypothesis, compared fixed/image/region weighting with matched parent architectures, added no-bottleneck and spatial-gate controls, repeated seeds, and performed intervention tests. It included a decision rule that did not allow us to declare victory just because one adaptive model gave the highest number. It is a useful experiment, not a bad notebook simply because the answer was negative.

### 12.2 What Phase 5 does not cover

- Only five epochs. More flexible architecture might converge on a different timescale. Need matched longer runs before making a final architectural choice.
- Only a soft gain mechanism. No genuine dynamic expert order, selective execution, per-image computation budgets, early exit or measured conditional compute reduction.
- No proof that S,F,W have physically distinct specialties. The router uses means/std of deep features, not explicit haze/structure diagnostics.
- No controlled image-content vs haze-condition analysis (same underlying scene, varied transmission/airlight). Cannot infer which expert becomes useful with uniform haze vs spatially nonuniform haze just from overall mean scores.
- No true scene-wise held-out generalization evidence, downstream detector improvement, or deployment latency/energy benchmark for new models.
- No full convergence study, final objective comparison, systematic prior-art novelty analysis or publication-grade external baselines.
- Phase 4 omitted sequential pairs, so it is premature to spend two large convolution branches everywhere without checking smaller alternatives.

### 12.3 What the 30-epoch finalist notebook actually does

Four models, three seeds, 30 epochs per model, fresh training (not continuing five-epoch weights). Names:
- X_par_S_F-c02: original-equivalent parallel spatial + Fourier (377,971 params).
- X_par_F-c02: efficient Fourier-only (230,387).
- X_par_S_F-c02_W-wll: parallel triple (525,555).
- X_seq_S_W-wll_F-c02: best mean sequential triple (525,555).

This is 12 runs ×30 = 360 epochs. Approximate duration ~12–13 hours on the RTX5050 using earlier ~2.1 min/epoch throughput; first epochs, validation, disk, and thermals may increase it. It uses the same general manifest, L1 framework, seeds, and validation selection. Inspect current config and train function to verify before executing. 30 epochs is a more informative screen, not necessarily convergence.

It answers: which of these four static architectures holds up over longer training? It does **not** settle whether adaptive routing helps at 30 epochs because the adaptive models are absent. Comparing 30-epoch static vs five-epoch adaptive is unfair. If finalizing the router decision is necessary, add R_seq_fixed and R_seq_region for the same 30-epoch protocol, seeds and controls (6 more runs,180 epochs, roughly another six hours), and rerun the same swap tests and decision rule. If the adaptive model still doesn't yield robust meaningful gains, remove it. There is no need to repeat all 27 router models merely for volume of experiments.

Potential improvement to the candidate list: F+W parallel gave a good mean and has original-like 377,971 parameters, and two-expert sequential candidates were not run at all. Consider cheap screening of them before committing to a 525,555-parameter triple model. This is a proposed change, not part of Claude's original 30-epoch notebook.

---

## 13. Where the whole research story stands

| Stage | Question | Evidence-based decision |
|---|---|---|
| Old AVSS/PeRConAI | Can a lightweight CNN + spectral gate perform single-image dehazing and run efficiently? | Historical publications and models provide starting point. |
| 0 / A | Does checkpoint reproduce, can RepVGG fuse, and what is the spectral gate actually doing? | Exact-content split audited; fusion useful; inverse-free equivalent; have sound baseline evidence, with limitations. |
| 1 | How do hazy and clear image distributions differ in Fourier/wavelet descriptors? | Useful observational patterns; not proof of a particular expert's causal role. |
| 2 / C | Do more frequency bands, phase or stability improvements raise restoration quality? | Initial design confounded; repair necessary. |
| 2b | Does frequency selectivity win under better controls? | No consistent short-budget superiority; C02 selected. Stable DFT improves FP16 robustness independently. |
| 3 | Which single-domain bottleneck / wavelet variant? | F strongest; W-wll simple representative. |
| 4 | Can domains complement each other and does order matter? | Sequential triple best short-budget mean; F-only highly competitive; full order search incomplete. |
| 5 | Does learned input/region mixing beat fixed combinations? | Gains genuinely used, but no practically robust improvement at this budget. |
| Finalists | Do these conclusions survive substantially longer matched training? | Notebook exists; results not yet supplied. |
| Journal | Is the architecture robust, efficient, scientifically explained, and a genuine contribution beyond previous papers/prior art? | Not established yet. |

Original intended pipeline (conceptual proposal, not all components implemented):

~~~text
Hazy RGB input
    ↓
Lightweight RepVGG encoder + multiscale features/skip connections
    ↓
Bottleneck: candidate S / F / W transformations
    ↓
Initially proposed adaptive mixing/order (Phase 5 says soft routing not yet justified)
    ↓
Lightweight decoder + skips
    ↓
Restored RGB image
    ↓
[Training only] restoration losses against paired clear target
    ↓
[Evaluation] numerical fidelity, visual/edge results, cross-domain robustness,
             downstream detection if applicable, deployment precision and speed
~~~

The candidate we can justify now is not the complicated original diagram. Keep C02 (FFT descriptor, spatial multiplication) and the general lightweight backbone. Compare F-only vs static sequences, add adaptive weighting only if further evidence supports it. Deployment stability is a separate verified insight; retain a stable DFT or another exact efficient implementation as appropriate for the target runtime. It is okay for a research question to return a negative result.

### 13.1 What a potential USP might become (conditional, not a claim of novelty)

A principled, lightweight, deployment-aware image dehazer whose design follows a systematic audit of spectral gating, frequency selectivity, multiresolution processing, expert composition, and conditional computation. Robust numerical implementation and evidence-driven simplification can be worthwhile. However a sum of known modules, an exhaustive architecture grid alone, a five-epoch PSNR increment, or an adaptive router that does not beat its control is not yet a convincing Transactions contribution. A final paper must make a specific new technical or scientific contribution with external validation. Novelty has to be checked against prior art; journal acceptance is never guaranteed. Earlier answers or AI suggestions of specific novelty were hypotheses, not evidence.

---

## 14. The recommended next plan, ordered by priority

**Do not run more architecture combinations blindly. The next task is to find out why the models behave differently, then decide what to train.**

### 14.1 First: evaluation-only specialization analysis (no expensive retraining)

Use Phase 3/4 best.pt files (matched seeds), Phase 5 router checkpoints, the existing manifest and the exact existing validation preprocessing. Don't use the reserved final test set for this investigation.

1. Compare same-scene pairs across models using per-image PSNR, SSIM, edge/detail measures, color and residual haze artifacts. Plot scatterplots of F-only vs S-only, W-only and S→W→F. Use paired deltas, not rank images by one model only.
2. Use the physical image formation model to generate a controlled synthetic validation subset from held-out clear scenes: I(x)=J(x)t(x)+A(1-t(x)), choose multiple transmission severities, uniform vs spatially varying t(x), optional different atmospheric light/color. Keep underlying scene fixed while changing haze. Record mean transmission, spatial variability, pattern type. Control dataset scale, texture and scene so changes are attributable to the chosen intervention. If synthetic depth is used, explicitly label it synthetic, not real depth.
3. Apply the frozen models and analyze paired conditional performance across haze levels/patterns. Compare seed-level consistency. Estimate confidence intervals by held-out scene groups. If gains are only scene texture dependent or tiny, don't claim physics-based specialization.
4. Analyze inference-available descriptors: image contrast, brightness, saturation, Fourier radial-band statistics, wavelet low/high energy ratios, feature variance, etc. Ask whether any predicts which model performs best on separate validation groups. Any t(x) known from synthetic generation is analysis metadata, not an input available on real images.
5. Compare Phase 5 own gain maps, region variability, and flat/swap deltas across conditions; test if they respond systematically to controlled haze changes rather than image content. Intervene on a trained model while keeping other weights fixed. For sequential gains, examine individual steps. Visualize qualitative errors, not just heatmaps of weights.
6. Compute oracle upper bounds for matched-size and matched-seed candidate sets, with controls for diversity among random seeds. An oracle diagnoses potential heterogeneity and cannot be used as deployable performance. Use actual expert interventions inside the model to distinguish complete-network diversity from expert effects.
7. Separate a discovery subset from a confirmation subset if choosing descriptors or thresholds. Save per-image/scene metrics, controlled-generation metadata, paired comparisons and exact config.

Research question: is there genuine, predictable variation in the best bottleneck transformation given a haze condition? If not, adaptive expert selection may be solving a nonexistent problem. If yes, we have the basis for a defensible mechanism instead of just an arbitrary attention block.

### 14.2 Then: longer matched finalists and controls

After determining exact candidates, keep all training parameters consistent, use the same seeds and manifest, and report training curves, best validation epoch, final epoch, sample seed uncertainty and actual runtime. Use the 30-epoch notebook intentionally, optionally add R_seq_fixed vs R_seq_region as described. If resource constrained, prioritize F-only, original-equivalent S+F, best static sequential, and the matched router pair only if deciding routing remains necessary. Compare at equal epoch budgets and additionally equal parameter/FLOP/latency constraints where possible. 30 epochs might still not be converged. Don't choose using final test set.

Consider missing sequential two-expert variants before final selection: S→F, F→S, W→F, F→W, S→W, W→S. Six designs ×3 seeds ×5 epochs =90 epochs, roughly 3–4h if using all. An efficient two-expert model might remove the need for larger triple. Use priority informed by observed F-only performance, not an enormous arbitrary hyperparameter search.

### 14.3 Only if justified: a new routing mechanism

If the controlled analysis reveals complementary experts and descriptors can predict when they are useful:
- Test a physically motivated router with inference-available haze/structure descriptors, against a matched generic feature-statistic router.
- Test conditional bypass / actual hard expert selection or dynamic order only if that is the claimed contribution. Implement computation that really avoids unused expert calls rather than multiplying their outputs by zero.
- Separate quality adaptation and compute adaptation. A compute-aware loss or explicit budget may be needed for efficiency. Evaluate matched latency or quality.
- Compare to matched fixed, random and oracle routing, inspect expert usage and collapse, and repeat swaps/ablations. Consider balanced or conditional routing without forcing use of all experts.
- If these experiments fail, report the negative findings and pursue a simpler architecture. Do not add routing just to make a paper appear novel.

### 14.4 Objective/loss research (after choosing topology)

Historical InnovationLoss implementation in the user's code:
- Base L1 restoration.
- Frozen VGG19 features from first 20 feature layers; squared feature difference to clear divided by squared feature difference to hazy +1e-7; weight .1.
- L1 on absolute rfft2 magnitudes; weight .05.
- L1 name in comments is misleading for edge term: actual gradient_loss uses horizontal/vertical absolute adjacent-pixel differences and MSE vs target; weight .05. It is **not a Sobel operator**.
- Verify VGG input normalization, range and resizing against the expected pretrained preprocessing, use no-gradient for target features where appropriate, and numerical behavior when the ratio denominator is small.
- FFT normalization changes the loss scale; keep its coefficient meaningful and test separately. Original output Tanh, raw targets [0,1] and evaluation clipping must be understood and controlled. Do not accidentally change output activation while testing loss.

The V2 screening used L1 to isolate architecture; historical VGG/FFT/edge loss not fairly compared yet in longer runs. Compare identical backbone and training budget under L1, L1+contrastive, L1+frequency, L1+edge, combined, and only add new losses upon evidence. Other earlier ideas: SSIM, Lab color error, atmospheric consistency, task-aware detector losses, teacher/student distillation. All proposals, not established contributions. Likewise Mamba/SSM at LL or other feature scales, channel width/encoder ablations, number of layers/activations were ideas not completed. Avoid changing many factors at once (lesson from Phase 2).

### 14.5 Final training, external generalization and application

Lock architecture and protocol before final test. Longer training (historical ~50 epochs or convergence-based schedule) with multiple seeds, fair external baseline settings, paired quality and perceptual/task metrics. Train on RESIDE-6K train only initially. Test the official held-out split once after choices; document duplicate clear groups and historical comparison differences.

To aim at a strong journal, one synthetic dataset is not enough evidence of broad generalization. Add at least a well-chosen external paired dehazing benchmark (real haze if possible), and real unpaired scenes for visual/task effects. Clearly distinguish external zero-shot testing, separately trained dataset comparisons, and training augmentation. Do not mix all datasets simply because they exist. RTTS is for annotated real-world downstream testing (detector mAP, not paired PSNR without GT). nuScenes and UAVScenes were possibilities for realistic aerial/road scenes or controlled haze robustness if appropriate data/labels exist, not direct replacements for paired clear/hazy restoration data. Verify actual task annotations and licenses. Keep test scenes out of any training or tuning. Downstream detection compare hazy/raw vs dehazed vs clear where available using the same frozen detector and labels. Measure failure modes and any adverse effects (hallucinated textures, false detections). Do not assert surveillance improvements from an edge loss alone.

Video deferred deliberately: add temporal modeling, consistency, motion/occlusion, flicker metrics and video benchmarks only in later work. Image-only is the current scope.

### 14.6 Deployment and paper evidence

- Export fused model, numerically verify against FP32 reference across representative resolutions.
- Test stable spectral implementation vs standard FFT in FP32, FP16 and mixed precision; INT8 requires calibration with training/validation samples and actual runtime support. A stable DFT at one size is not a scalable result for all resolutions. Profile real devices and operators, including transform cost, memory and compilation overhead. The old FP16 instability does not imply all FFT libraries or autocast schedules fail.
- Record batch-one latency median/p95, throughput, warm-up, synchronization, peak memory, params, MACs/FLOPs and possibly energy; compare the same device/resolution/precision. A nominal parameter count is not actual latency.
- Report quality-speed Pareto front. If F-only maintains quality with large savings, this may be more compelling than marginal gain of a large model. Measure before claiming.
- Literature review should directly compare to actual architectures in prior publications and the authors' AVSS/PeRConAI works; distinguish genuine new algorithm vs common modules and engineering improvements. Prior literature names/ideas in conversation are not a verified novelty clearance.
- Transactions journals commonly allow rolling submission (special issues may have deadlines); review times and scope depend on the individual journal. Verify target journal's current official author guidelines and extension/overlap policies before submitting, including disclosure of prior conference publications, new substantive material and non-overlapping presentation. No acceptance guarantee.

---

## 15. Practical continuation: Advi and Yuvika

Advi RTX5050 Laptop GPU, 8GB VRAM, Ryzen, Windows PowerShell, 24GB system RAM. Yuvika RTX3050 Laptop GPU,4GB VRAM. Use one GPU-heavy notebook at a time per machine. The original split gave Advi baseline/Phase2 and larger architecture grid; Yuvika frequency diagnostics, smaller controls and corrected spectral variants. Different hardware and batch sizes/optimization settings mean cross-machine absolute results must not be treated as perfectly matched. Same seeds alone are not enough. Agree on manifest digest and protocol, share histories and per-image validation CSV, configs and code versions. Keep weights locally and back them up.

### 15.1 Existing notebook state and safe settings

Project path D:\Work\journalwork. Dataset RESIDE-6K. Existing frozen phase_results/manifest.csv SHA256:
cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113

Main Phase2b/3/4 notebook settings after all those runs are complete:

~~~python
PERSON = 'Advi'
CHECKPOINT = Path(r'D:\Work\journalwork\checkpoints\proposed_best_WEIGHTS_ONLY.pth')
SEEDS = [42, 43, 44]
RUN_STABLE_DFT_CHECK = False
RUN_PHASE_2B = False
RUN_PHASE_3 = False
FOURIER_EXPERT = 'c02'
RUN_PHASE_4 = False
WAVELET_EXPERT = 'W-wll'
assert digest(OUT/'manifest.csv') == 'cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113'
~~~

Only turn on a phase if intentionally running missing work. Earlier phase3 list contained 5 models; phase4 list included 3 previously completed single experts, then 10 new designs. Training helpers skip completed matching runs; incomplete run is archived and starts fresh, not optimizer-resume unless explicitly implemented.

Phase5 actual notebook had 11 code cells:
1 imports/data; 2 original model; 3 variants; 4 training/loss; 5 settings; 6 shared model code; 7 routers/controls/checks; 8 training; 9 corrected swap tests; 10 verdict; 11 package. Counts refer to code cells, not markdown cell numbering. All 27 training and 12 swap tests completed, so do not run Cell8 again unless intentionally reproducing. Cells1–7 are definitions and checks; run9 only for missing swaps,10/11 if results need regeneration. Already finished them from PowerShell. Do not assume a new kernel retains variables.

The finalist notebook is a separate file; read its current settings before training and do not accidentally overwrite the five-epoch results or compare incompatible manifests. No 30-epoch final outputs supplied yet.

### 15.2 Useful PowerShell checks after Jupyter crashes

A browser/Jupyter disconnection does not delete completed checkpoint files. A surviving Python process is not proof of continued training. Check CSV history and modification timestamps, expected epoch sequence, correct config, then filesystem/GPU status. Avoid launching two training jobs while one may still run. A directory can exist even when zero epochs are recorded.

~~~powershell
cd D:\Work\journalwork
Get-ChildItem .\phase_results -Directory -Filter "P2b_*_5ep_l1" |
    ForEach-Object {
        $h = Join-Path $_.FullName 'history.csv'
        if (Test-Path $h) {
            $r = @(Import-Csv $h)
            [pscustomobject]@{
                Run=$_.Name; Epochs=$r.Count
                Best_PSNR=($r | ForEach-Object {[double]$_.psnr} | Measure-Object -Maximum).Maximum
                Updated=(Get-Item $h).LastWriteTime
            }
        }
    } | Format-Table -AutoSize
Get-ChildItem .\phase_results -Recurse -Filter history.csv |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 5 FullName, LastWriteTime
Get-Date
nvidia-smi
~~~

Replace the folder filter with precise expected run names for other phases. Do not count archived/retry folders or reused phase3 singles twice. Phase2b Advi 21/21; phase3 15/15; phase4 30/30 new; phase5 27/27; swap12/12. Each five-epoch run should have exactly 5 unique ordered epochs and correct configs/seed/manifest SHA, both checkpoints and complete validation CSV (900 rows). Existence checks alone do not validate a checkpoint. Latest history update may lag while first epoch is still training/validating. GPU utilization fluctuates.

When output widgets fail, use from tqdm import tqdm (text mode), not notebook widget if environment lacks widget support. Progress once per batch and validation lines with flush can help. Existing logs show 2550 batches per epoch when batch2 over5100 train. P2b and later notebook configs may differ; inspect saved config. Peak allocated GPU memory is not total reserved CUDA memory or full system RAM requirement.

Windows WinError1455 importing torch: system paging file too small for loading DLLs (cufft64_11.dll), not evidence of corrupted trained weights. Close unnecessary jobs/apps, verify disk availability and paging settings, restart if required; inspect CSVs without importing torch. Don't delete checkpoints.
FileNotFoundError: check Path.cwd() and actual checkpoint path before any weights_only fallback. The correct weights-only file was under checkpoints/, not project root.
UnpicklingError: older checkpoint included NumPy scalar metadata not accepted by safe weights-only loading. For own trusted original files only, inspect metadata/allowed types and convert once to tensor state dict or use narrowly scoped safe loading. Do not disable weights_only for unknown or untrusted checkpoints. Architecture strict loading and per-tensor comparisons are stronger than merely identical epoch/PSNR metadata.

### 15.3 Running remaining notebook code without Jupyter

This worked after Jupyter frontend crashed. Extract only selected code cells into a local script, with a simple display shim (notebooks rely on display being pre-imported) and correct dependencies, then run unbuffered.

~~~powershell
cd D:\Work\journalwork
@'
import json
from pathlib import Path
nb = json.loads(Path("advi_phase5_router_test.ipynb").read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
for i, cell in enumerate(cells, 1):
    print(i, cell[:120])
'@ | python -
~~~

Inspect cells before execution. In the successful Phase5 terminal script, cells1–7,9–11 were executed, Cell8 skipped. NameError display fixed by importing from IPython.display or supplying display=print. tqdm also explicitly imported in corrected Cell9. The script was saved locally as phase5_finish.py and run with python -u. Phase5 cell9 found 12/12 completed and skipped them, then cell10/11 produced verdict and ZIP. No need to repeat now. Fresh terminal Python sessions are separate processes, so definitions still need to execute in the same process as dependent code. Never blindly execute all notebook cells on import.

### 15.4 Save/share and experiment hygiene

- Every run: config.json, history.csv, best.pt, last.pt, best_validation.csv. Store architecture, seed, hyperparameters/data digest, actual preprocessing/eval, device, package versions and code hash. Save on each epoch and prefer atomic writes for new work.
- Preserve test set for final evaluation. Freeze new configurations and decision rules before seeing results. Use new names for protocol changes. Do not overwrite old preliminary results, label them confounded if appropriate.
- Keep full checkpoints locally, share smaller metrics ZIP with collaborator. Avoid stale or partial folder inclusion. Archive incomplete runs instead of deleting.
- To copy backup: create timestamp directory and copy exact intended complete run folders plus manifest. Verify count and file hashes; keep separate storage for loss prevention.
- Preserve the exact 30-epoch notebook version/config and longer-run output separately. Full results and predictions need to be provided to a fresh chat for deeper analysis.
- All project choices should be explainable. We are aiming to learn ML research methodology, not to accumulate training runs as an end in themselves.

---

## 16. Essential research concepts and lessons to remember

| Concept | What it means in this project |
|---|---|
| Ablation | Remove or change just one intended component, compare fairly. Initial Phase 2 changed many other things and was not a clean ablation. |
| Baseline | The exact reference system and protocol, not simply the highest previously reported number. |
| Parameter matching | Compare gates/networks of comparable capacity; still need training and descriptor matching. |
| Mechanism vs correlation | Fourier statistics correlate with haze, but need interventions/controls to establish the useful causal operation. |
| Numerical stability | Avoid overflow/nonfinite values and unsupported operations without changing intended math. Separate stability from learning expressiveness. |
| Initialization | Starting gain 1 vs .5 changes activation scale and gradient behavior; zero-initialized last gate delays earlier gradient updates. |
| Selection bias | Selecting the best checkpoint and architecture on validation makes that validation score optimistic; use untouched test. |
| Paired comparison | Same image/scene evaluated with both models; examine difference rather than just unrelated averages. |
| Seed SD | Variation across independently trained models, not uncertainty across images. Three seeds useful but limited. |
| Group bootstrap | Resample entire groups of related images, not duplicates as if independent; obtain uncertainty of paired deltas. |
| Oracle | Hypothetical selector using unavailable GT to choose best model for every image. Upper bound for that candidate pool, not deployable. |
| Soft routing | All branches run; learned gains change their influence. No automatic efficiency saving. |
| Hard/conditional execution | Explicitly decide whether to execute branches; measure actual savings. Not implemented in Phase5. |
| Expert specialization | A conditional predictive/causal property to demonstrate, not a label guaranteed by spatial/Fourier/wavelet mathematics. |
| Negative result | Well-controlled experiment finds hypothesized gain unsupported. Useful knowledge, not automatic research failure. |
| Pareto efficiency | A model is attractive if no alternative is both faster/smaller and higher quality under matched conditions. F-only deserves scrutiny. |
| Generalization | Good results on new scenes/domains and real data, with no tuning leakage. Still to demonstrate. |

The core lesson: follow evidence rather than the desire to call a complicated idea novel. The first experiments exposed a mathematically redundant inverse transform; the corrected experiments challenged the assumption that more frequency bands improve quality; Phase3/4 exposed a quality/capacity tradeoff; Phase5 showed that an adaptive gate can genuinely change behavior without yielding a meaningful advantage over a fixed trained model. These are connected research findings, not random unrelated notebooks.

---

## 17. Source files and current evidence boundary

All names below are useful when resuming work. Preserve local files; this document doesn't contain the actual neural network checkpoints or substitute for runnable source code.

| Source | Purpose |
|---|---|
| avssfianal(2).pdf | Original AVSS architecture, reported performance, background. |
| final PERCON(1).pdf | Follow-on PeRConAI deployment/results. |
| avss (1)(1).ipynb; avss (1).ipynb; PeRConAI_run_order (1).ipynb; PeRConAI_run_order.ipynb | Historical training/inference workflow. |
| SpectralRepNet_V2_Pipeline.png | Initial conceptual V2 diagram, not final implemented design. |
| Pasted text(20261220-065408).txt | Earlier journal planning and literature discussion. |
| SpectralRepNet_Phases_0_1_2.zip; 00_baseline.ipynb; 01_frequency_analysis.ipynb; 02_fourier.ipynb | First notebook set. |
| Phase_0_SpectralRepNet_Research_Report.md; README_Focused.md; README_Yuvika.md; README(2).md; README(1).md | Earlier experiment explanations and documentation. |
| SpectralRepNet V2 Yuvika's findings for Advi.pdf | Yuvika frequency diagnostics and original ablation report. |
| Pasted markdown(4).md | Validation audit of original C variants. |
| yuvika_phase2b_results.zip | Corrected nine Yuvika runs, exact histories. |
| advi_phase2b_3_4_training(1).ipynb; (2).ipynb; (3).ipynb | Successive Phase2b/3/4 notebook versions; latest (3) is the one reviewed here. |
| Advi's run guide Phase 2b, 3 and 4 training(1).md | Settings and originally planned divisions. |
| Pasted markdown(5).md; (6).md; (7).md | Intermediate logs for training/screening. |
| Phase3_share_with_yuvika_20261224_180725.zip | Exact15 run results; used for tables. |
| Phase4_share_with_yuvika_20261225_104731.zip | Exact30 new run results; used for tables. |
| advi_phase5_router_test.ipynb | Routing model, controls, code and decision rule. Local corrected swap cell may be newer than uploaded version. |
| Pasted markdown(8).md | Twelve swap tests and their results. |
| advi_finalists_30ep.ipynb | Planned longer training of four static finalist architectures; no final results supplied. |
| share_with_yuvika_20261224_133515.zip | Advi's local Phase2b export, reported 65 files; not uploaded for this handoff. |
| Phase5_share_with_yuvika_20261229_130523.zip | Advi's local Phase5 export, reported 97 files; not uploaded for this handoff. |

Historical claims are transcribed from the papers and previous reports, not independently reproduced here. Verified numerical tables use available logs/ZIPs. Missing full histories, exact CIs, checkpoints, or latest local code are explicitly flagged. No new models were trained for this handoff. This is an archive and research plan, not a new experimental result or an exhaustive current review of literature.

## Prompt to start the next chat with this document

"I am Advi, working with Yuvika on the image-only journal extension of SpectralRepNet (AVSS and PeRConAI). Read this full Markdown handoff as our project context. We completed Phase0, Phase1 diagnostics, Phase2, corrected Phase2b, Phase3, Phase4 and Phase5 (27 training runs and 12 swap tests). Keep our frozen manifest and existing checkpoints; never rerun completed runs without a reason. C02 and W-wll are the chosen screening experts. Soft routing adapts but did not meet our five-epoch superiority criterion. The 30-epoch finalists notebook has been supplied but no results have been given yet. Help me decide the smallest scientifically justified next experiments, starting with controlled expert specialization analysis, then fair longer matched finalists. Explain concepts from fundamentals to research-level detail; distinguish observation, hypothesis, tested result and speculation. Before giving code, check existing notebook code, protocol, controls, metric consistency, precise file names and current outputs. Do not overstate novelty or robustness. I have an RTX5050 8GB and Yuvika has an RTX3050 4GB. Use step-by-step Windows PowerShell/Jupyter instructions as appropriate. Prioritize learning and scientific rigor over volume of experiments."

---

## 18. Numerical appendix: complete available run histories

The following tables are generated from the original exported CSVs (Phase3, Phase4, and Yuvika's corrected Phase2b). Each row gives the complete five-epoch series, not just a selected best. These preserve numerical detail without embedding thousands of redundant console lines. For Phase2b Advi and Phase5, only the histories actually supplied in this conversation are available; all three-seed best results are already in the main tables. Missing data is not reconstructed.

### 18.1 Yuvika corrected Phase 2b

Each sequence is epoch 1 / 2 / 3 / 4 / 5, rounded for readability. Best PSNR is the maximum of the sequence. Elapsed seconds and peak allocated MB as recorded.

| Run (5ep L1) | PSNR by epoch | SSIM by epoch | L1 loss by epoch | Best epoch | Seconds | Peak MB |
|---|---|---|---|---:|---:|---:|
| C_phase3c_off_seed42 | 20.2995 / 20.0324 / 20.9417 / 20.9747 / 21.8418 | 0.79408 / 0.81239 / 0.81854 / 0.82751 / 0.83356 | 0.111300 / 0.094598 / 0.090621 / 0.081856 / 0.077449 | 5 | 1294.5 | 563.0 |
| C_phase3c_off_seed43 | 19.2588 / 20.7137 / 21.5083 / 21.1381 / 21.9111 | 0.75548 / 0.79013 / 0.81643 / 0.81383 / 0.83236 | 0.115928 / 0.095894 / 0.085175 / 0.080330 / 0.077327 | 5 | 3121.0 | 563.0 |
| C_phase3c_off_seed44 | 19.4677 / 20.3891 / 20.5004 / 21.3099 / 21.8468 | 0.75463 / 0.79172 / 0.79381 / 0.81648 / 0.82724 | 0.117136 / 0.096839 / 0.092405 / 0.084305 / 0.079523 | 5 | 1283.3 | 563.0 |
| C_phase3c_seed42 | 20.3000 / 20.0662 / 21.3208 / 21.0818 / 22.0864 | 0.79407 / 0.81240 / 0.82365 / 0.82836 / 0.83672 | 0.111297 / 0.094369 / 0.088368 / 0.080808 / 0.076479 | 5 | 1426.3 | 578.9 |
| C_phase3c_seed43 | 19.2921 / 20.6234 / 21.5655 / 21.3643 / 21.9822 | 0.75425 / 0.78871 / 0.81476 / 0.81612 / 0.83337 | 0.115890 / 0.096404 / 0.085393 / 0.079962 / 0.077016 | 5 | 1617.6 | 578.9 |
| C_phase3c_seed44 | 19.4679 / 20.3958 / 20.8152 / 21.4202 / 22.0058 | 0.75416 / 0.78844 / 0.79813 / 0.82006 / 0.83282 | 0.116974 / 0.096747 / 0.090391 / 0.082689 / 0.078450 | 5 | 3107.1 | 578.9 |
| C_stable3c_seed42 | 20.3038 / 20.0340 / 21.1263 / 20.9543 / 21.9429 | 0.79373 / 0.81217 / 0.82130 / 0.82782 / 0.83693 | 0.111291 / 0.094574 / 0.090274 / 0.081519 / 0.076928 | 5 | 1503.0 | 562.9 |
| C_stable3c_seed43 | 19.3085 / 20.4977 / 21.3897 / 20.8905 / 21.8688 | 0.75643 / 0.78966 / 0.81470 / 0.81066 / 0.83202 | 0.115865 / 0.097319 / 0.086515 / 0.081442 / 0.077941 | 5 | 1290.6 | 562.9 |
| C_stable3c_seed44 | 19.4618 / 20.3652 / 20.8702 / 21.3376 / 21.9190 | 0.75330 / 0.78860 / 0.80196 / 0.81868 / 0.82760 | 0.117139 / 0.096811 / 0.089620 / 0.082848 / 0.078955 | 5 | 2341.5 | 562.9 |

### 18.2 Phase 3

Each sequence is epoch 1 / 2 / 3 / 4 / 5, rounded for readability. Best PSNR is the maximum of the sequence. Elapsed seconds and peak allocated MB as recorded.

| Run (5ep L1) | PSNR by epoch | SSIM by epoch | L1 loss by epoch | Best epoch | Seconds | Peak MB |
|---|---|---|---|---:|---:|---:|
| X_par_F-c02_seed42 | 20.9825 / 20.8915 / 22.3973 / 22.8454 / 22.4592 | 0.79395 / 0.82153 / 0.83767 / 0.84658 / 0.84458 | 0.109573 / 0.083382 / 0.078037 / 0.073818 / 0.071262 | 4 | 610.8 | 472.7 |
| X_par_F-c02_seed43 | 20.0832 / 21.6956 / 22.2919 / 22.0264 / 21.8646 | 0.76407 / 0.80391 / 0.82112 / 0.82319 / 0.83536 | 0.111191 / 0.085228 / 0.079305 / 0.076211 / 0.073699 | 3 | 639.5 | 472.7 |
| X_par_F-c02_seed44 | 20.7106 / 21.7999 / 21.8878 / 22.0384 / 22.8185 | 0.76182 / 0.80674 / 0.82056 / 0.83314 / 0.84047 | 0.108996 / 0.084275 / 0.079070 / 0.075119 / 0.072252 | 5 | 644.1 | 472.7 |
| X_par_S_seed42 | 20.2690 / 20.0363 / 20.5318 / 20.3264 / 20.9736 | 0.79121 / 0.81018 / 0.81614 / 0.81882 / 0.82350 | 0.111803 / 0.095092 / 0.092855 / 0.090380 / 0.088746 | 5 | 726.1 | 466.4 |
| X_par_S_seed43 | 19.2397 / 20.0647 / 20.2611 / 20.6628 / 20.4138 | 0.75557 / 0.79330 / 0.80567 / 0.81377 / 0.81356 | 0.116098 / 0.098564 / 0.094659 / 0.092782 / 0.091242 | 4 | 642.9 | 466.4 |
| X_par_S_seed44 | 19.4879 / 20.2163 / 20.6363 / 20.0982 / 20.9698 | 0.75148 / 0.78875 / 0.80389 / 0.80642 / 0.81460 | 0.117275 / 0.097693 / 0.094446 / 0.092249 / 0.089951 | 5 | 640.3 | 466.4 |
| X_par_W-wall_seed42 | 20.3025 / 20.0785 / 20.6334 / 20.5701 / 21.1572 | 0.79041 / 0.81045 / 0.81401 / 0.81896 / 0.82431 | 0.111745 / 0.094238 / 0.091582 / 0.088583 / 0.087088 | 5 | 631.3 | 474.9 |
| X_par_W-wall_seed43 | 19.2772 / 20.1397 / 20.4099 / 20.8376 / 20.6057 | 0.75719 / 0.79253 / 0.80487 / 0.81313 / 0.81280 | 0.115916 / 0.097322 / 0.093051 / 0.091096 / 0.089195 | 4 | 653.8 | 474.9 |
| X_par_W-wall_seed44 | 19.6151 / 20.3764 / 20.7663 / 20.3390 / 21.0685 | 0.74990 / 0.78749 / 0.80398 / 0.80533 / 0.81235 | 0.116685 / 0.096637 / 0.093231 / 0.090600 / 0.088209 | 5 | 649.9 | 474.9 |
| X_par_W-wgd_seed42 | 20.2925 / 20.1308 / 20.6408 / 20.6128 / 21.2065 | 0.78994 / 0.81185 / 0.81727 / 0.82352 / 0.82775 | 0.111874 / 0.094310 / 0.091557 / 0.088437 / 0.086907 | 5 | 629.5 | 481.9 |
| X_par_W-wgd_seed43 | 19.2937 / 20.0430 / 20.3293 / 20.8376 / 20.5915 | 0.75691 / 0.79178 / 0.80535 / 0.81564 / 0.81574 | 0.116403 / 0.097974 / 0.093841 / 0.091786 / 0.089924 | 4 | 652.0 | 481.9 |
| X_par_W-wgd_seed44 | 19.6514 / 20.2540 / 20.6431 / 20.3273 / 21.0465 | 0.75205 / 0.78534 / 0.80269 / 0.80710 / 0.81510 | 0.117144 / 0.097011 / 0.094054 / 0.091518 / 0.088920 | 5 | 644.5 | 481.9 |
| X_par_W-wll_seed42 | 20.2617 / 20.1013 / 20.6256 / 20.5547 / 21.2118 | 0.78967 / 0.81023 / 0.81613 / 0.82176 / 0.82734 | 0.111799 / 0.094441 / 0.091895 / 0.088859 / 0.087078 | 5 | 618.8 | 467.4 |
| X_par_W-wll_seed43 | 19.3189 / 20.0846 / 20.3717 / 20.8615 / 20.6129 | 0.75612 / 0.79109 / 0.80686 / 0.81569 / 0.81480 | 0.116508 / 0.097926 / 0.093715 / 0.091525 / 0.089575 | 4 | 646.5 | 467.4 |
| X_par_W-wll_seed44 | 19.6343 / 20.2626 / 20.7007 / 20.3635 / 21.0687 | 0.75078 / 0.78511 / 0.80679 / 0.80899 / 0.81602 | 0.117461 / 0.097235 / 0.093971 / 0.091445 / 0.089031 | 5 | 646.3 | 467.4 |

### 18.3 Phase 4

Each sequence is epoch 1 / 2 / 3 / 4 / 5, rounded for readability. Best PSNR is the maximum of the sequence. Elapsed seconds and peak allocated MB as recorded.

| Run (5ep L1) | PSNR by epoch | SSIM by epoch | L1 loss by epoch | Best epoch | Seconds | Peak MB |
|---|---|---|---|---:|---:|---:|
| X_par_F-c02_W-wll_seed42 | 20.4928 / 20.7898 / 22.0794 / 22.5047 / 22.0626 | 0.79830 / 0.82261 / 0.83460 / 0.84455 / 0.83041 | 0.111712 / 0.087471 / 0.081188 / 0.076353 / 0.073101 | 4 | 628.0 | 476.7 |
| X_par_F-c02_W-wll_seed43 | 19.4281 / 21.2130 / 22.0861 / 21.7483 / 22.7907 | 0.75703 / 0.79756 / 0.82088 / 0.81916 / 0.84334 | 0.116581 / 0.090691 / 0.081573 / 0.076912 / 0.073484 | 5 | 624.4 | 476.7 |
| X_par_F-c02_W-wll_seed44 | 19.9484 / 21.2857 / 21.4912 / 22.1741 / 22.5267 | 0.74891 / 0.79720 / 0.81126 / 0.83187 / 0.83419 | 0.115872 / 0.088337 / 0.081865 / 0.077035 / 0.073303 | 5 | 633.7 | 476.7 |
| X_par_S_F-c02_W-wll_seed42 | 20.3631 / 20.7652 / 22.1331 / 22.6171 / 22.1661 | 0.79555 / 0.81965 / 0.83449 / 0.84325 / 0.83327 | 0.111074 / 0.091254 / 0.081442 / 0.075729 / 0.072188 | 4 | 633.7 | 478.4 |
| X_par_S_F-c02_W-wll_seed43 | 19.3374 / 21.0381 / 22.0033 / 21.5466 / 22.2398 | 0.75630 / 0.79375 / 0.81583 / 0.81502 / 0.83505 | 0.115824 / 0.092118 / 0.081894 / 0.077609 / 0.074856 | 5 | 636.7 | 478.4 |
| X_par_S_F-c02_W-wll_seed44 | 19.7443 / 21.2345 / 21.4112 / 22.0725 / 22.6283 | 0.75688 / 0.79785 / 0.80930 / 0.83013 / 0.83781 | 0.116464 / 0.089134 / 0.081497 / 0.076801 / 0.073132 | 5 | 644.5 | 478.4 |
| X_par_S_F-c02_seed42 | 20.3917 / 20.6654 / 22.3378 / 22.6643 / 22.2213 | 0.79711 / 0.81851 / 0.83937 / 0.84754 / 0.84012 | 0.111181 / 0.087755 / 0.080344 / 0.075062 / 0.071902 | 4 | 772.3 | 474.4 |
| X_par_S_F-c02_seed43 | 19.6210 / 21.2521 / 22.1234 / 21.7450 / 22.3321 | 0.76071 / 0.80059 / 0.82228 / 0.82372 / 0.84244 | 0.115594 / 0.089675 / 0.081689 / 0.077155 / 0.074423 | 5 | 621.5 | 474.4 |
| X_par_S_F-c02_seed44 | 20.1914 / 21.4245 / 21.7184 / 21.8027 / 22.5319 | 0.74852 / 0.79894 / 0.81117 / 0.82449 / 0.83582 | 0.115094 / 0.087618 / 0.081809 / 0.076985 / 0.073782 | 5 | 625.9 | 474.4 |
| X_par_S_W-wll_seed42 | 20.3854 / 20.0721 / 20.6807 / 20.5721 / 21.2026 | 0.79438 / 0.81295 / 0.81566 / 0.82018 / 0.82647 | 0.111428 / 0.094238 / 0.091349 / 0.088314 / 0.086748 | 5 | 644.9 | 469.1 |
| X_par_S_W-wll_seed43 | 19.2993 / 20.0774 / 20.4471 / 20.8374 / 20.4620 | 0.75796 / 0.79082 / 0.80443 / 0.81464 / 0.81088 | 0.115855 / 0.097622 / 0.093319 / 0.091348 / 0.089691 | 4 | 627.3 | 469.1 |
| X_par_S_W-wll_seed44 | 19.5902 / 20.4019 / 20.7592 / 20.1181 / 21.0656 | 0.75373 / 0.78946 / 0.80326 / 0.80257 / 0.81283 | 0.116932 / 0.096523 / 0.093126 / 0.090913 / 0.088702 | 5 | 634.7 | 469.1 |
| X_seq_F-c02_S_W-wll_seed42 | 20.2994 / 20.7718 / 22.2214 / 22.8787 / 22.6350 | 0.77393 / 0.81949 / 0.83478 / 0.84580 / 0.84342 | 0.111911 / 0.086394 / 0.079634 / 0.074130 / 0.070808 | 4 | 740.3 | 486.4 |
| X_seq_F-c02_S_W-wll_seed43 | 19.5368 / 21.6255 / 22.1538 / 21.6796 / 22.4204 | 0.75415 / 0.80235 / 0.81990 / 0.81753 / 0.83475 | 0.112570 / 0.086847 / 0.079935 / 0.076410 / 0.073347 | 5 | 651.8 | 486.4 |
| X_seq_F-c02_S_W-wll_seed44 | 20.4055 / 21.5318 / 21.7861 / 22.2026 / 22.6176 | 0.75504 / 0.79859 / 0.81627 / 0.82998 / 0.83757 | 0.112292 / 0.086303 / 0.080939 / 0.076530 / 0.073647 | 5 | 639.0 | 486.4 |
| X_seq_F-c02_W-wll_S_seed42 | 20.8343 / 20.8364 / 22.4640 / 22.9539 / 22.7503 | 0.79147 / 0.82259 / 0.84021 / 0.84832 / 0.84478 | 0.110781 / 0.084685 / 0.078309 / 0.073070 / 0.070045 | 4 | 634.9 | 486.4 |
| X_seq_F-c02_W-wll_S_seed43 | 19.5974 / 21.6003 / 22.1414 / 21.6743 / 22.5582 | 0.75678 / 0.80337 / 0.82361 / 0.82000 / 0.84191 | 0.112273 / 0.086624 / 0.079814 / 0.076208 / 0.073292 | 5 | 654.1 | 486.4 |
| X_seq_F-c02_W-wll_S_seed44 | 20.5158 / 21.6115 / 21.7095 / 22.1211 / 22.5445 | 0.75966 / 0.80359 / 0.81766 / 0.82941 / 0.83700 | 0.112472 / 0.086034 / 0.080837 / 0.076731 / 0.074083 | 5 | 759.3 | 585.1 |
| X_seq_S_F-c02_W-wll_seed42 | 21.1248 / 21.2104 / 22.5087 / 22.9685 / 22.9891 | 0.78743 / 0.82118 / 0.83275 / 0.84506 / 0.84482 | 0.107438 / 0.082378 / 0.077264 / 0.072916 / 0.069722 | 5 | 634.6 | 485.4 |
| X_seq_S_F-c02_W-wll_seed43 | 19.7352 / 21.7440 / 22.4461 / 22.0968 / 22.6451 | 0.75773 / 0.80414 / 0.82342 / 0.82448 / 0.83915 | 0.112942 / 0.086331 / 0.078795 / 0.074904 / 0.072310 | 5 | 634.8 | 485.4 |
| X_seq_S_F-c02_W-wll_seed44 | 20.7666 / 21.8011 / 22.0458 / 22.2454 / 23.0210 | 0.75409 / 0.79973 / 0.81605 / 0.82812 / 0.84254 | 0.110971 / 0.084668 / 0.078650 / 0.074622 / 0.071357 | 5 | 644.5 | 485.4 |
| X_seq_S_W-wll_F-c02_seed42 | 21.0474 / 21.1292 / 22.4000 / 22.9806 / 22.9262 | 0.79173 / 0.82157 / 0.83157 / 0.84496 / 0.84521 | 0.109389 / 0.084536 / 0.078667 / 0.073896 / 0.071055 | 4 | 634.1 | 485.4 |
| X_seq_S_W-wll_F-c02_seed43 | 19.6227 / 21.6143 / 22.2965 / 22.3324 / 22.7660 | 0.75381 / 0.79491 / 0.81639 / 0.82061 / 0.83820 | 0.113833 / 0.088709 / 0.080738 / 0.076430 / 0.073043 | 5 | 634.9 | 485.4 |
| X_seq_S_W-wll_F-c02_seed44 | 20.5857 / 21.6628 / 21.8810 / 22.2724 / 23.0003 | 0.75476 / 0.79735 / 0.81470 / 0.83184 / 0.84006 | 0.114759 / 0.085958 / 0.080820 / 0.076102 / 0.072579 | 5 | 655.9 | 485.4 |
| X_seq_W-wll_F-c02_S_seed42 | 21.1273 / 21.2103 / 22.5258 / 23.0680 / 23.0117 | 0.78891 / 0.82142 / 0.83388 / 0.84707 / 0.84578 | 0.107545 / 0.083362 / 0.078173 / 0.073179 / 0.070124 | 4 | 636.4 | 493.4 |
| X_seq_W-wll_F-c02_S_seed43 | 19.6217 / 21.5810 / 22.2643 / 22.1350 / 22.2161 | 0.75683 / 0.80268 / 0.82181 / 0.82481 / 0.83603 | 0.113472 / 0.087051 / 0.079876 / 0.076268 / 0.073352 | 3 | 639.7 | 493.4 |
| X_seq_W-wll_F-c02_S_seed44 | 20.8072 / 21.7317 / 22.0466 / 22.1791 / 22.6338 | 0.76225 / 0.80034 / 0.81859 / 0.82626 / 0.83629 | 0.111128 / 0.084856 / 0.080071 / 0.075977 / 0.072632 | 5 | 637.4 | 593.1 |
| X_seq_W-wll_S_F-c02_seed42 | 20.9272 / 20.8482 / 22.1533 / 22.7690 / 22.9223 | 0.79228 / 0.81901 / 0.82572 / 0.84377 / 0.84384 | 0.109862 / 0.086037 / 0.079926 / 0.075199 / 0.072413 | 5 | 635.9 | 493.4 |
| X_seq_W-wll_S_F-c02_seed43 | 19.4372 / 21.5732 / 22.2806 / 22.5280 / 22.9837 | 0.74723 / 0.80000 / 0.82253 / 0.82926 / 0.84273 | 0.115222 / 0.088370 / 0.080737 / 0.076931 / 0.073725 | 5 | 638.5 | 493.4 |
| X_seq_W-wll_S_F-c02_seed44 | 20.4776 / 21.5900 / 21.8879 / 21.7766 / 22.7080 | 0.75332 / 0.79782 / 0.81613 / 0.82562 / 0.83702 | 0.114677 / 0.086759 / 0.082477 / 0.078220 / 0.074310 | 5 | 637.2 | 593.1 |

### 18.4 Additional initial Phase 2 logs (Advi)

The Phase 2 PSNR and best-epoch table is in Section 6. All logged per-epoch L1 and SSIM values are reproduced here (rounded as shown in the original progress logs).

| Model | L1 epochs 1–5 | SSIM epochs 1–5 |
|---|---|---|
| C01 original | 0.107126 / 0.090598 / 0.080549 / 0.074970 / 0.071281 | 0.810481 / 0.826170 / 0.836249 / 0.846348 / 0.840810 |
| C02 inverse_free | 0.107206 / 0.087923 / 0.079541 / 0.074568 / 0.070747 | 0.810531 / 0.828706 / 0.839738 / 0.846415 / 0.844234 |
| C03 spatial | 0.107610 / 0.094214 / 0.091636 / 0.089132 / 0.087157 | 0.807055 / 0.817515 / 0.821591 / 0.821018 / 0.825208 |
| C04 band3 | 0.107051 / 0.092034 / 0.082730 / 0.077263 / 0.072224 | 0.810354 / 0.823996 / 0.833830 / 0.840869 / 0.841346 |
| C05 band8 | 0.106784 / 0.090370 / 0.082842 / 0.078450 / 0.074514 | 0.811719 / 0.825357 / 0.835560 / 0.839739 / 0.837885 |
| C06 stable3 | 0.107196 / 0.093955 / 0.090973 / 0.085000 / 0.078504 | 0.808270 / 0.817883 / 0.820444 / 0.824564 / 0.823219 |
| C07 phase3 | 0.107192 / 0.093973 / 0.090959 / 0.087247 / 0.080875 | 0.808456 / 0.817860 / 0.821271 / 0.820754 / 0.826432 |

### 18.5 Advi Phase 2b available epoch logs

The chat contains full seed42 histories for the first five designs and the first two epochs of tied3c. All seeds and all seven designs completed later, confirmed by PowerShell. See Section 8 for final best results.

| Model (seed42) | L1 epochs 1–5 | PSNR epochs 1–5 | SSIM epochs 1–5 |
|---|---|---|---|
| original | 0.111776 / 0.094540 / 0.084529 / 0.076037 / 0.072124 | 20.2850 / 20.1276 / 22.0388 / 22.5065 / 22.6890 | 0.79339 / 0.81143 / 0.83307 / 0.84414 / 0.84306 |
| band3 | 0.111314 / 0.094542 / 0.089965 / 0.081045 / 0.076378 | 20.2934 / 20.0770 / 21.1596 / 21.3084 / 22.1200 | 0.79356 / 0.81349 / 0.82144 / 0.83125 / 0.83887 |
| band1c | 0.111303 / 0.094773 / 0.090136 / 0.080944 / 0.076464 | 20.2492 / 20.0910 / 21.2378 / 21.1197 / 21.8787 | 0.79151 / 0.81239 / 0.82299 / 0.83048 / 0.83479 |
| spatial1c | 0.110728 / 0.088913 / 0.083944 / 0.080355 / 0.078499 | 20.4519 / 20.8472 / 21.6456 / 21.6724 / 21.8940 | 0.79039 / 0.81841 / 0.82659 / 0.83572 / 0.83485 |
| band8c | 0.111206 / 0.093512 / 0.086332 / 0.080025 / 0.076249 | 20.2961 / 20.3208 / 21.4606 / 21.1274 / 21.9453 | 0.79333 / 0.81362 / 0.82526 / 0.83033 / 0.83447 |
| tied3c | 0.111362 / 0.094618 / not supplied | 20.2974 / 20.0951 / not supplied | 0.79503 / 0.81171 / not supplied |

Phase5 first recorded full run, R_par_fixed seed42: L1 .111026/.090826/.081771/.076395/.072622; PSNR20.3959/20.7524/22.0150/22.4818/22.3019; SSIM .795856/.818985/.833132/.841039/.838267; 861.4s total, peak601.1MB. All other Phase5 best values are recorded in Section11, full histories remain local.

---

**End of handoff.** Before making any new claims, check the corresponding current CSV and code versions. This document records the work to date, not new results.
