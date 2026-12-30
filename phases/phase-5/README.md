# Phase 5 — Direct router test and controls

**Question:** Do jointly trained adaptive routers beat fixed weights and the best sequential baseline, and do they use image-specific weights?

After Gate B failed, this direct test was added to assess trained routing. The recorded pass rule required the same router to beat fixed weights and S → W → F by at least 0.2 dB with the specified confidence and seed criteria, and to outperform average and swapped weights. The local execution log reports 900 validation images and completed swap tests.

| Design | Mean PSNR ± seed SD | Seeds 42 / 43 / 44 |
|---|---:|---|
| Sequential region router | 22.992 ± 0.171 | 23.181 / 22.848 / 22.946 |
| Sequential fixed weights | 22.960 ± 0.124 | 23.060 / 22.822 / 22.998 |
| S → W → F baseline | 22.916 ± 0.130 | 22.981 / 22.766 / 23.000 |
| Sequential image router | 22.808 ± 0.182 | 22.955 / 22.605 / 22.865 |

The log reports that all four tested routers adapted, but their gains were too small or not repeatable under the rule: **routing was not needed at this training budget**. This does not prove routing cannot work at other budgets. The Fourier gate exceeded the spatial gate by 0.361 dB [0.264, 0.459], and S → W → F exceeded S → W → spatial gate by 0.649 dB [0.551, 0.745] (95% paired intervals); both comparisons were positive for all seeds. These controls support an advantage of the tested Fourier gate over the tested spatial gate at this budget, without establishing the general necessity of Fourier processing.

![Sequential routing and fixed designs, with seed standard deviations](results/router-screen.svg)

The region router minus its learned fixed counterpart was +0.121, +0.026 and −0.052 dB for seeds 42, 43 and 44. The error bars show seed standard deviations, not paired confidence intervals. [Figure-generation script](../../docs/make-result-figures.ps1).

## What was tested

The nine designs comprise fixed, image-adaptive and region-adaptive weights in both parallel and fixed-order sequential models, plus three controls: no bottleneck, a spatial-statistic gate, and S → W → spatial gate. There were 27 training runs and 12 corrected adaptive-weight swap tests. The adaptive routers use learned feature statistics; they do not estimate physical transmission. All expert operations still execute, so these experiments do not establish conditional-compute savings or dynamic expert ordering.

The intervention tests held each trained model fixed and compared its own weights with average training-image weights and weights from other validation images. Region models also compared their own spatial weights with spatially flattened weights. Own weights outperformed these interventions in all seeds, demonstrating functional dependence within those models. This is compatible with the separately trained fixed model matching or exceeding adaptive models: disrupting a trained model is not the same comparison as training a fixed one.

| Adaptive model | Own minus mean weights | Own minus swapped weights | Own minus spatially flattened |
|---|---:|---:|---:|
| Parallel image | +2.007 | +2.841 | — |
| Parallel region | +1.573 | +2.231 | +0.183 |
| Sequential image | +0.934 | +1.858 | — |
| Sequential region | +0.735 | +1.188 | +0.141 |

Numbers are mean paired per-image PSNR differences in dB, averaged across seeds; see the [full comparisons](results/advi/phase5_comparisons.csv) and per-run `swap_test.csv` files for details. The adaptive comparisons use 98.75% scene-group bootstrap intervals and controls use 95%; these do not fully characterize uncertainty over future training seeds. The practical threshold was a project decision recorded before Phase 5 training, not an external registration or universal standard.

[Execution and verdict](results/phase5_finish_log.txt) · [All paired comparisons](results/advi/phase5_comparisons.csv) · [Phase 5 notebook](notebooks/advi_phase5_router_test.ipynb) · [Results archive](archives/Phase5_share_with_yuvika_20261229_130523.zip) · [Protocol and pass rule](../../shared/reports/phase3_4_conclusions_and_next_steps.md)

**Next:** independently validate the export and comparisons, complete the planned 30-epoch finalist runs, select using validation results, then evaluate deployment and open the held-out test split according to the recorded plan. The local evidence reviewed so far does not establish those steps are complete.
