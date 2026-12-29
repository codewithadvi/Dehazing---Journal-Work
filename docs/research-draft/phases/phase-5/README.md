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

[Execution and verdict](../../../../phase5_finish_log.txt) · [All paired comparisons](../../../../phase_results/phase5_comparisons.csv) · [Phase 5 notebook](../../../../advi_phase5_router_test.ipynb) · [Results archive](../../../../Phase5_share_with_yuvika_20261229_130523.zip) · [Protocol and pass rule](../../../../phase3_4_conclusions_and_next_steps.md)

**Next:** independently validate the export and comparisons, complete the planned 30-epoch finalist runs, select using validation results, then evaluate deployment and open the held-out test split according to the recorded plan. The local evidence reviewed so far does not establish those steps are complete.
