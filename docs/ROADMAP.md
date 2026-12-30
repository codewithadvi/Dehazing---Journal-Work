# Research roadmap

[Project overview](../README.md) · [Full handoff and numerical appendix](../shared/reports/SpectralRepNet_V2_Complete_Research_Handoff.md)

This is a research plan, not a claim that the proposed experiments are complete. Keep the existing manifest, checkpoints and preprocessing; do not rerun completed experiments without a specific reason.

## 1. Explain the existing results

Use the saved Phase 3–5 models on validation data. Compare paired PSNR, SSIM, edges, color and residual artifacts across models and scene groups. Create controlled, explicitly synthetic haze conditions on held-out clear scenes while keeping scene content fixed; vary haze severity and spatial variation. Examine whether model advantages and router gains change consistently with those conditions. Use separate discovery and confirmation groups for any selected descriptors, and group bootstrap by scene. Synthetic transmission is analysis metadata, not a real-world input available to the model.

Test router interventions and oracle ceilings using matched candidate pools and seeds. An oracle uses reference information unavailable at inference; it indicates possible headroom, not achievable routing performance. Functional dependence on router gains does not establish superiority to a separately trained fixed model.

## 2. Choose a small, fair finalist set

The existing [30-epoch notebook](../phases/phase-5/next-steps/advi_finalists_30ep.ipynb) proposes four fixed designs across three seeds. No results are confirmed in the handoff. Inspect its current code and configuration before running. A 30-epoch static model cannot fairly settle a routing claim against a five-epoch router: if that question remains important, train matched fixed and region-adaptive versions under the same longer protocol and repeat the interventions.

Consider screening the omitted two-expert sequences before committing to the larger three-expert sequence. Prioritize candidates using the specialization evidence and compare parameter count, actual cost, training budget and quality. Longer training is a screen, not proof of convergence.

## 3. Improve and evaluate the selected model

After selecting topology, compare loss components one at a time under matched conditions, including L1, frequency, edge and perceptual terms as justified. Verify preprocessing and loss scales. Train and select on the designated training/validation splits, freeze choices, then evaluate the reserved test split. Investigate zero-shot external paired and real-haze datasets with verified splits and licenses; keep fine-tuning and test data separate. Evaluate downstream detection using labels and the same frozen detector, including failures, not just visual appearance.

## 4. Deployment and scientific contribution

Validate fusion and export numerically against reference output; evaluate precision and calibration with actual runtime operators. Measure latency distributions, throughput, memory, energy and restoration quality on the target device using matched settings. The stable DFT result so far is a PyTorch FP16 result, not a demonstrated TensorRT or Jetson speedup.

Review primary literature and the authors' previous AVSS and PeRConAI work before claiming novelty. A hypothetical physically informed router, conditional execution, dynamic order, Mamba/SSM modules, and video are possible future directions, not completed components. Conditional computation requires measuring actual skipped work and cost, not merely multiplying a computed branch by zero.
