# WM_MovingFL36_ActionCond_ACWM

**Phase 2 item `Action_Conditioned_World_Model (+ Counterfactual_Prediction)` - S-verification (works + converges on simple data) on Moving-FL36 (synthetic glyph video)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Action_Conditioned_World_Model (+ Counterfactual_Prediction) | M04 prediction.world_dynamics | self_supervised (future frame) | from_scratch | pass | 0.441 mean over 11 seeds (range 0.395 - 0.462) |

## Method

CNN encoder on frames t-1, t; the action (agent displacement) enters by FiLM; decoder predicts frame t+1. Evaluation: 8-step open-loop rollout on test sequences; skill = 1 - MSE(model) / MSE(repeat last frame). Counterfactual check: the same rollout with shuffled actions must be worse (cf_ratio > 1).

Paper: Action-conditioned video prediction, e.g. Oh et al., NeurIPS 2015 (arXiv:1507.08750); FiLM: Perez et al. 2018 (arXiv:1709.07871)

## Results (Moving-FL36 (FL36 object crops moving on a 64 x 64 canvas, 10 frames; 256 test sequences))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| wm_acwm_10k | 777 | pass | rollout_skill_vs_copy | 0.431 | 0.082 -> 0.064 | 0.03 | eval_skill=0.431, eval_mse_model=617.654, eval_mse_copy_last=1086.370, cf_ratio=1.156, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s778 | 778 | pass | rollout_skill_vs_copy | 0.447 | 0.082 -> 0.064 | 0.03 | eval_skill=0.447, eval_mse_model=600.957, eval_mse_copy_last=1086.370, cf_ratio=1.144, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s779 | 779 | pass | rollout_skill_vs_copy | 0.434 | 0.081 -> 0.064 | 0.03 | eval_skill=0.434, eval_mse_model=614.545, eval_mse_copy_last=1086.370, cf_ratio=1.215, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s781 | 781 | pass | rollout_skill_vs_copy | 0.451 | 0.083 -> 0.064 | 0.03 | eval_skill=0.451, eval_mse_model=596.521, eval_mse_copy_last=1086.370, cf_ratio=1.211, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s782 | 782 | pass | rollout_skill_vs_copy | 0.447 | 0.081 -> 0.064 | 0.03 | eval_skill=0.447, eval_mse_model=601.061, eval_mse_copy_last=1086.370, cf_ratio=1.197, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s783 | 783 | pass | rollout_skill_vs_copy | 0.446 | 0.083 -> 0.064 | 0.03 | eval_skill=0.446, eval_mse_model=602.306, eval_mse_copy_last=1086.370, cf_ratio=1.186, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s784 | 784 | pass | rollout_skill_vs_copy | 0.448 | 0.082 -> 0.064 | 0.03 | eval_skill=0.448, eval_mse_model=600.105, eval_mse_copy_last=1086.370, cf_ratio=1.172, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s785 | 785 | pass | rollout_skill_vs_copy | 0.462 | 0.082 -> 0.064 | 0.03 | eval_skill=0.462, eval_mse_model=584.168, eval_mse_copy_last=1086.370, cf_ratio=1.187, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s786 | 786 | pass | rollout_skill_vs_copy | 0.441 | 0.083 -> 0.064 | 0.03 | eval_skill=0.441, eval_mse_model=607.060, eval_mse_copy_last=1086.370, cf_ratio=1.152, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s787 | 787 | pass | rollout_skill_vs_copy | 0.395 | 0.082 -> 0.064 | 0.03 | eval_skill=0.395, eval_mse_model=656.953, eval_mse_copy_last=1086.370, cf_ratio=1.176, steps=10000, peak_vram_gb=0.150, params=780897 |
| wm_acwm_10k_s788 | 788 | pass | rollout_skill_vs_copy | 0.448 | 0.082 -> 0.064 | 0.03 | eval_skill=0.448, eval_mse_model=600.070, eval_mse_copy_last=1086.370, cf_ratio=1.170, steps=10000, peak_vram_gb=0.150, params=780897 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| wm_acwm_10k_model.pth | wm_acwm_10k | `ba23f4e8f8791417adc056fbe3efe14cc4d5a045cee2ca5850eced7edff447ef` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python wm_moving.py --model acwm --name wm_acwm_10k --max-steps 10000
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
