# AffordMem-π0.5: 极简版架构与训练指南

基于 `SmolVLA_VGGT-Omega`（LeRobot 框架）构建：完整保留你已验证有效的 **WNM VGGT-Ω 短期 4D 几何模块**（融合 patch + scene/register tokens，免标定、免 DenseHead），在此之上仅叠加 **1 个 Affordance 聚焦头 + 1 个单门控 `η_k` Affordance-UMA（64 槽）+ Zero-Init `GatedGeoFusion`**，以 2 项主损失（`L_flow_action + λ_a L_affordance`）无损增强 `π0.5`。

## 核心文件

- `src/lerobot/policies/common/wnm_geometry_conditioner.py`: 公共化的 `WNMGeometryConditioner`（冻结 VGGT-Ω Aggregator + WNM Adapter）与 `MockWNMGeometryConditioner`
- `src/lerobot/policies/common/gated_geo_fusion.py`: Zero-Init 门控融合 `GatedGeoFusion` 与 `ZeroInitPrefixProjector`
- `src/lerobot/policies/pi05/affordance_encoder.py`: `WNMAffordanceFocusEncoder`（3 类交互显著性 + 3D 运动方向残差聚焦）与免外参 `compute_affordance_loss`
- `src/lerobot/policies/pi05/affordance_uma.py`: 极简 `AffordanceUMABank`（4 层读写一体 UMA + 唯一更新门 `η_k` + 无参新热点覆写，最多 64 槽）
- `src/lerobot/policies/pi05/configuration_pi05.py` / `modeling_pi05.py`: 无损接入 `PI05Config` 与 `PI05Policy`（支持 `forward_sequence` 与在线 4 帧队列）
- `src/lerobot/datasets/keyframe_labeler.py` & `episode_window_dataset.py`: 自动轨迹标注与 `wnm_geometry_history` 窗口采样
- `scripts/precompute_affordance_labels.py`: 离线生成 `.pt` 自监督缓存
- `scripts/train_affordmem_pi05.py`: 支持 `2×A100` DDP 与 5 组消融实验的训练脚本
- `figures/affordmem_pi05_framework.{png,pdf,svg}`: 极简版论文框架图

## 快速开始

### 1. 本地单元测试与冒烟验证

```bash
python tests/policies/pi05/test_affordmem_pi05.py
python scripts/train_affordmem_pi05.py --smoke_test
```

### 2. 离线生成轨迹自监督 Affordance 缓存

```bash
python scripts/precompute_affordance_labels.py \
    --repo-id HuggingFaceVLA/libero \
    --output-dir data/afford_cache/libero \
    --eef-cols 0 1 2 --gripper-cols -1
```

### 3. 在 2 × A100 上跑五级消融实验

```bash
# 1) 基线 π0.5（纯 2D，无几何、无记忆）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py --ablation baseline --repo_id HuggingFaceVLA/libero --use_lora --output_dir outputs/baseline

# 2) π0.5 + WNM VGGT-Ω（验证短期 4 帧 4D 几何）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py --ablation wnm_only --repo_id HuggingFaceVLA/libero --wnm_checkpoint /path/to/vggt_omega.pt --wnm_code_path /path/to/wnm_3d --use_lora --output_dir outputs/wnm_only

# 3) + 单帧 Affordance 聚焦（无长程记忆）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py --ablation single_frame_afford --repo_id HuggingFaceVLA/libero --afford_cache_dir data/afford_cache/libero --wnm_checkpoint /path/to/vggt_omega.pt --wnm_code_path /path/to/wnm_3d --use_lora --output_dir outputs/single_frame

# 4) + 读写分离记忆（无共享 UMA）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py --ablation decoupled_uma --repo_id HuggingFaceVLA/libero --afford_cache_dir data/afford_cache/libero --wnm_checkpoint /path/to/vggt_omega.pt --wnm_code_path /path/to/wnm_3d --use_lora --output_dir outputs/decoupled_uma

# 5) 完整 AffordMem-π0.5（WNM VGGT-Ω + Affordance Focus + 单门控 UMA）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py --ablation full --repo_id HuggingFaceVLA/libero --afford_cache_dir data/afford_cache/libero --wnm_checkpoint /path/to/vggt_omega.pt --wnm_code_path /path/to/wnm_3d --use_lora --output_dir outputs/full
```
