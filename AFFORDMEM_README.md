# AffordMem-π0.5: 任务条件化 3D Affordance 与选择性长程记忆架构指南

基于 `SmolVLA_VGGT-Omega`（LeRobot 框架）重构并升级：完整保留已验证有效的 **WNM VGGT-Ω 短期 4D 几何模块**（融合 patch + scene/register tokens，免标定、免 DenseHead），同时直接复用开源 VLA 记忆论文（[MemoryVLA](https://github.com/shihao1895/MemoryVLA) / [GeoMem-VLA](https://github.com/GeoMem-VLA/GeoMem-VLA)）的成熟原语构建长程几何记忆系统。

## 核心架构与开源复用来源

1. **短期 4D 几何感知（复用已有 WNM VGGT-Ω Adapter）**
   - `src/lerobot/policies/common/wnm_geometry_conditioner.py`：冻结 VGGT-Ω Aggregator + `VGGTOmegaGeometryAdapter`，从连续 4 帧输出 `[B, 32, d_mem]` 紧致时空几何表征；生产模式强制校验权重路径（`--allow_mock_wnm` 仅显式用于离线调试）。
2. **任务条件化 3D Affordance Focus Head**
   - `src/lerobot/policies/pi05/affordance_encoder.py`：先用纯任务文本做 Cross-Attention 条件化，再预测 `[none, grasp, place]` 显著性（含真实 `none` 负样本与稀疏正则防止 $s_i \to 1$ 退化）、3D 运动方向 $d$ 以及基于机械臂坐标系的相对交互位移 $\Delta p_{\mathrm{aff}}$（`aff_rel_xyz`），组成 9 维 `obs_aff`。
3. **选择性 Affordance-UMA 长程记忆（复用 MemoryVLA / GeoMem-VLA 原语）**
   - `src/lerobot/policies/common/memory_primitives.py`：直接引入 `MemoryVLA` 与 `GeoMem-VLA` 的 `TimeStampEncoder`（正弦时间步编码，接入真实帧间隔 $\Delta t$）、`HistoryGate` 以及向量化余弦 `ToMe` 相邻/相似槽位合并 `consolidate_closest_slot_pair`。
   - `src/lerobot/policies/pi05/affordance_uma.py`（默认轻量 `d_mem=512, layers=2`）：
     - Affordance 引导选择性写入：$\tilde{A}_{ik} = s_i A_{ik}$；
     - 匹配置信度保护单一更新门：$\eta_k = c_k \cdot \sigma(\mathrm{MLP}(\dots))$ 防止无关历史槽在长时序下被指数冲刷；
     - 余弦新颖度检测（与有效槽数无关）触发新热点写入与 `ToMe` 槽位压缩；
     - `decoupled_uma` 消融自动拆半层数，与 `full` 保持精确参数量对齐。
4. **协同几何融合（复用 GeoMem-VLA Zero-Init `GatedGeoFusion`）**
   - `src/lerobot/policies/common/gated_geo_fusion.py` & `modeling_pi05.py`：将读出的历史记忆 `Z^mem [16]` 与当前帧几何 `Q^obs [32]` 拼接注入 SigLIP 视觉流（带 `geo_stream_type_emb`），同时修复了 `ZeroInitPrefixProjector` 的双零梯度问题。
5. **官方 π0.5 预处理与在线/离线时序对齐**
   - `scripts/train_affordmem_pi05.py` 严格调用 `make_pre_post_processors` / `make_pi05_pre_post_processors` 进行分位数归一化与 256-bin 状态离散化，根据 `LeRobotDatasetMetadata.fps` 动态计算动作间隔，`select_action()` 每控制步更新 4 帧滚动队列并与训练时的真实 `step_frame_indices` 对齐。

## 快速验证与 6 组消融实验（A–F）

### 1. 离线单元测试与冒烟测试

```bash
python tests/policies/pi05/test_affordmem_pi05.py
python scripts/train_affordmem_pi05.py --smoke_test --ablation full
python scripts/train_affordmem_pi05.py --smoke_test --ablation plain_uma
```

### 2. 离线生成自监督 3D Affordance 缓存（含 `none` 负样本与 `aff_rel_xyz`）

```bash
python scripts/precompute_affordance_labels.py \
    --repo-id HuggingFaceVLA/libero \
    --output-dir data/afford_cache/libero \
    --eef-cols 0 1 2 --gripper-cols -1
```

### 3. 在 2 × A100 上运行 6 组论文消融矩阵

| 组别 | 命令参数 `--ablation` | WNM 4D | Task Afford | UMA | 读写共享 | 验证结论 |
|---|---|---|---|---|---|---|
| A | `baseline` | — | — | — | — | 纯 2D `π0.5` 基线 |
| B | `wnm_only` | ✓ | — | — | — | 短期 4 帧 4D 几何增益 |
| C | `single_frame_afford` | ✓ | ✓ | — | — | 任务条件化 Affordance 聚焦增益 |
| D | `plain_uma` | ✓ | — | ✓ | ✓ | 无 Affordance 引导的普通几何记忆对照 |
| E | `decoupled_uma` | ✓ | ✓ | ✓ | — | 参数量匹配的读写分离记忆对照 |
| F | `full` | ✓ | ✓ | ✓ | ✓ | 完整 AffordMem-π0.5 |

```bash
# 示例：启动完整 AffordMem-π0.5（默认 batch_size=2, d_mem=512, uma_layers=2 适配 2xA100）
torchrun --nproc_per_node=2 scripts/train_affordmem_pi05.py \
    --ablation full \
    --repo_id HuggingFaceVLA/libero \
    --afford_cache_dir data/afford_cache/libero \
    --wnm_checkpoint /path/to/vggt_omega.pt \
    --wnm_code_path /path/to/wnm_3d \
    --use_lora \
    --output_dir outputs/affordmem_full
```
