> 当前入口变更（2026-12-21）：`code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh` 已原地切换为发布权重直接训练 S2 两轮、使用 Stage1 学习率，绑定 `samsone356m_mesh_l14_28x3_6slot_stage2_from_released`。
> 当前提交、恢复与同步请参阅 [direct-S2说明](../samsone356m_mesh_direct_s2_variants/README.md)。下文为旧两阶段 Stage1 模块的历史说明；其 Python 合同保留作 checkpoint 溯源，原入口已不执行下文 Stage1 训练。

# Samsone356M MeSH L3 B6 Stage 1

独立 schema462 / MESH_L3_B6_STAGE1，32物理层、62次逻辑执行、6槽、8router、46128新增参数。

从 `samsone356m_mesh_l14_28x2_6slot` 复制隔离，Core固定 `layers[13:28]` 三遍共享。完整配方与两阶段提交、恢复说明见 `../samsone356m_mesh_l3_b6/README.md`。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh
```
