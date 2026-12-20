> 当前入口变更（2026-12-21）：`code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_3090.sh` 已原地切换为发布权重直接训练 S2 两轮、使用 Stage1 学习率，绑定 `samsone356m_mesh_l14_28x2_6slot_stage2_from_released`。
> 当前提交、恢复与同步请参阅 [direct-S2说明](../samsone356m_mesh_direct_s2_variants/README.md)。下文为旧两阶段 Stage1 模块的历史说明；其 Python 合同保留作 checkpoint 溯源，原入口已不执行下文 Stage1 训练。

# Samsone356M MeSH B6 Stage 1

独立 schema 460，stage `MESH_B6_STAGE1`，route `samsone356m_mesh_l14_28x2_6slot_fp32_2epochs_gbs128_v1`。

复制自 `samsone356m_mesh_l14_28x2`；只改变记忆槽数量、用户指定初始 bias 和独立运行身份。

提交命令（远程 RSLAM 仓库根目录）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_3090.sh
```

完整配方、两阶段来源和恢复要求见 `../samsone356m_mesh_slot_ablation/README.md`。
