# Samsone356M MeSH B6 Stage 2

独立 schema 461，stage `MESH_B6_STAGE2`，route `samsone356m_mesh_l14_28x2_6slot_stage2_fp32_2epochs_gbs128_v1`。

复制自 `samsone356m_mesh_l14_28x2_stage2`；只改变记忆槽数量、用户指定初始 bias 和独立运行身份。

提交命令（远程 RSLAM 仓库根目录）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_stage2_3090.sh --checkpoint "/ABSOLUTE/B6_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"
```

完整配方、两阶段来源和恢复要求见 `../samsone356m_mesh_slot_ablation/README.md`。
