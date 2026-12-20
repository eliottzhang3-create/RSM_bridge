# Samsone356M MeSH L3 B6 Stage 2

独立 schema463 / MESH_L3_B6_STAGE2，32物理层、62次逻辑执行、6槽、8router、46128新增参数。

从 `samsone356m_mesh_l14_28x2_6slot_stage2` 复制隔离，Core固定 `layers[13:28]` 三遍共享。完整配方与两阶段提交、恢复说明见 `../samsone356m_mesh_l3_b6/README.md`。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_stage2_3090.sh --checkpoint "/ABSOLUTE/L3_B6_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"
```
