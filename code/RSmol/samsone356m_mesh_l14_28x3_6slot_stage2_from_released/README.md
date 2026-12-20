# Samsone356M L3_B6：发布权重直接训练 S2，Stage1 学习率

现有入口 `code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh` 已原地切换到本运行模块。schema466 / MESH_L3_B6_DIRECT_S2，62逻辑层、6槽、8router，初始化 `ROUTER_INIT_BIAS_L3_B6`。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh
```

完整配方、同步/提交和恢复说明见 `../samsone356m_mesh_direct_s2_variants/README.md`。首次从发布模型新开run，不传Stage1 checkpoint或旧resume。
