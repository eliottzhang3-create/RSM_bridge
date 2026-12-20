# Samsone356M L2_B4：发布权重直接训练 S2，Stage1 学习率

现有入口 `code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh` 已原地切换到本运行模块。schema464 / MESH_L2_B4_DIRECT_S2，47逻辑层、4槽、6router，初始化 `ROUTER_INIT_BIAS_B4_SAFER`。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh
```

完整配方、同步/提交和恢复说明见 `../samsone356m_mesh_direct_s2_variants/README.md`。首次从发布模型新开run，不传Stage1 checkpoint或旧resume。
