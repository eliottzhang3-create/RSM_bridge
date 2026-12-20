> 当前入口变更（2026-12-21）：`code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh` 已原地切换为发布权重直接训练 S2 两轮、使用 Stage1 学习率，绑定 `samsone356m_mesh_l14_28x2_4slot_stage2_from_released`。
> 当前提交、恢复与同步请参阅 [direct-S2说明](../samsone356m_mesh_direct_s2_variants/README.md)。下文为旧两阶段 Stage1 模块的历史说明；其 Python 合同保留作 checkpoint 溯源，原入口已不执行下文 Stage1 训练。

# Samsone356M MeSH B4 Stage 1

独立 schema 458，stage `MESH_B4_STAGE1`，route `samsone356m_mesh_l14_28x2_4slot_fp32_2epochs_gbs128_v1`。

复制自 `samsone356m_mesh_l14_28x2`；只改变记忆槽数量、用户指定初始 bias 和独立运行身份。

当前 Stage 1 已按用户要求原地切换到 `ROUTER_INIT_BIAS_B4_SAFER`：write 三组主槽 bias=5.5，read_pre=[0,5.2,-3,-3]，read_0=[0,5,1.5,-2.5]，read_final=[-1,-1,4.2,1.2]。六组 router weight 仍全部为零。数据、学习率、2 epochs、8 GPU × micro4 × GA4 及训练数学保持。`--check-args` 会打印初始化名称。

本次从原发布 356M 权重新建 run，使用默认新时间戳输出，不传旧 run 的 `--resume-checkpoint`。新的 bias/代码合同会拒绝旧四槽初始化的完整恢复。四槽 Stage 2 来源校验自动引用本 Stage 1 配方，未来传入本次 SAFER 训练最终23086；Stage 2 仍完整继承训练后的 router weight/bias，不重新初始化。SAFER 是方案名称，尚未确认能解决生产非有限梯度。

提交命令（远程 RSLAM 仓库根目录）：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh
```

完整配方、两阶段来源和恢复要求见 `../samsone356m_mesh_slot_ablation/README.md`。
