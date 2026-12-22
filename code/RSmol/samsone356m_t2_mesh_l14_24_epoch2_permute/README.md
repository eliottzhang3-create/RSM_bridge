# T2：L14–24 MeSH（32物理/43逻辑，五槽六router）

从 `samsone356m_mesh_l14_24x2_stage2_from_released` 复制隔离。seed=1234，两轮选项策略=original,uniform24。
完整说明、GitHub同步清单和四任务对照见 `../samsone356m_epoch2_permute_seed_ablation/README.md`。
原封存S2 v2只读；发布356M完整strict初始化，不加载旧训练checkpoint。
两轮/FP32/GBS128/micro4/GA4/原native音频文本/完整答案EOS/context8192/no截断保持。
LR均起1e-6，峰Projector3e-5/LM5e-5/MeSH-router1e-4，末峰10%；本实验仅S2数据。
schema492/T2_DIRECT_S2，独立route=`samsone356m_t2_mesh_l14_24_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1`。
output/log/index_cache/job/tmpfs独立；只本实验原outer最新未完成full checkpoint可恢复。
首次不传resume；正常CPU准入后一次pdgpu3090/8GPU64CPU256G提交。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_t2_mesh_l14_24_epoch2_permute_3090.sh --check-args
bash code/RSmol/run_samsone356m_t2_mesh_l14_24_epoch2_permute_3090.sh
```

恢复保持全部模型/Adam/schedule/RNG及数据视图身份，拒跨实验：

```bash
bash code/RSmol/run_samsone356m_t2_mesh_l14_24_epoch2_permute_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

本地CPU夹具验证不代表生产权重/全库音频/CUDA/NCCL或准确率已验证。
