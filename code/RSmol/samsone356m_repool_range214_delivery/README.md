# V2-A循环范围：独立214准备＋两轮正式训练

> 当前L10已原地修订为：准备214步全部参数组恒定LR=1e-6；正式训练重置后warmup214步再余弦衰减。L5仍保持原准备LR前缀。本次仅同步L10请使用[专用修订说明与清单](l10_constprep.md)，旧两版验收记录保留。

两个入口各自从发布Samsone356M出发，fresh MeSH＋完整V2-A，先214步，再仅保留模型参数、重置Adam/LR/RNG/游标/正式step，重新E1/E2两轮。实际4478更新，最终正式checkpoint4264。L10–28先实现验收，再L5–28；原L14–28母本保持。

- [L10–28实现](../samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214/README.md)：51逻辑层调用。
- [L5–28实现](../samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214/README.md)：56逻辑层调用。

用户审阅清单后本地同步，不自动执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_repool_range214_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add V2A L10 and L5 recurrent range ablations with own214 model-only reset"
git push
```

服务器从RSLAM根执行，每条各提交自身一个任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh
```

```bash
bash code/RSmol/run_samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214_3090.sh
```

首次不传resume。默认发布checkpoint、8GPU64CPU256G/pdgpu3090；每版一个任务覆盖准备与正式，完整staging一次后才训练。原manifest不重建，新两视图索引自动创建；只训练E1原序/E2 uniform24，绝不E3/E4。
每版独立schema/route/output/log/index/job/tmpfs；准备快照和正式快照分目录，保留准备214及正式0以验证来源/重置。正式4264全部Adamstep4264，非4478或空Adam。冻结音频前端等运维及实际更新/保存重载探针保持。学习率完整沿原V2-A第一周期，详见各README。
本地验收仅明确微型CPU/Gloo夹具，真实生产权重/GPU显存吞吐/收敛仍待服务器测试。先后复制隔离、原来源保护；同期其他任务的外部变化在concurrent_updates.json记录，不覆盖。新schema520/521尚需后续评测适配。

两版各12/12完整CPU/Gloo、零跳过，合计24项通过。L10入口309.134秒，L5入口274.065秒；本机CUDA不可用，真实生产权重与GPU仍待节点准入/探针验证。
