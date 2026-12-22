# 选项正文末 token 声学检索训练交付

独立 [训练包说明](../samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm/README.md)：从496逐token声学版本复制，498仅在每个选项正文最后一个有效token，用Core1直接输出经RMSNorm生成Query，并仅注入同位置的Core2入口。
不广播到前面的token；正文归一化后为空则保留样本和监督、该选项不检索也不注入。
L14–28两遍/五槽/六router、发布356M初始化、直接S2两epoch、T2第二轮重排、GBS128/FP32和七组LR全部保持。
原版及697份已有来源受SHA保护。输出、日志、索引、tmpfs与恢复身份独立，禁止使用496旧断点初始化或恢复此实验。

在本地审阅 [同步清单](sync_files.txt) 后执行；本轮未自动暂存、commit或push：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated body-last acoustic query training"
git push
```

远程RSLAM仓库根提交一次训练：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh
```

默认8GPU64CPU256G/pdgpu-3090，先CPU准入后一次vc。首次不传resume，默认发布权重已指定；不需重建manifest，入口自动准备本版两视图index并记录空正文/Query数量。
`--check-args`只预览，不提交；正式命令执行一次即可。
本地检查为离线CPU/Gloo和明确微型夹具，生产资产、GPU显存吞吐及效果留待远程验证。现有evaluator需另行适配498。
