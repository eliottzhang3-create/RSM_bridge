# 声学Query RMSNorm训练交付

独立实现见 [训练包README](../samsone356m_mesh_l14_28x2_acoustic_qnorm/README.md)：L14–28两循环，单次Whisper分出原50-token路径和新增150位置K/V，Core1各选项token经可学习RMSNorm生成Query，残差注入Core2候选入口，router仍用原X2。
发布初始化、直接S2两轮、T2第二epoch重排、GBS128/FP32保持。新schema496，新增345024参数、七个optimizer组。
parent_sources.json记录已有666份来源normalized-LF SHA；rm_before.json核项目记录前插时旧历史字节保留。

用户审阅同步清单后，在本地执行；本轮未自动暂存、commit或push：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_qnorm_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated MeSH acoustic retrieval with query RMSNorm"
git push
```

远程仓库根提交一次训练任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_qnorm_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_qnorm_3090.sh
```

默认8GPU64CPU256G/pdgpu-3090，先CPU准入后一次vc，首次不传旧checkpoint或resume。无需重建原manifest。训练完成后评测需另行适配新schema和声学上下文。
本地验证只使用已有离线依赖与明确夹具，生产权重/全音频/GPU显存速度和效果待远程验证。
