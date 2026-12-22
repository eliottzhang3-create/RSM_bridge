# L14–28两循环＋第二epoch重排交付

训练实现、完整配方/恢复和远程提交命令见 [训练包README](../samsone356m_mesh_l14_28x2_epoch2_permute/README.md)。
从T2隔离复制，仅Core结束24→28、逻辑调用43→47及运行身份调整；两轮文本视图、重排规则/监督、数据、初始化、LR和训练循环沿用T2。
原T1–T4/原47层训练/已有评测及共享来源在parent_sources.json记录并核验normalized-LF SHA。
rm_before.json记录本次前插前RM身份及条目身份，追加项目记录时保留全部旧字节。

本地Windows只同步代码和小型配置/测试报告/文档，权重/数据/训练在远程Linux。以下Git命令交由用户审阅执行；本轮不自动暂存、提交或推送。

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated L14-28 MeSH epoch2 option permutation training"
git push
```

远程：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_epoch2_permute_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_epoch2_permute_3090.sh
```

正式命令各执行一次即可，一个pdgpu3090/8GPU64CPU256G任务，首次不传旧checkpoint或resume。无需重建原S2 manifest。
新schema495仅训练，已有eval尚未登记。真实生产权重/全音频/CUDA-NCCL/显存速度和准确率仍以远程实测为准。
