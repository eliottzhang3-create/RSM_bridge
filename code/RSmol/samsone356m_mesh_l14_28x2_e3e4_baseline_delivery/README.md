# MeSH E3/E4 baseline交付

[训练实现、来源、配置与恢复说明](../samsone356m_mesh_l14_28x2_e3e4_baseline/README.md)。
schema503保留MeSH与原生50-token音频输入，仅移除501新增声学检索/注入；从同495最终4264完整模型初始化，再训同E3/E4两轮。
原501包和入口保持；新output/log/index/tmpfs/job隔离。默认原S2，不使用ADQA升级manifest。

本地审阅同步清单后执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_e3e4_baseline_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated MeSH E3 E4 baseline without acoustic retrieval"
git push
```

同步清单仅列本次baseline、验证和文档文件；共享495/501及上游依赖沿用已存在的仓库实现。
`parent_sources.json`记录交付前现有依赖身份，用于检查原实现未被本次修改；`rm_before.json`记录本次前的RM历史。

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh
```

首次不传resume；不重建原manifest。默认一次pdgpu-3090/8GPU64CPU256G，完整staging后才模型/探针/正式训练。
本次没有自动git暂存/commit/push、访问远程服务器或提交真实GPU任务。

本地离线验收命令（使用项目已有CPU依赖，不在远程训练前执行builder）：

```powershell
python -B tests/validate_samsone356m_mesh_e3e4_baseline.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
python -B tests/check_samsone356m_mesh_e3e4_baseline_delivery.py
```

最终完整本地离线验收：18/18、零跳过，207.605秒；729受保护原文件不变。采用项目已有PyTorch2.15 CPU/Transformers4.54.1环境。初始旧2.9环境Gloo设备失败记录保留，切换环境后定向及全套通过。生产CUDA/NCCL/权重/音频仍待远程节点验证。
