# Joint MeSH＋RePool V2-B交付

[完整训练实现、初始化、参数和恢复说明](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b/README.md)。
从505复制隔离的schema506：保留动态Query融合/窗口Gate，增加可训练单位初始化V/O，四个head分别读取96维Value，再Concat384和O384。
新增294912参数；不假定一般初始输出等于V2-A，独立量化初始化尺度，并验证相同head分布时的退化特例。
发布权重起点、原S2、E1–E4和两个独立两轮周期保持；P2第一阶段峰6e-5，新V/O峰2e-4/8e-5；阶段边界只重建Adam/调度器，保留全部已学V/O等参数和RNG。
原502/504/505保持，新output/log/index/tmpfs/job隔离，不重建原manifest。

本地仓库根目录审阅同步清单后执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated RePool V2B with independent Value heads and identity V O"
git push
```

清单包含本次完整实现/验证/文档及已有运行依赖，不含权重、音频或训练产物。builder只是一次性隔离复制起点，服务器同步当前完整包，无需运行builder。
parent_sources记录既有来源身份，rm_before记录初始RM历史；本次不自动Git暂存/commit/push、访问远程或提交GPU任务。

远程RSLAM根目录：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh
```

默认8GPU/64CPU/256G、pdgpu-3090。首次不传resume，发布checkpoint路径已默认；CPU准入后一次提交四轮。完整音频staging后才模型/探针/训练。
本地离线验证使用项目已有CPU依赖：

```powershell
python -B tests/validate_samsone356m_repool_joint4_v2b.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_repool_joint4_v2b_delivery.py
```

本地使用明确微型/合成模型状态和特征夹具，不冒充生产checkpoint/真实全库音频或CUDA/NCCL/3090资源与收敛验证；真实GPU更新、Adam分配及保存重载由正式每阶段节点探针检查。

最终完整本地验收：31/31 CPU/Gloo、零跳过，552.333秒；源码测试期间稳定，860份受保护原文件保持。独立多头Value/Concat/O方程及梯度、初始化量化、阶段切换和四轮完整恢复通过。生产CUDA/NCCL/真实权重音频仍待远程节点验证。
