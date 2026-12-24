# Joint MeSH＋RePool V2-A四轮交付

[完整训练设计、两阶段LR、初始化与恢复说明](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a/README.md)。
schema505，从发布Samsone356M开始安装完整MeSH/RePool；E1–E2的P2含LayerNorm峰值6e-5，E3–E4严格沿用502。
同一任务训练四轮，两个独立两轮warmup/cosine周期；新增零初始化12参数动态区域融合/窗口Gate，原P2/MeSH/正文定位/音频路径保持；阶段边界只重建Adam/调度器，不重置模型、P2、Gate、Router或RNG。
原502、504和503 baseline不修改，新route/output/log/index/tmpfs/job隔离。原S2 manifest不重建，不使用ADQA增强版。

本地在仓库根目录审阅清单后同步GitHub：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated RePool V2A dynamic query fusion and window gate"
git push
```

同步清单包含本次实现、测试、文档和现有运行依赖，适用于只有核心代码的本地仓库；不含权重、音频或训练产物。
没有自动执行Git暂存/commit/push或远程提交。`parent_sources.json`记录既有来源身份，`rm_before.json`记录原RM历史；builder是一次性隔离复制起点，交付应同步当前完整包，无需在服务器运行builder。

远程RSLAM仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/原镜像及mellow_c8204d8；首次不传resume，默认发布checkpoint已设，不依赖已训练495。
CPU准入后只提交一个包含全部四轮的任务。节点完整staging后才模型/探针/训练。
断点恢复、CPU-only准入等命令见训练README。

本地离线验收使用项目已有CPU环境：

```powershell
python -B tests/validate_samsone356m_repool_joint4_v2a.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_repool_joint4_v2a_delivery.py
```

本地测试使用明确微型模型/合成发布权重/特征夹具与真实tokenizer、WAV及封存S2，不替代生产CUDA/NCCL/3090资源和收敛验证。正式每阶段节点探针实际检查CUDA更新及checkpoint发布重载。

最终完整本地验收：27/27 CPU/Gloo、零跳过，592.096秒；文件测试期间稳定，828份保护对象未变。初始化504对照、非零V2-A独立方程和全梯度、四轮完整恢复与阶段切换均通过。生产CUDA/NCCL和真实权重/音频待远程节点验证。
