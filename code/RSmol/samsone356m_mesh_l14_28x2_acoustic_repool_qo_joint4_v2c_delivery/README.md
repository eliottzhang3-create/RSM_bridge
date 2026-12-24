# Joint MeSH＋RePool V2-C交付

[训练设计、LR、初始化和恢复说明](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c/README.md)。
从V2-A复制隔离，schema507；新增960维相关性向量和一个独立sigmoid门控，共961参数。
每音频段有效窗口等权中心化，直接注入第二遍Audio入口；原detail/P2/MeSH/Router Query保持。
同一任务E1–E4，两个独立两epoch周期；阶段边界只重建Adam/调度器，u、Gate、P2及全部模型/RNG保留。
原S2、全部raw staging和两阶段真实保存重载探针沿用母本，原V2-A/V2-B不修改。

本地审阅同步清单后，通过GitHub同步：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated RePool V2C centered relevance feedback"
git push
```

清单含新实现、测试、文档及已有核心依赖，不含权重、数据集或训练产物。
没有自动执行Git暂存/commit/push、远程访问或任务提交。builder仅记录一次性复制起点；远程同步当前完整包，不运行builder。
`parent_sources.json`保护已有来源；`rm_before.json`保存更新前RM身份，原历史仅前插更新。

远程RSLAM仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh
```

默认发布Samsone356M、原`data/Mizar/s2_samsone_paths_filtered_v2`、pdgpu-3090/8GPU64CPU256G；首次不传resume。
只提交一个包含两个周期和全部四epoch的任务。

本地离线复验使用项目已有CPU依赖：

```powershell
python -B tests/validate_samsone356m_repool_joint4_v2c.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_repool_joint4_v2c_delivery.py
```

最终验收以`audit_reports/samsone356m_repool_joint4_v2c_validation.json`的latest及delivery报告为准；本地微型模型/夹具结果不替代远程GPU实测。

最终完整本地验收33/33 CPU/Gloo、零跳过，422.513秒；测试期间源码稳定，901份已有来源未变。
覆盖独立方程/全部梯度、初始V2-A对齐、非均匀信号下新参数学习、四轮staging训练、阶段边界前后完整恢复与两阶段真实保存重载探针。
