# V2-A原地修订交付：step214模型初始化，完整四轮重新训练

[完整设计、两阶段LR、初始化与恢复](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a/README.md)。
同一脚本与包，schema505架构保持，route/recipe更新为init214_restart_v2。
完整继承来源214的全部模型，包括不同于P1的已学P2、Router、QK、Norm、gamma和动态向量；新Adam/调度/RNG/数据位置，从0训练完整8528步。
原S2、音频完整staging及两阶段探针保持；原来源运行目录只读，输出和索引使用新合同目录。B/C训练实现保持现状。

本地审阅同步清单后提交GitHub：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Restart V2A from full step214 model with fresh four-epoch training"
git push
```

清单含当前实现、源码依赖、来源合同、测试和文档，不含权重、数据集和训练产物；没有自动Git写入、远程访问或任务提交。
原builder是历史一次性复制起点，不在服务器运行；同步当前完整包。
`source_contract_505_step214.json`保留旧来源合同；`init214_before.json`保留修改前身份/RM摘要；`init214_parent_sources.json`保护本次未修改来源，包括B/C。
旧parent_sources/rm_before及旧验证运行保留历史身份，不冒充本次全新源码验收。

远程提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh
```

默认指定step214、原S2、pdgpu-3090/8GPU64CPU256G，首次不传resume。
旧来源214不是本次resume；新任务中断后只恢复新版自身最新完整断点。

本地已有环境离线复验：

```powershell
python -B tests/validate_samsone356m_repool_joint4_v2a.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_repool_joint4_v2a_delivery.py
```

本地结果以validation.json的latest及delivery报告为准，历史运行全部保留。真实来源与GPU链路仍需远程准入/探针。

新版最终完整本地验收30/30 CPU/Gloo、零跳过，447.586秒；源码测试期间稳定，922份本次保护来源未变。
旧27项报告是发布起点V2-A的历史记录，当前latest为上述step214初始化后从0训练的新版验收。
