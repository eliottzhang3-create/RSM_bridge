# 恢复误删的 MeSH arrays：独立重跑、旧 SHA 精确核对

适用于原实验`mesh/arrays/`整个目录被删除、无备份，但MeSH的完整2000题
`questions.jsonl`、`run_config.json`、`input_manifest.json`及`analysis_report.json`仍在且原report为PASS。
普通循环结果保留，无需重跑。若原MeSH未完成PASS/2000或只缺部分数组，本入口拒绝自动覆盖。

不修改原`mizar_ced_native_slots_analysis`和上一轮依赖，不修改旧JSONL/报告/CSV或数组SHA。
131份原实现文件通过`parent_sources.json`保护；另严格要求当前原生推理源码匹配旧run_config。
新恢复工具位于独立包，不会进入原实验的源码身份集合。

## 提交

通过GitHub完整同步本包`sync_files.txt`后，在远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh --check-args
bash code/RSmol/run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh
```

登录节点只用Python标准库，可直接在base提交，无需安装NumPy。
只提交一个`vc`作业：pdgpu-3090、1GPU、8CPU、32G、1node，原镜像；
计算节点激活`mellow_c8204d8`。原checkpoint、完整MMAU1000+MMAR1000、Clean/Silence及全部观测保持。

默认原结果根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1
```

可用`--output-root`指定其他原实验根，原数据覆盖参数与旧入口相同；必须与旧输入身份一致。
默认恢复目录为`<output-root>/mesh_arrays_recovery_v1/`，必须位于原根内且与mesh/recursive/combined分开。

## 恢复规则

1. 提交前验证原MeSH PASS/2000、源码、checkpoint/runtime绑定及文件状态。
2. 计算节点在`mesh_arrays_recovery_v1/recomputed/mesh/`调用**原worker.run**，完整重跑MeSH2000题。
   原输入、forward、路由/来源/lens、额外早出口、原生对齐锚点和参数审计全部沿旧实现。
3. 原、重跑的run_config必须完全一致，包括checkpoint/数据/源码/环境/attention实现。
   逐题输入、行为、路由区域统计、几何、lens及数组绑定必须精确一致。
   仅允许“续跑首个新题额外增加的等价锚点”有无不同；已记录锚点仍须PASS/零观测误差。
4. 每个重建NPZ按**旧JSONL保存的字节数、SHA、数组库存/shape/dtype和题目绑定**校验。
   不是把新SHA写回旧记录；任何差异均失败，原结果保持不动。
5. 全2000题一致后，在持有原mesh及collect目录锁时，将完整重建`arrays/`原子改名放回原mesh目录。
   已存在的arrays目录不覆盖；完整有效则核验后直接PASS，部分/损坏则失败。
6. 原MeSH及recursive的JSONL/JSON/CSV前后内容SHA必须不变。普通循环不加载、不推理、不移动。

压缩和FP32重计算须精确复现原数组。若环境/设备计算或字节压缩不一致，工具会停止并保留重跑现场；
此时查看恢复报告，不能通过删除旧记录或放宽SHA继续。

重跑中断后重提**同一条恢复命令**，原worker在独立重跑目录按原规则续跑。
若完整arrays已移回、最终恢复报告未写完，重提会校验现有数组后完成，不再重跑。
不要对独立重跑目录执行collect；成功发布后该目录的arrays已移回原mesh。
运行期间不要更新共享源码或另起原实验写同一目录。

## 日志与完成

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
ls -lt log/mizar-mesh-arrays-recover.*
```

计算日志为`log/mizar-mesh-arrays-recover.<tag>.JOB.log`。
恢复报告为`<output-root>/mesh_arrays_recovery_v1/recovery_report.json`。
只有最后事件`MESH_ARRAY_RECOVERY_COMPLETE`为`PASS`、`collect_ready=true`才恢复完成。
原worker打印的`NATIVE_SLOTS_COMPLETE`只代表独立重跑完成，之后还有旧SHA核验和发布。

恢复PASS后，用原命令汇总：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash mizar_ced_native_slots_analysis/run.sh collect
```

回传原结果根的`mizar_ced_native_slots_results.tar.gz`；恢复审计报告可另外一并回传。

## 本地验证范围

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\tests
python -B validate_mizar_ced_native_slots_array_recovery.py --dependency-dir ..\.codex_audio_cutoff_deps
```

包含真实小型CPU MeSH两条件重复forward产生完全相同NPZ字节、原生hook/来源/lens测试；
显式合成2000题恢复及发布后中断续跑、原结果字节不变、错行为/坏数组/不安全路径拒绝；
隔离Python`-I -S`禁止第三方数值库，真实源码/runtime预检加仅mock最后vc的单卡提交。
最终14项本地测试通过、零跳过，报告见`audit_reports/mizar_ced_native_slots_array_recovery_validation.json`，
完整交付指纹和RM保留审计见`mizar_ced_native_slots_array_recovery_delivery.json`。
合成2000题并非生产checkpoint推理。生产CUDA/3090与实际旧NPZ的精确复现待远程执行。
