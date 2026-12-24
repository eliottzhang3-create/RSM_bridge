# MMAU test-mini：T1 与双循环 MeSH 内部分析

本包只做 MMAU test-mini 官方1000题的字母决策内部分析，与另一套 MMAR CA 侧路实验独立。这里的静音与 Donor 替换整条原生音频输入，不是替换 CA K/V。

## 音频长度修复v2与旧结果复用

用户的t1_correct在107题后因`native effective audio length differs from header audit`失败，另五任务同类失败。因此`pack all`拒绝FAILED/不完整结果是正确行为，不能直接改PASS或降低打包门槛。

旧实现将`sf.info.frames`按采样率换算后的向上取整值视为严格有效长度，部分编码的实际解码/重采样结果与该估计不同。v2保持原SoundFile+torchaudio解码重采样、原ToMono/CropOrPad处理，改以真实处理后连续二值mask的有效样本数为准。正确音频、静音与donor统一走此实际长度审计；静音是同一真实mask下的零波形，不按非零振幅计长。实际长度与header估计分别记录，差值只作审计；原编码SHA/文件不变、mask合法性、有限值检查均保留。

v2默认输出根是`outputs/RSmol/samsone356m_mmau_internal_analysis_step4264_fp32_audio_length_v2`，原结果目录不修改。已存在的donor配对/来源组件/fold及header估计清单原样保留，不重新配对；`duration_relative_error`仍指原header估计的配对误差，实际长度见`input_provenance.audio_length`。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
RSMOL_MMAU_OLD=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mmau_internal_analysis_step4264_fp32_v1
bash code/RSmol/run_samsone356m_mmau_internal_analysis_3090.sh all --reuse-results-root "$RSMOL_MMAU_OLD"
```

该入口仍是六条单3090计算节点任务。CPU准入从旧任务的封存audio_plan.json读取同一配对。worker只读已知推理版本`f16b0f86...`的完整题记录，验证原run_config摘要、协议/模型、六项输入绑定、运行环境、逐题/数组checksum。每题重新核对实际波形/mask/features、encoder/Projector/audio50摘要及所有循环顺序的prefix摘要；全部一致才复用原决策及Router统计，日志显示`REUSED_VERIFIED`且不执行Transformer Block。任何长度/mask/输入变化的题重新计算；记录保留原推理source/config/record及decision/view摘要，报告统计复用数量。未知旧版本拒绝复用，不用new identity冒充旧推理。原目录不写入、不删除，不截断旧partial尾行。

不带`--reuse-results-root`仍可从头运行v2，但已有结果应使用上述入口。v2后续中断用同一命令续跑；不要把v2的`--output-root`设成旧目录。音频前端可能重做CPU编码以核对输入，已验证复用的题不重做GPU Transformer推理。

全部1000题与所有条件完成并PASS后，原pack命令会打包v2默认目录：

```bash
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all --verify-only
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all
```

只读诊断旧失败目录可用`pack all --diagnose --output-root "$RSMOL_MMAU_OLD"`；它列出真实FAILED、完成数及原worker traceback，不会强行打包。CA/shared代码不改，本修复只影响MMAU包。

## 内嵌音频兼容修复

旧版CPU准入误将MMAU限制为独立文件，报 `MMAU needs the already prepared official audio files; no embedded-audio substitution`。原reader本来就支持缺少`<id>.wav`时使用parquet内原始编码音频，这不是替换其他音频。修订版保留reader原有优先级：已有官方WAV仍读取它，否则原样使用reader选出的parquet编码bytes或原路径。

内嵌bytes只按原字节复制到本次输出根`_input_audio/encoded/<sha256>/audio.bin`，不解码、不转码、不重采样、不在官方数据目录生成ID命名WAV。SoundFile后续根据文件内容解码，扩展名不改变音频。每次核对原payload与缓存的SHA256/大小，重复题和两个模型复用同一内容缓存；损坏缓存拒绝使用。文件来源可位于audio-root、dataset-dir或reader原本解析的绝对路径，均保留并记录来源scope。catalog保存`audio_source_kind/audio_path_scope/audio_payload_source`，实际worker记录所用来源，校准和donor使用同一原音频内容身份。

修复只新增MMAU私有data适配器、复制隔离本包preflight/worker进行接线；共享模块、CA包和CA源码身份不变。CPU准入失败`actual_submissions=0`的这次运行没有生产推理结果，更新同步后可直接重跑原`all`提交命令，无需重新准备数据、下载或清理旧结果。若另有成功的旧MMAU输出，仍遵循源码身份改变后使用新output-root的规则。

新增回归`tests/test_samsone356m_mmau_embedded_audio.py`：真实PyArrow1000行/原reader/metadata join/来源优先级、998条内嵌+独立WAV+数据集相对路径、原字节与缓存复用、损坏与越界拒绝、donor/fold、CPU准入绑定、三个音频条件小模型worker及续跑、六任务预览和model-free pack导入。均为合成数据；官方发布摘要准入及生产checkpoint/GPU未在本地实测，音频头测试以stdlib WAV代替本地缺少的SoundFile，生产仍使用原SoundFile准入与前端。

## 模型与训练身份

| target前缀 | schema / final run | 结构 |
|---|---|---|
| t1 | 499 / formal_20261223_170333200377444 | 原生32层，无slot/router |
| mesh | 495 / formal_20261223_002652361309614 | L1–13→共享L14–28两遍→L29–32，47次执行，5槽6Router |

T1 从原491 step3000 完整续训，继承第一 epoch 原序和第二 epoch 前868更新的重排历史，此后1264更新改回原序；不能称为整个训练都没有重排。MeSH 第二 epoch 全程使用既定重排视图。跨模型差异包含架构和训练历史，不作严格单因素架构归因。所有分析只加载各自最终4264；T1最终权重内记录的源3000元数据严格核验，旧源文件存在时额外只读复核，从不作为分析权重。

## T1旧step3000文件缺失兼容

若报错位于`provenance.verify -> training.identity(args.provenance_checkpoint) -> path.stat()`，且缺的是原491的`model--step-3000.ckpt`，表示最终4264已读入，阻塞来自额外的旧来源文件复核。旧3000不参与本次推理，不应为了这项额外审计强制恢复已清理的中间checkpoint。

MMAU现使用私有`runtime_t1.py/lineage.py`，仅调整这项外部来源文件依赖。最终4264的schema499、route/stage、完整recipe/geometry、完成游标/step/scheduler、续训来源记录、完整FP32参数键/shape/有限值、冻结参数与tied权重、具名库存、加载后逐值一致等均沿用原验证函数。发布初始化checkpoint仍是构造及冻结参照的必需输入，最终4264仍是唯一实际分析权重。

- 旧3000文件存在：继续原有bytes/SHA、合同、geometry、来源code、frozen和具名库存的外部复核，记录`source_file_verified=true`。
- 仅该文件不存在：严格核对最终权重内的来源路径/schema491/step3000/cursor/历史曝光/source identity/code/contract摘要，明确记录`RECORDED_LINEAGE_VERIFIED_SOURCE_FILE_UNAVAILABLE`、`source_file_verified=false`、`source_contract_verified=false`，继续加载最终参数。
- 文件存在但损坏/内容不匹配、无权限、路径是目录、最终权重或记录来源有误：仍失败，不降级成来源已验证。

不会声称缺失的外部文件已经核验，不恢复旧模型或optimizer。CA包、共享模块和另一模型495加载器保持不变。CPU准入失败现由MMAU私有submit保留完整报告，汇总直接包含`admission_stage/missing_path/traceback`。

## 核心矩阵

两个模型分别运行 correct / silence / donor，每题执行全部 K 个循环顺序。T1 仅原生 Baseline；MeSH 同时读 Early、Full。Early=Read(M1, R_final(X2))，Full=Read(M2, R_final(X2))，各自执行真实 L29–32 和一次 FinalNorm/head。

循环顺序重新构造完整提示和实际 BPE，映射正确项位置，并将输出对齐回候选内容；不把旧隐藏状态重排，不声称覆盖全排列24种。选项数从当前 metadata 读取，不硬编码 MMAR 的槽数、来源数或有效分母。

- correct：原正确音频完整原生处理。
- silence：将处理后波形置零，保留该题真实有效长度和 padding mask，经过同一个前端，不直接把音频 embedding 置零。
- donor：同 sound/music/speech 类别，按来源组和时长配对。来源 URL/实际文件与编码内容去重，同源及相同编码内容不可作 donor。不用正确答案匹配。
- MMAU 新 donor 清单按来源组时长配对、奇数组采用三组循环，再选择配对来源内最近时长的同任务题；不是历史 MMAR 的逐题双射。来源和 donor 连通组件同折，存储 dependency_component/source_fold 供本地校准与 bootstrap；不复用 MMAR 清单。

每种音频下对比 Full-Early；重点分析正确音频相对 donor 的正确项 log-prob/margin 优势，第二轮是否进一步提高该优势，以及这一变化跨顺序是否稳定。熵降低或置信度增加不单独作为有效信息证据。

## 机制主包：仅 mesh_correct 原顺序

| 条件 | 操作 |
|---|---|
| lambda_025 / 050 / 075 | H_E+λ(H_F-H_E)；0和1复用 Early/Full |
| drop_sep1 / audio / sep2 / question / options / answer / format | 仅该区域 Coda 输入替换为 Early，其他位置保留 Full |
| KO_OA2 | 第二轮全部 L14–28、全部 head，Options Query 不读取 Audio K/V |
| KO_AO2 | 第二轮 Answer cue Query 不读取 Options K/V |
| KO_AA2 | 第二轮 Answer cue Query 不读取 Audio K/V |

注意力敲除重新执行第二轮 Core+Coda，复用第一轮及原 X2；write1/read_final 仍以原 X2 为 Query，权重与正常轨迹相同。区域/强度干预只重新执行 Coda。仍保持因果 mask、自身注意力及其他边，不做无约束全局屏蔽。

Answer 是原生 answer: 提示及最后预测位置，不输入正确答案。SEP1 是最前 learned SEP，SEP2 是50个音频 token 后的 learned SEP；format 是其他格式/空白 token。三个敲除的方向以上表 Query→K/V 为准，绝不反转。

共增加13个机制条件/题；不额外复制15个读槽敲除、静态 Router 或层中恢复实验。所有正常 MeSH 视图采集按区域的 Router 均值/方差/熵/分位/直方图、主槽占比、来源系数、原始与 RMSNorm 后的增量；正确音频原顺序另保存逐 token Router 概率，支持精确全数据均值 JS。无探针训练。

如全部为4选项，T1 三种音频共12000决策，MeSH 正常三音频24000+机制13000=37000，总49000；执行前按实际 K 计算并记录准确清单。

## 数据、缓存和持久化

复用既有官方 metadata/scorer SHA 准入、原 reader/parquet1000行与 ID 全覆盖核对、原生提示/BPE、SoundFile→16k→mono→首30秒/右补齐→Whisper50/Projector/双SEP。保留 sound/music/speech 与 easy/medium/hard 字段。不执行官方自由生成评分，不混称字母诊断为官方分数。

FP32/batch1/noAMP/noTF32/noKV。冻结前端在 CPU 执行，LM 在单3090。前端缓存键包含实际编码器、Projector、音频与环境身份；每种音频同题不同顺序共用音频前端，同题每个顺序分别完整前向，不跨模型混用隐藏状态。目录在 outputs/RSmol/samsone356m_mmau_internal_analysis_step4264_fp32_v1，各 task 独立。

逐题保存候选 logits、全词表归一化与字母总概率、choice/vocab NLL、Brier、熵、confidence、正确项rank/margin、内容对齐及执行核验。断点恢复逐条验证 checksum、条件清单与数组后继续；不重复已完成题。GPU UUID 仅报告不绑定续跑，允许换3090。输入/源码/权重/环境身份改变必须换输出根。

## 提交六条单3090任务

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mmau_internal_analysis_3090.sh all --check-args
# 可选完整CPU准入，无GPU提交：
bash code/RSmol/run_samsone356m_mmau_internal_analysis_3090.sh all --preflight-only
# 可选六条3题烟测，输出在 _smoke_3，不能当正式结果：
bash code/RSmol/run_samsone356m_mmau_internal_analysis_3090.sh all --smoke-rows 3
# 正式六条任务：
bash code/RSmol/run_samsone356m_mmau_internal_analysis_3090.sh all
```

分组入口 t1 / mesh 各提交3条；单项 t1_correct、t1_silence、t1_donor、mesh_correct、mesh_silence、mesh_donor 各提交1条。与 all 二选一，避免并发重复同一输出。默认每条 pdgpu-3090、1 GPU、8 CPU、32G，环境 mellow_c8204d8；CPU 准入子进程退出后才 vc 提交，不安装任何依赖，不在登录节点跑 GPU。

T1默认使用登记的491 step3000路径作额外来源复核；旧文件清理后可直接继续最终4264分析，并如实记录缺失。若文件搬到其他挂载且需要额外复核，单模型入口可传 --provenance-checkpoint /内容相同的源3000文件。无需为此次分析重新生成旧checkpoint。

## 打包与后续分析

若打包提示`incomplete/changed output binding`，先只读诊断，避免重新推理或改写完成状态：

```bash
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all --diagnose
```

诊断会一次列出六任务的`status/rows_completed/decisions_completed`、实际runtime、记录的worker error/traceback，以及具体不匹配字段（如`analysis_report.status`、`bindings.prompts`或`run_config.protocol.*`）。只读JSON/结果摘要，不修改现有结果、不生成archive、不调用模型或vc。`HEADERS_PASS`仅表示头部和报告计数通过，正式pack仍逐题核验所有决策、来源、视图、数组与校验值。

诊断版pack/storage私有复制于MMAU包，仅将原聚合报错拆解为明细，原所有身份和完整性门槛保留。不以删除协议校验、改写PASS或忽略结果摘要的方式强制打包。CA/shared和GPU worker源码均不改；既有成功推理无需为诊断更新而重跑，原`bindings.source`仍保留为实际推理版本，不与事后打包器版本混同。若诊断显示FAILED/RUNNING，需先看原worker错误或进度；若显示协议差异，核对具体字段后决定兼容，不能预先假定只是描述字段。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all --verify-only
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all
```

生成输出根下 samsone356m_mmau_internal_analysis_all_results.tar.gz。只打包六任务的完整1000题、执行与原生参考、donor计划、逐题决策、Router概率和核验清单；不含音频、权重、前端缓存、prefix cache、完整隐藏状态。正式打包拒绝不完整/烟测结果。

微小浮点差异只记录，形状/有限值/执行路径/数据身份仍严格检查。首三题、末题及续跑首题原顺序核验原生完整前向；MMAU另核强度端点与显式空敲除。numerical_review_required 单独汇总候选或全词表 argmax 分歧。

回传后在本地分析目录做来源隔离交叉拟合温度、正常温度固定敏感度、配对来源/Donor组件 bootstrap、各任务难度分组，以及跨顺序的音频特异增益，交付中文 HTML。不会把所有变尖/范数变化都解释为机制收益。
