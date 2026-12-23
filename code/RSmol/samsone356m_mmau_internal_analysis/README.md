# MMAU test-mini：T1 与双循环 MeSH 内部分析

本包只做 MMAU test-mini 官方1000题的字母决策内部分析，与另一套 MMAR CA 侧路实验独立。这里的静音与 Donor 替换整条原生音频输入，不是替换 CA K/V。

## 模型与训练身份

| target前缀 | schema / final run | 结构 |
|---|---|---|
| t1 | 499 / formal_20261223_170333200377444 | 原生32层，无slot/router |
| mesh | 495 / formal_20261223_002652361309614 | L1–13→共享L14–28两遍→L29–32，47次执行，5槽6Router |

T1 从原491 step3000 完整续训，继承第一 epoch 原序和第二 epoch 前868更新的重排历史，此后1264更新改回原序；不能称为整个训练都没有重排。MeSH 第二 epoch 全程使用既定重排视图。跨模型差异包含架构和训练历史，不作严格单因素架构归因。所有分析只加载各自最终4264，T1源3000只读核验、不作为分析权重。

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

T1 严格来源核验默认保留491 step3000 checkpoint；如只更换挂载，单模型入口可传 --provenance-checkpoint /内容相同的源3000文件。精确默认来源已登记，不需要重新给路径。

## 打包与后续分析

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all --verify-only
bash code/RSmol/samsone356m_mmau_internal_analysis/run.sh pack all
```

生成输出根下 samsone356m_mmau_internal_analysis_all_results.tar.gz。只打包六任务的完整1000题、执行与原生参考、donor计划、逐题决策、Router概率和核验清单；不含音频、权重、前端缓存、prefix cache、完整隐藏状态。正式打包拒绝不完整/烟测结果。

微小浮点差异只记录，形状/有限值/执行路径/数据身份仍严格检查。首三题、末题及续跑首题原顺序核验原生完整前向；MMAU另核强度端点与显式空敲除。numerical_review_required 单独汇总候选或全词表 argmax 分歧。

回传后在本地分析目录做来源隔离交叉拟合温度、正常温度固定敏感度、配对来源/Donor组件 bootstrap、各任务难度分组，以及跨顺序的音频特异增益，交付中文 HTML。不会把所有变尖/范数变化都解释为机制收益。
