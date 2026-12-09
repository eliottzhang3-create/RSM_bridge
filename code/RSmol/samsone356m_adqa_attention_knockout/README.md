# Samsone356M：ADQA 四种注意力敲除

独立实现 original / full_s2 在 ADQA 原3000题上的四种干预。按用户最新要求，**每个模型/干预是一个单卡3090作业**：四条入口命令各提交两个独立模型作业，共八个作业。不是每个作业申请八张卡。

本地 Windows 仅修改核心代码，通过 GitHub 同步到 Linux；checkpoint、数据和正式结果保留远程。入口不会安装依赖、训练或自动选 latest checkpoint。

## 提交

先在本地按本包 `sync_files.txt` 审阅并同步代码到 GitHub。服务器在旧实验退出后更新共用代码；不要在仍使用同一来源的运行中作业中途改源码。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol

# 1. options 对 question 的注意力：query=Options，key=Question
bash run_samsone356m_adqa_attention_knockout_3090.sh question_to_options

# 2. answer 对 question：query=最后prompt位置，key=Question
bash run_samsone356m_adqa_attention_knockout_3090.sh question_to_answer

# 3. answer 对 audio：query=最后prompt位置，key=Audio
bash run_samsone356m_adqa_attention_knockout_3090.sh audio_to_answer

# 4. question 对 audio：query=Question，key=Audio
bash run_samsone356m_adqa_attention_knockout_3090.sh audio_to_question
```

每个作业 `pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node`，既有镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`。提交前在 CPU 验证元数据/完整题面、当前环境与模型恢复；通过后调用一次 `vc submit`。每条命令中一个模型失败仍会处理另一个，并返回非零总状态；逐个提交报告记录 `vc_attempted`、命令、输出和异常。**重提失败模型使用 `--model`，不要重复提交另一个已经运行的模型。**

```bash
# 纯预览：不读模型/音频、不运行vc，输出两个单卡命令
bash run_samsone356m_adqa_attention_knockout_3090.sh question_to_options --check-args
# 仅CPU准入，不提交
bash run_samsone356m_adqa_attention_knockout_3090.sh question_to_options --preflight-only
# 仅重提某一模型，支持同身份逐条件断点续跑
bash run_samsone356m_adqa_attention_knockout_3090.sh audio_to_answer --model full_s2
```

`--output-root` 可统一指定新输出根，四条命令必须一致；`--window-width 1` 是独立补充命名空间，默认9。`--dataset-dir` 默认 ADQA 根，`--metadata-json` 默认该根的 eval.jsonl。`--manifest` 指独立共享的冻结清单，放在输出/权重/数据目录之外。路径含空格使用引号。`--checkpoint/--output-dir/--report` 仅允许选择一个模型时指定，防止两个模型共用文件。

## 固定模型与前向

| 模型 | 完整checkpoint |
| --- | --- |
| original | `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` |
| full_s2 | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt` |

完整复用原发布模型及 schema1 full S2 加载器：先原始参数 strict 初始化，微调模型恢复完整 LM/projector，验证 step12789、3epochs、完成游标[3,0]、冻结值及 tied embedding/head。没有循环、LoRA、近期step8526或训练状态恢复。

两者 native32、hidden960、15query/5KV GQA、34111输出词表；FP32、eval/inference_mode、batch1、seed1234、无AMP/TF32。原音频前端及50个音频token/两个SEP保持。每题只编码一次本模型音频，clean prefix复用于本作业全部33条件；每条件独立完整32层、无KV缓存，不累积KO。

每路径一个 baseline + 中心L1～32的32个KO窗口。k9实际范围 `[max(1,L-4), min(32,L+4)]`；L1覆盖1～5，L32覆盖28～32。每题33次正式prefill，3000题每个作业99000次，八作业792000次，另有首题数值诊断；这些是前向次数，不代表运行时长。拆作业后不同路径各自重算 baseline。

`config.edges` 明确 query/key 方向；只在选中层全部15头将相应pre-softmax位置设为负无穷，原因果连接/RoPE和softmax归一化保持。baseline和KO统一显式4D additive causal SDPA。Ta仅1～50，不含0/51的SEP；Tq是原问题正文及标点；To是全部非空原槽标签/分隔/正文；Ty是最后有效prompt query，预测首答案字母，输入不含GT或生成答案。

## ADQA、题面与指标

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA/eval.jsonl`，音频按该目录内原相对路径读取。要求原始文件3000行且ID唯一，保留原序和额外字段。支持2～5个原槽，不按四选项筛题。空槽仍在题面里但不入标签softmax/To，后续字母不移位。重复项不去重；GT匹配多个相同正文时，`gold_slots` 全部保留，对正确槽概率求和，预测任一正确槽计对。本地副本四个多gold题和一个空槽题均保留，完整3000题可映射。服务器若有真未匹配GT才排除并记录完整原行/原因及实际N；结构错误、重复ID、危险路径等直接报错。

原问题+原序a)..e)选项+`Reply only with the correct option letter.`，执行原生lowercase/ASCII规范化，再追加精确 ` answer: `。完整题面分词和字符来源映射定位Tq/To/Ty，不截断、不分别分词拼接、不搜索正文猜位置。与旧ADQA自由生成题面不同，必须重算本实验baseline。

主指标 `100 × mean(pKO(G) − pBaseline(G))`，其中 `p(G)` 是有效非空字母内softmax后正确槽集合的概率总和。负值表示KO降低答案支持。每路径10000次seed1234逐题paired bootstrap、点态95%CI。附存每槽logit/概率、完整词表标签质量、标签accuracy/变化、正确↔错误计数、correct-vs-wrong最大logit margin（无wrong槽则null）；这些不冒称官方自由生成评分。两模型按完整冻结清单逐题配对，另存full_s2−original效应与CI。只按原槽数/有效槽数/重复项/多gold做描述分组。相同相对音频路径存在时补充cluster bootstrap；不通过音频内容查重。

**不逐个读取音频做哈希、不预解码全库。** 准入只核metadata/原相对路径及必要存在/非空/安全边界；当题推理才解码音频。checkpoint、源码、tokenizer、metadata、清单、逐条件记录仍有身份/完整性校验，音频绝对挂载路径不入共享清单，已有hpc/cloudstorfs同home别名保持。

**数值一致性只记诊断、不设运行阈值。** native2D与正式4D误差、Top1变化、repeat/null/L32逐值不同不阻塞。正式NaN/Inf、无效shape/掩码、参数改变、错身份或覆盖缺失等实际错误仍失败。k1末层的Question→Options/Audio→Question读出不变是本地数学检查与运行诊断；k9末端窗口不强制为零。

## 输出、恢复和四张图

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_adqa_attention_knockout_fp32_k9_v1_1gpu/
    {original,full_s2}/{question_to_options,question_to_answer,audio_to_answer,audio_to_question}/
      experiment_report.json
      worker.log
      ranks/rank00/{worker_report.json,controls.json,samples.jsonl,progress.jsonl}
      analysis_b10000_seed1234/{analysis_report.json,window_metrics.csv,paired_deltas.npz,...}
    comparison/<path>/analysis_b10000_seed1234/    # 对应路径两模型完成后自动配对
    comparison/analysis_b10000_seed1234/           # 八任务完成后四张统一纵轴主图
      four_experiments_report.json
      adqa_question_to_options_k9.png/.svg
      adqa_question_to_answer_k9.png/.svg
      adqa_audio_to_answer_k9.png/.svg
      adqa_audio_to_question_k9.png/.svg
```

每张主图仅original/full_s2两线及对应CI，四种干预分开，统一横轴和最终纵轴范围。输入共用 `data/samsone356m_adqa_attention_knockout_fp32_k9_v1_1gpu/adqa/manifest.json`，模型/路径输出分别锁定。旧MMAR/ReasonAQA结果及实现不改。journal逐条件checksum/fsync、尾部损坏先备份再恢复，同身份补缺，完整后不再推理；真实输入或源码变化请用新命名空间，不能混用旧记录。

终端提交日志在 `code/RSmol/log/samsone356m_adqa_attention_knockout/`，计算节点详细输出在对应 `worker.log`。准入每250题打印token进度，模型加载开始/结束、首题诊断、每题33条件完成均打印。每作业PASS应为实际N题、33条件、单rank/单GPU UUID。

CPU重画不需要模型、音频或Torch：

```bash
# 单模型、单路径
bash samsone356m_adqa_attention_knockout/run.sh analyze original question_to_options
# 同路径两模型配对
bash samsone356m_adqa_attention_knockout/run.sh compare original question_to_options
# 全八任务完成后，统一四图纵轴；最后完成的作业也会自动执行
bash samsone356m_adqa_attention_knockout/run.sh finalize original question_to_options
```

分析必须验证完整记录和冻结身份。若绘图库不可用，保存数值并明确 `PASS_NUMERIC_PLOTS_UNAVAILABLE`，使用既有Matplotlib环境CPU重画；不会静默安装或把未出图标PASS。

## 本地验证与边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe tests/validate_samsone356m_adqa_attention_knockout.py --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

覆盖真实完整ADQA元数据/完整BPE、小native32与960维15:5GQA独立公式、四mask与末层性质、原生WAV prefix、实际schema1序列化恢复、多gold/空槽评分、首题>0.04差异及Top1改变仍继续、八个模型/路径的独立worker子进程/33条件/断点/零新增前向恢复、CPU配对四图、无ML分析和真实Bash预览。生产权重/GPU环境/vc为显式夹具；本地未跑远程checkpoint、CUDA或3090，不声明显存、耗时或正式准确率已验收。测试产生的演示图只用于检查布局。
