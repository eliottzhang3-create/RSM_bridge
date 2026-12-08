# Samsone356M：三个指定checkpoint的ADQA-Bench完整评测

本地Windows维护代码，经GitHub同步到远程Linux；权重、数据集、音频和生产执行仍在服务器。本包独立新增，复用既有严格模型加载与公开推理后端。每个模型完整评测3000题，共三个独立单3090作业。

## 精确注册目标

| 提交target | 权重来源 | 模型后端 |
|---|---|---|
| `delta_reentry_sigmoid0` | `outputs/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1/formal_20261207_225158600335252/formal/checkpoints/model--step-8526.ckpt` | 原schema6，两轮完成[2,0]；54逻辑位置/固定首遍Prefix KV/三遍独立Suffix历史 |
| `full` | `outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt` | 原schema1，三轮完成[3,0]；原32层单遍/已训练projector和LM |
| `original` | `models/Samsone/samsone_356m_model_bf16.ckpt` | 原发布32层，严格加载并转FP32 |

上表均相对于 `/hpc_stor03/sjtu_home/jinwei.zhang/`。不扫描latest。训练checkpoint分别调用 `samsone356m_suffix_kv_eval.runtime` 和 `samsone356m_s2_eval.runtime` 的对应model分支；发布checkpoint调用 `samsone356m_eval.runtime`。恢复原有schema/route/recipe/geometry/step/cursor/精度/初始化/冻结值/checksum/完整tensor/tied embedding校验；保留学得projector、LoRA、W/norm/e/beta和完整LM。评测只加载模型，不恢复optimizer/scheduler/RNG，也不扫描训练全库。

## ADQA输入

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA`，读取其 `eval.jsonl`。按原JSONL物理顺序遍历，要求完整3000题/唯一ID，字段为 `id`、`audio_path`、`question_text`、`answer`、`multi_choice`。支持2～5选项，保留顺序和额外原始元数据；空选项、GT不对应任何候选、缺音频/越界路径或行数错误明确失败，记录行号，不静默删行或补抽。

`audio_path`相对于ADQA根目录，例如 `eval_audios/eval_0001.wav`，不会重复拼接eval_audios。CPU阶段只读metadata/音频原始字节身份，不解码全库。音频内容SHA256和长度纳入共享catalog；保存相对路径，实际挂载绝对路径只在处理当题时解析，避免登录节点和计算节点挂载别名不同而误判。metadata在读取/prepare/推理结束时复核，音频在实际遍历时重新核对。

all提交时只准备一次共同3000题catalog，每模型只做一次CPU完整加载和全部prompt准入。所有模型必须有相同的完整原生prompt token摘要。catalog和token摘要传到GPU任务再次检查，防止三任务拿到不同输入。不要求已有ADQA成功参考报告；本次为首次接入。

数据来源及指标规范：

- [Harland/ADQA-Bench](https://huggingface.co/datasets/Harland/ADQA-Bench/blob/main/README.md)
- [DCASE2026 Task5](https://dcase.community/challenge2026/task-audio-dependent-question-answering)

生产始终读取已下载的本地服务器资产，无在线下载。远程文件是否完整以实际CPU准入为准。

## 与MMAR一致的推理设置

- FP32参数/前向，batch1，eval/inference_mode，seed1234，关闭AMP/TF32；原发布BF16权重逐值转FP32。全部dropout处于eval。
- SoundFile float32，各声道先重采样16k再mono，首30秒或补480000，原Whisper特征/50audio token/两个learned SEP；每次生成音频编码和投影一次。
- 使用MMAR同一固定顺序prompt builder：`Question a) choice1 b) choice2 ... e) choice5`，原Samsone小写/ASCII等规范化，追加精确 ` answer: `。无题后EOS、chat模板、额外reply-only指令或固定256补齐。
- 原公开Samsone API -> AudioLM -> HF greedy/单beam/KV cache，最多100新token、EOS0、原token映射/decode/strip。GT保留在元数据中，不传入generate。
- delta继续使用完整prompt一次BPE/offset的Question/Options精确切分，首遍Prefix KV只读共享，三遍Suffix各自历史和原global RoPE位置，直接使用原训练增量回环公式。full/original为32层原生cache。
- 首题prefill+两增量与完整重算的FP32 atol/rtol1e-4及top1一致检查，另核对有/无观察的完整生成ID/原文/prefix/token。正式每步保留原后端的层轨迹/cache/finite与hook/context清理。delta沿用其参考decoder1000宽保护，不把训练500-token上限用于评测，不截断以通过检查。

首题的重复与cache探针为验收额外调用；每个正常逐题生成只编码音频一次。推理统计保留这些检查边界。

## 本地Top-1评分与可审计解析

ADQA公开规范要求Top-1 Accuracy及候选答案正文。此实现使用固定版本 `adqa_choice_exact_text_or_explicit_label_v2` 本地评分，**不是调用ADQA官方评分脚本，也不使用MMAR的词集合匹配**。

原始生成文本/IDs原样存入journal，评分单独解析，且解析函数只有response和全部choices两个输入，不读取GT：

1. 全部候选和输出仅strip、casefold、连续空白归一化；保留标点，不做模糊/语义/子串匹配。
2. 接受与某个完整候选正文精确对应的输出。
3. 接受独立的选项字母或标签，如 `B`、`b)`、`B.`、`(B)`，映射至原序候选正文，支持实际选项范围内的a～e。
4. 接受标签加完整正文，如 `b) Blue`，要求标签和正文指向同一项。
5. 标签/正文冲突、越界标签、多种不同答案、附加解释、未知文本、空答均计错；若一个裸字母同时能表示不同的字面候选和选项标签，也按歧义计错。无GT兜底，不猜选项。
6. 官方数据包含重复选项（如eval_0017的两个None）。全部保留原编号、文本和题目，不去重、不重排。相同规范化正文的选项视为同文候选组；正文回复保存全部对应位置、不虚构唯一index，标签回复保存实际选择位置。评分按解析得到的正文与GT正文比较，任一同文位置都按同一答案计分，不把GT武断绑定到第一个重复位置。重复行/位置写入dataset_audit，predictions保留choice_indices/gold_choice_indices。

固定分母为3000，保存正确数、accuracy/accuracy_percent、解析方法/失败原因、空答数和按2/3/4/5选项数量分组。源数据没有的MMAR modality/category不编造。

`predictions.json`保留原文、解析详情、GT及逐题正确性。`predictions.csv`使用官方要求的 `question,answer` 两列，并输出原始候选正文。无法解析的行保留空answer；此时 `csv_submission_ready=false`，CSV可供检查，不能视为全部满足官方有效选项格式。空答继续计入本地3000分母，不填入随机或正确答案。

## 本地同步

本地仓库根审阅同步清单后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_adqa_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add three Samsone356M ADQA checkpoint evaluations"
git push
```

## 远程提交

每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`；原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，既有 `mellow_c8204d8` / Transformers4.54.1。通过vc wrapper提交，不在登录节点直接运行CUDA。

远程RSLAM根一次提交三个模型：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all
```

或分别提交（与上面的all二选一，避免重复排队）：

```bash
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh delta_reentry_sigmoid0
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh full
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh original
```

all同时申请3张卡，也可按单模型命令依次使用。模型准入/提交失败独立记录，继续其它模型；共同数据准入失败时零vc。

预览无需Torch/资产，不提交；CPU预检完成模型、metadata、音频身份和全部原生prompt准入，不提交：

```bash
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all --preflight-only
```

支持 `--dataset-dir`、`--metadata-json`、`--output-root`，单模型支持 `--checkpoint`、`--output-dir`。训练checkpoint覆盖仍需通过各自后端的注册route/step等严格检查。输出与数据和权重目录必须分离。

## 输出、恢复与CPU重新评分

默认总根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_adqa_eval_fp32_v1/`：

```text
delta_reentry_sigmoid0/formal_20261207_225158600335252/step-8526/adqa/
full/formal_20261203_171653358432114/step-12789/adqa/
original/released/released/adqa/
```

每项保留 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、`evaluation_report.json`、`scoring_report.json`、`predictions.json`、`predictions.csv`。提交报告/JOB日志在仓库 `code/RSmol/log/samsone356m_adqa_eval/`。

逐题fsync/checksum、输出锁、身份冲突拒绝、partial尾先备份、raw先写progress后写的崩溃恢复沿用原storage。中断后重跑相同单模型提交命令补缺；已完成3000题时重新准入并评分，不重新生成。checkpoint/数据/代码/环境身份改变需新output-root，旧结果不覆盖。

CPU重新评分仅读取完整结果，不读音频/权重、不导入ML包。示例：

```bash
bash code/RSmol/samsone356m_adqa_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_adqa_eval_fp32_v1/original/released/released/adqa
```

重评分验证catalog/3000行/行checksum/既有评分policy，并写入 `rescore_adqa_choice_exact_text_or_explicit_label_v2/`，保留原raw。未完成或partial尾拒绝评分。

完成标准：`evaluation_report.status=PASS`、`rows_completed=3000`、`scoring.status=PASS`、`scoring.total=3000`。PASS表示流程完整有效，准确率可低、可有解析失败；`csv_submission_ready`单独表示全部输出是否都解析为合法候选。READY_FOR_GPU只表示CPU准入；SUBMITTED只表示入队。

## 本地验证边界

验证入口 `tests/validate_samsone356m_adqa_eval.py`；记录在 `audit_reports/samsone356m_adqa_eval_validation.json`，最终交付检查见同前缀delivery报告。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验证包含真实小native32/delta54、完整官方BPE/34111词表、真实WAV前端及HF公开生成、缓存对完整重算和MMAR后端对照、schema1/6及原发布BF16转FP32加载、三个3000题合成数据完整评分/恢复/拒绝、实际Bash链和无ML预览/CPU重评分。音频features/encoder、原初始化准入、环境和vc/conda为明确夹具；本地torchaudio ABI适配只在测试进程。未访问远程ADQA/生产checkpoint、运行CUDA或提交真实作业，不声明生产分数/显存/吞吐通过。

最终完整离线CPU验收 **25/25通过、0skip**，所有生产代码与入口在运行期间和交付时摘要一致。513份已有文件原字节保持，原RM全部字节前插保留。完整运行和开发期诊断见validation报告；交付语法/同步检查见delivery报告。

2026-12-08资源更新：三个模型统一每项单张pdgpu-3090，8CPU/32G/单节点。新入口为`run_samsone356m_adqa_eval_3090.sh`；旧`_4090.sh`作为兼容入口也提交单张3090。模型、数据、推理与评分设置保持，原25项完整CPU验证作为历史证据，本次只做资源/入口定向检查。若旧版本结果目录出现源码身份冲突，请使用新的`--output-root`。

2026-12-08重复选项修复：旧版本在metadata第17行被过严的唯一选项校验拦截，三个作业均未vc。现允许原始重复候选并按正文评分，policy升为v2。此前失败没有生成记录，同样3090命令可直接重跑；原先25项完整和5项资源检查保留为历史证据，最新修复检查见validation/delivery报告。

重复选项修复的11项定向离线CPU检查全部通过、0skip，包含三个3000题完整合成评分和完成后续跑；模型数值和3090资源验证保留此前记录。
