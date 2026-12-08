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

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA`，读取其 `eval.jsonl`。按原JSONL物理顺序遍历，要求完整3000题/唯一ID，字段为 `id`、`audio_path`、`question_text`、`answer`、`multi_choice`。支持2～5个原始字符串槽，至少2槽非空，保留空槽、重复项、原顺序和额外元数据。GT不对应任何候选、缺音频/越界路径或行数错误明确失败，不静默删行或补抽。metadata、音频身份和原生题面准入各自扫描全集，汇总该阶段所有错误的物理行号、ID和原因；完整列表保存在提交/评测报告的 `admission_errors`，共同数据失败时不提交任何GPU作业。

真实 `eval_0371` 的 `multi_choice=["", "Entered", "Did not enter"]` 保留为 `a)  b) Entered c) Did not enter`，正确答案仍为b。75题含重复候选，其中4题的GT对应多个同文槽；全部保留，不改变3000分母。用户另提供本地同副本用于真实全集验收，生产仍读取上面的服务器目录。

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

ADQA公开规范要求Top-1 Accuracy及候选答案正文。此实现使用固定版本 `adqa_choice_exact_text_or_explicit_label_v3` 本地评分，**不是调用ADQA官方评分脚本，也不使用MMAR的词集合匹配**。v3是三个模型共用的解析适配，推理输入和生成设置保持原MMAR协议。

原始生成文本/IDs原样存入journal，评分单独解析，且解析函数只有response和全部choices两个输入，不读取GT：

1. 基础比较为strip、casefold、连续空白归一化；标点保留，不做模糊、语义或子串匹配。
2. 完整原候选正文优先。例如选项 `G / D / E / A#` 下，`D`/`d`表示正文D（第b槽），`d)`才表示第d槽A#；这明确解决音乐音名与裸标签冲突，完全不依赖GT。
3. 接受完整原生规范化候选别名：仅对原候选执行Samsone小写、移除非ASCII、折叠4个以上空白和3个以上连字符/井号，再做基础比较。输出本身不能通过删除未知符号或标点“修正”成答案。必须唯一对应一种原正文（同文重复槽可共存）；不同原正文碰撞时返回无效，不能猜选项。比如 `vowel (/a/)` 可以恢复为原候选 `vowel (/aʊ/)`；CSV仍保存原Unicode正文。
4. 在完整正文和唯一别名均不匹配时，接受独立字母或标签，如 `B`、`b)`、`B.`、`(B)`，映射至原序候选正文，支持实际选项范围内的a～e。标签加完整正文也要求标签和正文/唯一别名指向同一项。
5. 选中空槽返回 `empty_choice_slot` 并计错，不抛异常。标签/正文冲突、别名碰撞、越界标签、多种不同答案、附加解释、未知文本、空答均计错。无GT兜底，不猜选项。
6. 官方数据包含重复选项（如eval_0017的两个None）。全部保留原编号、文本和题目，不去重、不重排。相同规范化正文的选项视为同文候选组；正文回复保存全部对应位置、不虚构唯一index，标签回复保存实际选择位置。评分按解析得到的正文与GT正文比较，任一同文位置都按同一答案计分，不把GT武断绑定到第一个重复位置。重复行/位置写入dataset_audit，predictions保留choice_indices/gold_choice_indices。

固定分母为3000，保存正确数、accuracy/accuracy_percent、解析方法/失败原因、空答数和按2/3/4/5选项数量分组。源数据没有的MMAR modality/category不编造。

`predictions.json`保留原文、解析详情、GT及逐题正确性。`predictions.csv`使用官方要求的 `question,answer` 两列，并输出原始候选正文。无法解析的行保留空answer；此时 `csv_submission_ready=false`，CSV可供检查，不能视为全部满足官方有效选项格式。空答继续计入本地3000分母，不填入随机或正确答案。

## 本地同步

本地仓库根审阅同步清单后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_adqa_eval/sync_files.txt
git diff --cached --stat
git commit -m "Fix ADQA admission and scoring against the complete real corpus"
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

重评分验证catalog/3000行/行checksum/既有v3评分policy，并写入 `rescore_adqa_choice_exact_text_or_explicit_label_v3/`，保留原raw。未完成、partial尾或旧版policy拒绝评分。此前第17/371行失败都发生在共同数据准入，未生成评测输出，因此同步本次修复后可直接使用相同提交命令；如另有旧版真实输出，须使用新的 `--output-root`，不能混合源码/评分身份。

完成标准：`evaluation_report.status=PASS`、`rows_completed=3000`、`scoring.status=PASS`、`scoring.total=3000`。PASS表示流程完整有效，准确率可低、可有解析失败；`csv_submission_ready`单独表示全部输出是否都解析为合法候选。READY_FOR_GPU只表示CPU准入；SUBMITTED只表示入队。

## 本地验证边界

完整回归入口 `tests/validate_samsone356m_adqa_eval.py`；记录在 `audit_reports/samsone356m_adqa_eval_validation.json`。真实全集入口 `tests/validate_samsone356m_adqa_real_corpus.py`，使用用户提供的 `C:\Xlance\assets\ADQA`，记录在 `audit_reports/samsone356m_adqa_real_corpus_validation.json`。初始全音频解码审计保留在 `audit_reports/adqa_local_20261208/`，修复前报告保留原状；最终交付检查见同前缀delivery报告。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

完整回归包含真实小native32/delta54、完整官方BPE/34111词表、真实WAV前端及HF公开生成、缓存对完整重算和MMAR后端对照、schema1/6及原发布BF16转FP32加载、三个3000题合成数据完整评分/恢复/拒绝、实际Bash链和无ML预览/CPU重评分，并覆盖本次空槽、音乐音名、Unicode别名、别名碰撞拒绝和全阶段错误汇总。

真实全集验收比较原始metadata、每段音频内容SHA及整个catalog与初始只读审计完全相同；用真实原生函数/完整BPE在无模型参数对象上检查三模型全部3000题。逐一验证11913个非空选项的原文、规范化别名、显式标签、标签加正文及标签加别名；空槽标签必须无效。三个实际benchmark控制流各完整3000题并在完成后续跑，CSV保留原始候选及完整分母。这里的生成回复、权重加载和环境准入是明确夹具，夹具正确数不是模型准确率。

初始3000段实际音频已完整解码及原生16k/mono/30秒处理通过，本次编码内容SHA不变，音频处理代码也未改。本地torchaudio ABI适配只在测试进程；未访问远程生产checkpoint、运行CUDA或提交真实作业，不声明生产分数/显存/吞吐通过。旧25项完整、5项资源和11项重复选项验证继续保存在历史记录中，以最新稳定源码验证和交付报告为准。

本次v3最终验收：完整CPU回归 **34/34通过、0skip**；真实3000题准入、三模型原生分词、全部11913个非空选项的五类解析及三个完整benchmark夹具/完成后续跑均通过。所有运行期间源码摘要保持；513份共享来源字节不变，原模型构造/生成、提交资源命令的AST不变。详细结果和原始审计见上述报告。
