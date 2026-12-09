# ADQA：第三遍 gate 五点干预

只对指定 Samsone 356M Loop checkpoint 做 ADQA 全量 3000 题。Windows 本地修改核心代码，经 GitHub 同步到 Linux；权重、数据和 GPU 始终在服务器。本包不依赖旧实验输出，不读取此前的 Full/MMAR/native raw，不训练、不生成完整答案。

固定 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

原发布初始化为 `models/Samsone/samsone_356m_model_bf16.ckpt`。直接复用既有 schema2 完整 strict 恢复：包含 projector、学习后的 gate、所有模型权重、冻结原值和绑定 embedding/head 的检查；不加载 optimizer/scheduler/RNG 或训练数据。

## 精确干预

每题、每套题面先正常计算前两遍和第三遍候选，固定同一份 **完整序列** `H2, C3, G3, H3`。`G3 = sigmoid(W[C3;H2]+b)` 是 `[1, sequence_length, 960]` 张量。前两遍的 gate 不变；第三遍对全部有效位置（包括两 SEP、音频、问题、选项、指令和 cue）进行以下五点干预。

| 条件键 | 实际 gate | 进入真实尾部的状态 |
| --- | --- | --- |
| `zero` | 0 | 直接使用 H2 |
| `half_learned` | 0.5 G3 | g C3 + (1−g) H2 |
| `learned` | G3 | 直接使用原训练 gate 实际输出 H3 |
| `half_to_one` | G3+0.5(1−G3) | g C3 + (1−g) H2 |
| `one` | 1 | 直接使用 C3 |

这里没有把 G3 替换成全局均值，也不会随条件重新计算 G3。0 点对应同一 Loop 权重下从 H2 进入尾部；1 点对应完全采用 C3。它们不能用于推断另一个训练模型的分数或推理提速。

每套题面执行 `13 + 3×12 = 49` 个共享 block，然后 `5×7 = 35` 个真实尾部 block，共 **84** 个；原 gate linear 只计算 3 次，五个分支各做一次 final RMSNorm/head。首 12 道原序题的 learned 点另有原训练 no-cache 与 cached-prefill 参考前向，计数独立。恢复中断题时需要重算共享 49 个 block，但已保存的条件不重复尾部读出。

所有分支输入完整序列，使用原全局 position/RoPE/因果 mask，不用 KV cache。所有指标仅从真实 L26–32、final RMSNorm、实际 34111 词表 lm_head 后的最后 prompt 位置计算。不做逐层分析或 direct logit lens。FP32、eval、inference_mode、batch1、seed1234、无 AMP/TF32。

## 题面与指标

NATIVE 使用原问题、原序 `a)..e)` 选项、原生规范化和精确 ` answer: `。LETTER 在 cue 前增加 `Reply only with the correct option letter.`。两套题面分开画曲线。每题只通过原公开前端编码一次音频，本模型的音频和两 SEP prefix 在两套题面间复用；保留原 SoundFile/16k/mono/首30秒或补齐/Whisper50 流程。

完整 3000 题原序和 ID 保持，原有 2～5 槽全部保留，空槽不能使后面标签移位。`eval_0371` 的空 a 槽仍在选项 softmax 中，若预测到空槽算错；这与旧 Loop 边界分析的定义一致。重复正确项的 `gold_slots` 全部保留，`eval_0413/1599/1605/2681` 不丢弃、不只取第一个正确槽。

设 `z_j` 为原槽字母的真实最终 logit，`q=softmax(z_slots)`，`S` 为与 GT 文本规范化后相同的全部原槽：

- 正确率：原槽字母 argmax 落在 S 内。
- 正确项集合概率：`sum(q_j, j∈S)`。
- margin：`max(z_gold) − max(z_wrong)`。
- 选项熵：`−sum(q log q)/log(K)`，K 含原空槽；另存 semantic group entropy 和完整词表熵。
- 答案 NLL：`logsumexp(z_slots) − logsumexp(z_gold)`，单位 nats。稳定计算，概率下溢为 0 时仍可得到有限 NLL。
- label mass：完整词表 softmax 中所有原槽字母的总概率；另存完整词表 gold mass、空槽概率、逐槽 logits/probabilities 和 top10。

**NATIVE 这里也是限制在选项字母内的读出，不是原生自由生成准确率或官方 ADQA 分数。** 两套题面不能合并成同一统计样本。

每个条件相对 learned G3 逐题配对，输出正确→错误 `harm`、错误→正确 `repair`、`both_correct`、`both_wrong` 数量及组内描述。10000 次 seed1234 question-paired bootstrap 给均值和差值的点态 95% CI，所有条件使用同一套题目重采样。分组由结果选出，只作描述；多条件/多指标探索不宣称同时置信覆盖，也不把测试集最优点当成已验证的泛化改进。

横轴是五个**有序干预条件**，不是五个全局 gate 标量。另画实际 gate 均值及每题均值的 5～95% 分布带；该带不是置信区间。逐条件保存 all/去SEP/readout/audio 的均值、标准差和分位数。

## 同步与提交

审阅 `sync_files.txt`；仅新增本包、入口、测试和审计记录，依赖的既有 loader/frontend/评测文件保持。此工作没有自动 stage、commit 或 push。

用户本地同步示例（在仓库根；仅在这些文件尚未提交时执行）：

```powershell
git add -- code/RSmol/samsone356m_adqa_gate_sweep code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh tests/test_samsone356m_adqa_gate_sweep.py tests/test_samsone356m_adqa_gate_sweep_pipeline.py tests/validate_samsone356m_adqa_gate_sweep.py tests/validate_samsone356m_adqa_gate_sweep_real_inputs.py tests/check_samsone356m_adqa_gate_sweep_delivery.py audit_reports/samsone356m_adqa_gate_sweep_protected.json audit_reports/samsone356m_adqa_gate_sweep_validation.json audit_reports/samsone356m_adqa_gate_sweep_real_inputs.json audit_reports/samsone356m_adqa_gate_sweep_delivery.json RM.md
git commit -m "Add ADQA five-point third-pass gate sweep"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa
```

只提交 **一个 pdgpu-3090、1 GPU / 8 CPU / 32G / 1 node** 作业，包含两套题面和五个条件。沿用镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`。CPU 环境功能检查、全 metadata/路径/题面审计和完整 strict 模型恢复通过后才调用 vc；释放 CPU 模型后提交，GPU 再核 source/catalog/prompts/assets/checkpoint/model-assets 绑定。

可选预览/CPU 准入，二选一，均不提交 GPU：

```bash
bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa --check-args
bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa --preflight-only
```

提交日志在 `code/RSmol/log/samsone356m_adqa_gate_sweep/`。默认结果目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_adqa_gate_sweep_fp32_step12789_v1/adqa/loop/
```

同身份重用上述提交命令可补缺；不要同时提交两个写入同一目录的任务，锁会拒绝第二个。若修改实际实验代码或输入，应通过 `--output-root` 指定新目录，旧 owner 不会被覆盖。源码身份规范化 CRLF/LF；配置按完整 JSON 表示比较并拒绝键冲突，避免此前 int/string id2label 键的误拒绝。真实配置差异仍拒绝。音频仅检查完整相对路径、边界、存在和非空，不做全库内容 hash 或预解码。

## 结果与重新分析

`conditions.jsonl` 每条件 fsync 和 checksum，完整共 30000 条；`run_config.json` 绑定模型/数据/代码，`input_catalog.json` 和 `prompt_catalog.json` 保留完整身份。半条尾行先备份再截断；完整坏行、错顺序、错 ID、重复条件或身份冲突报错。无需传回 status 文件也能保留核心逐题数据；建议传回整个结果目录，包括下面的 reports。

GPU 提取完成自动运行 CPU 分析。`experiment_report.json` 应为 `EXTRACTION_PASS`、`rows_completed=3000`、`conditions_completed=30000`。分析完成看 `analysis/analysis_report.json` 的 `ANALYSIS_COMPLETE`。参考最大数值误差只记录，不增加任意阈值；任一完整词表或选项 top1 对照不一致会标为 `REVIEW_REQUIRED`，不能称科学验收 PASS。shape、NaN/Inf、身份或覆盖错误仍失败。

自动分析失败不需要重跑 GPU，可单独执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_adqa_gate_sweep/run.sh analyze
```

自定义目录时加 `--output-dir /absolute/result/adqa/loop`。该入口只需现有 CPU NumPy/Matplotlib，不加载 Torch、音频或模型权重；直接读完整 journal 和 owner，并重新核验当前源码身份。

主要交付在 `analysis/`：

- `native_curves` / `letter_curves`：六指标五点曲线，PNG+SVG。
- `native_paired_deltas` / `letter_paired_deltas`：相对 learned 的六指标变化与配对 CI，PNG+SVG。
- `native_effective_gate` / `letter_effective_gate`：实际 gate 汇总，PNG+SVG。
- `per_question.csv`：30000 行，完整 ID/条件/指标/变化/四类分组。
- `curve_metrics.csv`、`summary.json`、`analysis_report.json`：数值和可复核统计口径。

本地验证命令（使用已有依赖；不安装、不访问服务器）：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_gate_sweep.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_gate_sweep_real_inputs.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

实际测试结果、首次失败历史及范围见 `audit_reports/samsone356m_adqa_gate_sweep_{validation,real_inputs,delivery}.json`。离线 CPU 测试不是远程 checkpoint/CUDA/3090 数值、显存或准确率验收。
