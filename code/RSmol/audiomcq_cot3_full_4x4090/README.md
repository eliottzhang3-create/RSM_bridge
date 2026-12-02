# AudioMCQ 全量三步 CoT：4×4090

独立四卡版本：CPU准备、四份单卡BF16模型并行生成、原子batch恢复、全量合并和失败样本独立补跑。原8卡3090实现与入口保持。Windows本地修改核心代码，通过GitHub同步到远程Linux；数据、权重、tokenizer和输出全部留在远程。不改变现有训练/评测实现，不安装环境依赖。

默认值：**pdgpu-4090 / 4GPU / 1node / 32CPU / 128G**、原镜像、`audiomcq_qwen35_pilot`；每卡batch8（合计最多32条并行）、BF16/SDPA/greedy/单beam/cache/关闭thinking、seed1234。完整模板输入最多4096 Qwen tokens，输出最多1024；每条内容至多2次，每步正文最多60 Samsone tokens直接截断。prompt和三字段输入与已验证的单卡版本一致。

## 同步代码

本地审阅后自行commit/push，本工具不会自动执行：

```powershell
git add --pathspec-from-file=code/RSmol/audiomcq_cot3_full_4x4090/sync_files.txt
git diff --cached --stat
```

`sync_files.txt`包含此版本及运行/测试依赖，不删除旧八卡入口。使用新的四卡输出目录；四卡任务和八卡任务的run身份、分片和未完成batch不能混用。

远程仓库：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot
RUN_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001
```

`run_001`须是本轮新的输出目录。也可不传`--run-dir`，提交器自动创建UTC时间命名的目录，并在输出和submission报告中告知路径；恢复时必须显式传回原目录。

## 准备与提交

以下命令可直接正式运行，内部先完成CPU准备再单次vc提交四卡：

```bash
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --run-dir "$RUN_DIR"
```

如需先检查CPU结果，再提交同一个目录：

```bash
# 完整CPU准备，不提交GPU
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --run-dir "$RUN_DIR" --preflight-only
# 上一步成功后正式提交；只读验证并复用准备结果
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --run-dir "$RUN_DIR"
```

纯参数预览，不读资产、不提交：

```bash
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --check-args
```

CPU准备默认在`$RUN_DIR/source_audit`重新审计七份原始metadata，答案无法strip后唯一匹配原四选项的行记FILTERED；其它字段/JSON错误仍失败。有效条数来自实际封存；若原始571118且仅过滤56，则处理571062条。所有strong/weak保留，不去重，不划train/dev/test，不读取或stat音频。审计失败不会提交GPU。

正式Qwen tokenizer在CPU对每条完整system/user/template计数，记录任务身份/输入长度，超过4096写`input_overflow.jsonl`并停止，不截原CoT。修复资产、改变输入上限或CPU准备未完成时，保留旧现场并选新run目录；例如需要改变上限时传`--max-input-tokens 8192`，正式恢复须保持同一参数。

可覆盖`--data-dir`、`--audit-dir`、`--model-dir`、`--tokenizer-dir`、`--batch-size`、`--max-input-tokens`、`--max-new-tokens`、`--max-attempts`、`--seed`。每卡batch默认为8，内存不足拆4→2→1，OOM拆分不占内容重试次数。自定义参数在恢复提交时应原样传回；`run_config.json`是GPU执行时的最终合同。

## GPU执行与失败

4个独立进程各只看调度器分配的一张卡，完整加载一份模型。VALID顺序编号按`eligible_index % 4`分片；各分片256条窗口内按长度分组降低padding，最终仍恢复原始顺序。每进程只写自己的文件，无DDP梯度同步或模型跨卡切分。

每条实际输入只有question、原序choices、完整unstructured_cot。步骤为question_analysis、audio_description_1、audio_description_2，原句优先、最小改写；仅去掉最后一句得出答案的话，更早的答案相关文字允许保留。`removed_final_sentence`只作字符串参考，不做原文/标点匹配或子串重复校验。prompt仍沿用原文，无60目标token要求。

批量使用左padding、attention_mask，从共同输入宽度之后切生成结果；逐条首EOS结束，忽略该条EOS后补PAD。JSON/三步结构/非空/正常EOS/整步native映射不合格，第二次携具体错误重新请求完整JSON；两次仍失败则FAILED，继续其它样本。不做字符串修补或structured_cot回填。完整步骤先native规范化和34111映射，再直接取前60正文IDs；超过60不重试，保留截断前原文/长度和最终IDs，stage/EOS不计入60。

同一个正式四卡作业内，每卡先处理至多16条正式样本，rank0额外做至多16条batch1对照并保存`batch1_comparison.json`；BF16批量可能使greedy个别token不同，差异记录供review，不作为逐token相同门槛。四卡都准备就绪后自动继续全量，这些正式结果已纳入任务。个体内容失败不阻止其它数据继续；设备、padding/输入身份错误、单条OOM或其它CUDA异常则停止，父进程终止同作业其它worker并保留已提交batch。没有额外提交第二个smoke作业。

## 输出

| 文件/目录 | 内容 |
|---|---|
| `run_config.json`、`prepared.json`、`preparation_report.json` | 数据/源码/prompt/依赖/模型stat/tokenizer/解码身份、四份任务摘要、长度及过滤统计 |
| `source_audit/` | 原始行索引、过滤详情、审计封存 |
| `rank_00..03/tasks.jsonl` | 原始行引用和Qwen输入长度，不重复存整份metadata |
| `rank_XX/batches/batch_NNNNNNNN.json` | 原子发布的不可变batch：原metadata、每次完整回复/生成IDs/EOS/耗时/错误、三步与长度/截断/token IDs |
| `rank_XX/worker.log`、`progress.json`、`worker_report.json` | 卡上运行日志、可恢复进度和终态计数 |
| `manifest.jsonl` | 只含OK；原metadata逐字段保留，新增cot_steps、removed_final_sentence、cot3_status、origin、raw_reference |
| `results.jsonl` | 全部有效输入的终态，OK和FAILED，完整分母 |
| `failed.jsonl` | 失败记录、原因及定位原始尝试的raw_reference |
| `review_sample.jsonl`、`preview.md` | 固定至多200条：每来源28条，额外补最长样本；原CoT/删句参考/截断前后步骤对照 |
| `raw_catalog.jsonl` | 全部当前run原始batch文件的长度与SHA256 |
| `generation_report.json` | 覆盖、来源/题型/截断/重试/生成tokens/显存/吞吐统计；修复轮单独统计新增生成量 |
| `manifest.seal.json` | 最后发布的文件摘要、精确覆盖检查和终态 |

每步保存original_generated_text、normalized_full_text、tokens_before_truncation、tokens、truncated、dropped_tokens、base_token_ids、token_ids、text和decoded_text_roundtrip_exact。后续监督应使用保存的native token_ids，避免对decode文本重分词改变边界。工具不提前拼接尚未定义的过程监督训练序列。

处理完全部有效输入时，`eligible_rows = OK + FAILED`，每个原始有效key恰好一次；全部OK状态为`FULL_PASS`，存在内容失败则`COMPLETED_WITH_FAILURES`并仍发布完整results和可用manifest。后者表示完成处理且有失败，不伪装为全通过；两种已完成状态命令均退出0，具体失败数看报告。语义忠实度始终标记`MANUAL_REVIEW_REQUIRED`，程序不能证明没有新事实或语义遗漏。

权重身份是配置/tokenizer内容SHA及权重分片size/mtime，不声称全内容hash。总吞吐取当前launcher调用墙钟（含启动对照与恢复校验，不含CPU准备/合并）；内容尝试数不包含额外batch1诊断调用，明细保存在诊断文件。首次得到实际rows/s后才估算剩余耗时。

## 恢复、合并与验证

先确认旧GPU作业已经停止，再用相同目录及原自定义参数重提同一命令：

```bash
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --run-dir "$RUN_DIR"
```

每个名义batch先写临时文件、fsync、原子rename，Linux额外同步目录；恢复检查完整batch摘要、样本源行、prompt和最终分词，仅补缺失batch。未提交的`.tmp`保留，不当作成功记录。完整损坏/未知batch、进度超前或身份变化拒绝继续。正常异常释放锁；强制kill可能遗留`launch.lock`或`rank_XX/worker.lock`目录，确认原进程全部退出后才能人工处理，不能在同一run并发启动。

若卡上生成都完成而合并被中断，可只在CPU重做合并，不重新申请GPU；也可验证已封存结果：

```bash
bash code/RSmol/audiomcq_cot3_full_4x4090/run.sh merge --run-dir "$RUN_DIR"
bash code/RSmol/audiomcq_cot3_full_4x4090/run.sh verify --run-dir "$RUN_DIR"
```

已完整封存的run再次提交只验证并返回，不调用vc或重新加载模型。修复CPU准备的路径/参数或改变prompt/源码/依赖应使用新run目录。

## 只补跑失败记录

旧run必须已完成并封存且FAILED非空；新run保留原数据集身份，只对失败key生成。合并时原成功记录逐条原样复用，原run和历史回复保持，新run发布完整全库结果。失败仍可继续用新的repair目录下一轮补跑。

```bash
REPAIR_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/repair_001
bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh \
  --run-dir "$REPAIR_DIR" --repair-from "$RUN_DIR"
```

修复轮仍使用同一四卡入口；没有任务的rank不加载模型。新manifest中复用记录的raw_reference指向旧run，因此保留整条parent目录链，不要删除旧run的原始审计文件。补跑恢复须再次传相同`--repair-from`。

## 本地验证

```powershell
.hrm_test_runtime/Scripts/python.exe -B tests/validate_audiomcq_cot3_full_4x4090.py
```

报告`audit_reports/audiomcq_cot3_full_4x4090_validation.json`。实际使用本地官方完整Qwen tokenizer/chat模板、Samsone tokenizer和映射、七来源合成JSONL执行CPU准备/四份worker编排/恢复/合并/修复及真实Bash入口；Qwen生成/CUDA/vc为明确替身，不代表远程四卡Qwen forward、吞吐或显存已经通过。不联网或安装依赖。本地缺少这些既有tokenizer资产时测试会失败，不静默skip。
