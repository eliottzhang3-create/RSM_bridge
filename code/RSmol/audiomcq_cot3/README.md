# AudioMCQ 三步 CoT：CPU 审计与单卡 20 条试跑

独立数据准备工具，不接入现有训练路线。Windows 本地只改代码，经 GitHub 同步到 Linux；原始 metadata、模型、tokenizer 和生成结果留在远程。以下命令在远程仓库 `/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM` 执行。

本目录提供审计和固定20条pilot；用户确认的八卡全量生成已在独立[全量工具](../audiomcq_cot3_full/README.md)实现，入口为`run_audiomcq_cot3_full_8x3090.sh`。`pilot_selection.json` 保存原始行引用；试跑按字节偏移读取原 JSONL，临时组装三字段输入，不额外生产一份只有 CoT 的 manifest。

## 转换合同

- 输入 Qwen：原始 `question`、保持顺序的 `choices`、完整 `unstructured_cot`。不输入 `answer`、`structured_cot`、音频或其它字段。
- 仅移除最后一句得出答案的句子，Qwen 原样返回 `removed_final_sentence`；没有这类末句时返回空串。更早出现的答案表述允许保留。
- `question_analysis` 分析问题；`audio_description_1`、`audio_description_2` 是音频描述的两部分，无额外角色分工。原句优先，最小改写；短描述拆分，长描述融合，保持顺序，不补造音频事实。
- prompt 在 `prompt.txt`，输入和输出 schema 由 `prompt.py` 拼接。已经删除 “and aim to fit within 60 target-model tokens”，不要求 Qwen 估计 Samsone token 数。
- 程序在生成后依原生顺序 lowercase、处理 4+ 空白、去非 ASCII、合并 3+ `-`/`#`，使用完整 SmolLM2 base tokenizer 和原生 34111 prune map。每步正文直接保留前 60 IDs，不含 stage 名/EOS；不因超长请求模型重写。
- 保存原始生成文本、规范化完整文本、截断前后长度、截断标志、完整原始 metadata、base 和 Samsone token IDs。最终 `text` 是保留 IDs 的 decode；后续监督应使用保存的 `token_ids`。`decoded_text_roundtrip_exact` 诊断 decode 后重分词是否相同。
- 三步非空/JSON/stage/词表映射/EOS 由程序验证。`removed_final_sentence` 保留为字符串型参考字段，不校验与原文的后缀匹配，也不使用它检查步骤中的文本；引号/句号位置不同不会失败。prompt仍优先要求原样返回，但这不是程序准入条件。语义忠实度及末句是否完整需要人工查看 preview。未用正则粗暴删除所有答案表述。

## 1. CPU-only 审计

默认激活既有 `mellow_c8204d8`。审计只用 Python 标准库，显式隐藏 CUDA，不加载 ML 库、模型权重，不读取或 stat 音频。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/audit_audiomcq_cot3.sh
bash code/RSmol/audiomcq_cot3/run.sh verify
```

从 `/hpc_stor03/sjtu_home/jinwei.zhang/data/AudioMCQ/datasets` 流式扫描七个 `AudioMCQ_<source>.jsonl`。检查真实 JSON 转义、重复键、字段、四选项、答案唯一匹配、source 和 strong/weak 标签。原始 ID 支持字符串或整数，保留类型。同一个 recording 的不同问题正常保留；完全重复 QA/CoT 报 warning，也保留。

按用户确认的 v2 规则，仅当其它字段均有效、`answer.strip()` 对原始选项的匹配数不是 1 时过滤该行（零匹配或多匹配）；不猜测纠正答案。原 JSONL 保持不变，该行仍保留在 index，状态 `FILTERED`，原因和匹配数同时记入 `filtered_rows.jsonl` 和 `issues.jsonl`，不参加抽样或推理。其它格式/字段错误仍使审计失败，不能被答案过滤掩盖。报告区分原始 `rows`、可用 `eligible_rows`、`filtered_rows`、`invalid_rows`，按来源保存对应计数。

每个物理行都有 index：source、行号、原始字节偏移/长度、原始行 SHA256、状态。错误逐行写 `issues.jsonl`，全文件继续扫描；有未获准过滤的错误不发布成功 `manifest.json`，不提交 GPU。原失败目录保留；更新 v2 后使用新 `--audit-dir .../source_audit_v2` 重跑，并在后续 verify/submit 传相同目录。旧 v1 成功审计也需新目录重建。同一成功审计再次执行会验证后只读复用；源文件、产物或工具源码漂移则拒绝复用。

默认输出 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_v1/source_audit/`：

| 文件 | 内容 |
|---|---|
| `audit_report.json` | 实际行数、来源/题型/音频贡献统计、CoT 字符长度直方图、错误/重复计数 |
| `issues.jsonl` | 每条错误、获准过滤或重复 warning 及源行定位 |
| `filtered_rows.jsonl` | 已过滤的答案不匹配/不唯一记录，原行身份、问题/答案/选项和匹配数 |
| `index.jsonl` | 所有物理行的追溯索引 |
| `pilot_selection.json` | 固定 seed1234 分来源 reservoir 抽样：前六来源各 3，TACOS 2，共 20，按原始全局顺序运行 |
| `manifest.json` | 最后发布的成功封存，绑定源码、输入和产物摘要 |

不假设实际数据条数等于官方参考或旧训练 view 数。每来源必须有足够有效记录满足配额。源目录覆盖用 `--data-dir`；自定义审计目录必须在后续 verify/submit 同时传 `--audit-dir`。

## 2. 先检查已有环境

```bash
bash code/RSmol/audiomcq_cot3/run.sh env \
  --report /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_v1/environment_existing.json
```

检查默认 `models/Qwen4B` 的 config/分片存在及 stat、真实 Qwen3.5 类导入、离线 AutoConfig/Tokenizer、`enable_thinking=False` 模板、Samsone 完整 tokenizer。`CPU_READY` 表示 CPU 准入成功；没有加载权重或测试 CUDA kernel。实际 config 必须是 Qwen3.5-4B `Qwen3_5ForConditionalGeneration`，不能只凭目录名判断。权重分片只记录 size/mtime，不声称完整内容 hash。

既有环境适用就直接使用。检查失败不会安装任何包或提交 GPU。仅当报告明确为环境不兼容时，使用独立 fallback：

```bash
bash code/RSmol/audiomcq_cot3/clone_env.sh
export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot
bash code/RSmol/audiomcq_cot3/run.sh env
```

`clone_env.sh` 再检查既有环境，若已适用直接退出；否则 conda clone 到**新环境**，固定现有 torch，安装 `transformers==5.3.0` 及其解析依赖，再功能检查。不修改源训练环境，不自动升级 torch/CUDA 或安装可选卷积/FLA/FlashAttention。包安装需要远程能访问对应包源。若当前 torch/CUDA 无法运行目标 GPU，单卡 pilot 会具体报错；本脚本不猜测更换 CUDA wheel。

若新环境已创建但模型类仍无法导入，先用 `python -m pip show transformers` 查看新环境实际版本。仍为4.54.1表示适配安装尚未成功；不必重新clone。在 `audiomcq_qwen35_pilot` 中保存 `torch==当前版本` 的临时constraints文件，执行 `python -m pip install --upgrade --constraint <该文件> 'transformers==5.3.0'`，再跑env功能检查。保留pip原始失败信息，不用`--no-deps`、不自动卸载训练包，也不要仅凭conda提示符认定安装完成。

默认 base：`/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3`；可设 `RSMOL_CONDA_BASE`。选择环境可设 `AUDIOMCQ_COT3_ENV`（优先）或已有 `SAMSONE_CONDA_ENV`。fallback 可传 `--source`、`--destination`（新 conda 名）、`--report-dir`、`--model-dir`、`--tokenizer-dir`。适配失败保留独立环境和报告；再次尝试应选新名字/报告目录，不能直接重写旧适配现场。

## 3. 单卡固定 20 条试跑

先选一种卡运行；两个入口默认共用 `pilot20` 输出目录，不能同时提交。正式入口在登录节点先执行 CPU 审计验证/环境检查，再单次 vc 提交 **1 GPU / 8 CPU / 32G / 1 node**；不会自动运行八卡任务。

```bash
# 仅预览，不读资产、不提交 GPU
bash code/RSmol/run_audiomcq_cot3_pilot_3090.sh --check-args
# CPU 准入，仍不提交 GPU
bash code/RSmol/run_audiomcq_cot3_pilot_3090.sh --preflight-only
# 正式试跑：选择这一条，或者下面的 5090 入口
bash code/RSmol/run_audiomcq_cot3_pilot_3090.sh
```

```bash
# 选择 5090 时使用这一条
bash code/RSmol/run_audiomcq_cot3_pilot_5090.sh
```

推理采用 Transformers 直接加载、单可见 CUDA、BF16、SDPA、batch1、greedy、单 beam、KV cache、关闭 thinking，默认 `max_new_tokens=1024`。不启动推理服务，不量化。输入最多 4096 Qwen tokens（含 prompt/template）；超长明确失败，不截原始 CoT。可覆盖 `--max-input-tokens`、`--max-new-tokens`。BF16 或 GPU 数量不符合时拒绝运行。

每条最多 2 次尝试（`--max-attempts 1/2/3`），仅为 JSON/结构/映射/非正常 EOS 等不合格结果重试。生成调用异常（例如 OOM）停止并保留现场，不跳行。两次均不合格的记录标记 FAILED，继续完成其余抽样；仍输出 20 行、总体 `PILOT_FAILED`。`PILOT_PASS` 仅表示 20 条程序验证通过，语义检查仍为 `MANUAL_REVIEW_REQUIRED`。

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_v1/pilot20/`：

- `run_config.json`：审计/选择/模型 stat/tokenizer/源码/依赖/解码身份。
- `raw_generations.jsonl`：逐条 fsync，包含完整原始回复、重试和样本记录。
- `pilot_manifest.jsonl`：原 metadata（含题目和选项）、三步 `cot_steps`、移除句子、长度、token IDs 和状态；失败行也保留。
- `preview.md`：每条原 CoT、删去句子、三步截断前后文本及 token 数，供人工审核。
- `pilot_report.json`：20 条状态/重试数/各步截断数。环境、模型和提交报告分别落盘。

同一命令重跑会严格核对身份、源行和 journal，完成 7 条就补余下 13 条；完整 20 条只重新验证和整理产物，不加载模型。半行先备份再恢复；完整行校验损坏、重复、进度超前或身份变化均拒绝继续。FAILED 是已完成的失败记录，重跑不会隐式覆盖；需要改变参数/重试失败行时换 `--output-dir` 重新做整组 20 条 pilot。

CPU 审计目录和 pilot 目录以相邻 `.lock` 文件夹互斥。正常异常会释放；进程被 kill 后可能保留锁，须先确认原进程和 GPU 作业已退出，再人工处置锁，不要并发启动。

## 本地验证与同步

使用已有 `.hrm_test_runtime`，不安装依赖：

```powershell
.hrm_test_runtime/Scripts/python.exe -B tests/validate_audiomcq_cot3.py
git add --pathspec-from-file=code/RSmol/audiomcq_cot3/sync_files.txt
git diff --cached --stat
```

验证结果记录在 `audit_reports/audiomcq_cot3_validation.json`。真实执行标准库审计、官方完整 tokenizer/映射、恢复与 Bash 入口；Qwen/CUDA/vc/conda 使用明确的接口夹具，不代表远程模型、元数据、3090/5090 或 BF16 推理通过。测试需要已有官方 tokenizer 本地参考；路径从 `samsone_stage1/upstream_manifest.json` 获取。

同步清单仅列代码、两份既有分词依赖、测试、文档和报告；不含数据、权重、环境、临时产物。自行 review/commit/push，远程 `git pull --ff-only` 后执行以上命令。其它训练与评测实现保持原样。
