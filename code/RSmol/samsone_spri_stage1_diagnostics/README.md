# Samsone SPRI Stage1 checkpoint diagnostics

独立只读诊断已完成的 schema42 / step11543 checkpoint，不修改训练、正式评测、manifest 或权重。
复用已有严格模型恢复、原生音频/文本处理、MMAU 少样本 reader 与原生 greedy generation。
Windows 本地维护代码，经用户 GitHub 同步；权重、初始化 artifact、数据和执行均在远程 Linux。
直接使用当前节点的CPU，默认4个线程；不排队、不调用vc、不申请GPU、不做staging。
`--submit` 仅兼容旧命令，效果与不传该参数相同，均立即在当前节点执行。

现有训练 `metrics.jsonl` 已有 `router_entropy`、`routing_counts`、`routing_assignment_share`、
`routing_valid_tokens` 和定期 `gradient_ratio`；没有分支输出比、logits spread 或权重漂移。

## 指标定义

- 逐 L6–25 观察实际选中专家的输出，按实际 Top-2 归一权重累加 `Routed(x)`；
  Shared 取同次前向真实输出。不用 `MoE(x)-Shared(x)`，不重新执行专家，不改变路由。
- `routed_over_shared_fro = sqrt(sum_token ||Routed_t||²) / sqrt(sum_token ||Shared_t||²)`。
  另报告逐 token 比值的 mean/min/max/p50/p95、两个分支各自的 token L2 分布。
  Shared 范数 <=1e-12 的 token 明确计数并排除逐 token 比值；整体分母近零时记录 null。
- 每 token 的 `max(router_logits)-min(router_logits)`，及该组所有 logits 的最小/最大值。
- 路由熵来自 **全部四个专家的 softmax**，不是 Top-2 重归一概率；最大值 ln(4)=1.386294，
  同时报告除以 ln(4) 的归一熵、最大概率和每专家分配率。
  `assignment_share=count/(2N)` 均衡时25%；`token_selection_rate=count/N` 均衡时50%。
- CPU 对实际训练初始化的320个矩阵逐项比较：20 Router、240 Routed Gate/Up/Down、60 Shared。
  `relative_l2 = ||W_checkpoint-W_initial||₂ / ||W_initial||₂`，矩阵视作向量（即 Frobenius norm）。
  同时保存初始/当前范数及绝对变化；按角色汇总时先合并平方和，不能平均各矩阵比值。
  **Down 对比的是实际 SVD 残差初始化，不是原 dense Down。** 小初始分母可使 Down 相对变化很大，
  不能直接与 Gate/Up 的变化率比较并据此判异常。

按样本、数据集和 ReasonAQA 视图汇总，token 加权。范围包含 all / audio / sep / prompt / answer_prediction。
ReasonAQA 使用训练相同的完整答案 teacher forcing；额外报告 answer_input（含EOS输入）。
answer_prediction 是预测答案/EOS的前一位置，故与 prompt/answer_input 有交叠，不是互斥分区。
MMAU 使用原生 greedy、cache、max100/EOS0；额外报告 decode_input。
最后一个生成 token 不再送回模型，因此 decode_input 数通常比生成数少1。

默认各取8条：ReasonAQA 四个视图各先取2条，MMAU 取原物理顺序前8条。
可 `--samples 1..20`；不是随机代表样本或正式准确率评测。只解码选中音频，不全量审计/索引/staging。
每条再做一次无分支观察器的前向/生成校验：teacher forcing FP32 logits 容差1e-4且答案预测argmax相同，
MMAU 生成IDs/text/prompt/prefix相同。无训练、反向、optimizer、SVD重算或评分。

## 远程执行

本地按 `sync_files.txt` 审阅提交，经 GitHub 同步到远程后，在 RSLAM 根运行。
默认 checkpoint 为用户指定的 `formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt`。

纯预览，不读权重/数据、不提交：

```bash
bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh --check-args
```

在当前CPU/登录节点直接运行，沿用已有 mellow_c8204d8，跑两种数据各8条并比较权重：

```bash
bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh
```

旧命令 `bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh --submit` 同样CPU直跑，不再提交作业。
只跑一个数据集的4条记录，或通过 `--cpu-threads N` 显式设置线程数：

```bash
bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh --dataset mmau --samples 4 --cpu-threads 4
```

权重变化完全不需要样本/音频/GPU，可先直接在 CPU 上运行：

```bash
bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh --weights-only
```

设备固定为CPU（兼容 `--device cpu`），shell入口屏蔽CUDA可见设备；不自动选择GPU或增加线程。

初始化目录默认从训练 `formal/attempt-*.json` 自动定位，并核 checkpoint 保存的
`moe_initialization_seal`、原发布权重SHA及 artifact 完整性。目录必须含 `initialization.json` 和 `model.pt`。
若缓存搬迁，使用 `--moe-initialization /actual/cache/hash`；不重新SVD，不把 dense Down 当替代基准。
若 artifact 已删除，`--skip-weight-drift` 仍可进行激活诊断，并明确将权重指标标为未运行。

支持覆盖 `--checkpoint`（仍需同一最终11543合同）、`--initial-checkpoint`、`--text-model-dir`、
`--whisper-dir`、ReasonAQA `--data-dir`、MMAU `--dataset-dir/--metadata-json/--parquet/--audio-root`。
`--output-dir` 必须独立且不存在；同目录不覆盖或混写，每次默认新时间戳目录。

## 输出和验证范围

默认 `outputs/RSmol/samsone134m_spri_diagnostics/<timestamp>/`：

- `report.json`：PASS/FAILED、checkpoint/合同身份、完成样本数、模型恢复核验；PASS仅表示诊断完成。
- `weight_drift.json`：逐层/逐专家/逐矩阵及角色汇总的绝对、相对变化。
- `samples.jsonl`：每条原始题面/目标或生成结果，以及20层各范围的激活统计。
- `activation_summary.json`：按数据集/ReasonAQA视图汇总；仍须分别解读 teacher forcing 与自由生成。

进度直接打印到当前终端，详细结果写入上述独立目录；不创建调度作业日志。
`report.json` 明确记录 `execution=local_cpu`、CPU线程数、`scheduler_submission=false`、`staging_run=false`。
查看逐层 `answer_prediction` 最适合比较直接参与答案预测的位置；同时参考 prompt/audio，
不能仅凭负载均衡或单一输出范数认定专家有用/无用。

测试 `tests/test_samsone_spri_stage1_diagnostics.py` 覆盖独立全专家矩阵参考、实际30层前向与KV增量、
观察器移除/异常清理、真实WAV和完整tokenizer的teacher forcing、原生greedy生成、零Shared分母、
实际初始化artifact绑定与漂移、样本选择、无ML纯预览、默认CPU及旧--submit兼容入口不触发调度。
本地小LM/音频encoder/features及生产构造入口为明确夹具；该诊断尚未读取远程生产权重/音频。

本版本地验证：9/9 CPU通过、0skip（主体3.226秒）；含CPU直跑与旧--submit兼容行为。
