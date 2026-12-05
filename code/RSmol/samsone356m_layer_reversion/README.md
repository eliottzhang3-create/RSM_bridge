# Samsone 356M 单程 S2：MMAR 整层参数回退滑窗实验

本地 Windows 只开发核心代码，经 GitHub 同步到远程 Linux；权重、MMAR 和 GPU 作业均在服务器。独立新增包和输出 namespace，不修改已有训练、循环模型或评测入口。此处的 checkpoint 是**单程 full 微调**，不是 L14–25 三循环 concat gate。

固定微调权重：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt
```

固定原始参数来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

## 条件与度量

采用全部 **32 个物理 decoder 层**，报告层号从 1 开始，代码索引从 0 开始，步长为 1。

| target | 替换范围 | 窗口数 | 含完整微调基线的条件数 |
| --- | --- | --- | --- |
| `4` | L1–4、L2–5 … L29–32 | 29 | 30 |
| `8` | L1–8、L2–9 … L25–32 | 25 | 26 |
| `all` | 两种宽度，共用一次基线 | 54 | 55 |

每个窗口将**对应整个 decoder block 的所有 state**回退为发布 checkpoint 加载并转换到 FP32 的值，包括 q/k/v/o、MLP gate/up/down 及 block 内两个 RMSNorm。保留微调后的 projector、窗口外层、末尾 final norm 及所有其他非 block 状态。冻结的 Whisper、SEP、embedding/绑定 head 也保持微调 checkpoint 中的严格恢复值。模型始终原生 L1→L32 单程，使用 32 个原生 KV 槽。

先从原发布模型捕获所有 donor block，再按现有 full S2 合同严格恢复微调 checkpoint，最后建立训练值备份；不恢复 optimizer、scheduler、RNG，不扫描训练数据。检查 schema1、准确 route/recipe/geometry/step12789/cursor[3,0]、合同 checksum、初始化 SHA、全部 state 键/shape/FP32/finite、冻结值及 checksum、embedding/head 别名和恢复后逐值一致。训练源码 SHA 只做历史溯源。

每次进入条件前核对完整微调基线；替换后逐值核对所有选中及未选中 block、非 block 指纹与 Parameter 对象身份；正常退出和异常退出都恢复并核验。各题原生 generate 新建 cache，各条件没有累积回退。

每个条件完整推理原 MMAR 1000 题，不抽样、不跳坏题。沿用已有 native FP32 设置：SoundFile 各声道 16k 重采样后 mono、首 30s/右补至 480000、原 Whisper 50 个 audio token/两 SEP、原 metadata 顺序和空选项槽、原生归一化及精确 ` answer: `、greedy/单 beam/cache/最多 100 新 token/EOS0、seed1234、无 AMP/TF32。生成原文直接交原官方 scorer；空答保持在 1000 分母中。每条件首题验证 prefill+两次增量对完整 no-cache 计算，再验证带观察与无观察的完整生成一致。

主要度量是官方 accuracy 和 **drop_pp = 完整微调基线正确率 − 窗口回退正确率**。正值越大，表示模型对该窗口所学参数的依赖越强；负值表示回退使正确率上升。输出逐题配对的 correct→wrong/wrong→correct 数、四大类别分数与同宽窗口排名。窗口重叠，结果不可相加，也不能单独解释为各层可分离的因果贡献。

## 同步与提交

本地 PowerShell，先审阅本任务差异及同步清单，再执行自己的 Git 提交/推送：

```powershell
Set-Location C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git add --pathspec-from-file=code/RSmol/samsone356m_layer_reversion/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone 356M MMAR layer reversion windows"
git push
```

同步清单包含已有传递依赖及本次新增文件；不是下载权重/数据清单。独立 `parent_sources.json` 核对原有来源保持。

远程 Linux，在仓库根目录同步代码后，分别提交两个实验：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh 4
bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh 8
```

每条提交一个 **4×pdgpu-3090 / 32 CPU / 128G / 单节点**作业。每卡独立完整模型，按条件列表 `rank::4` 分配条件，无梯度同步。沿用镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、conda `mellow_c8204d8` 与已有库，不安装或升级。严格在导入 Torch 前绑定 scheduler 可见卡，并在汇总时核对四个不同 GPU UUID 和完整条件覆盖。

也可用下面这一条替代上述两条实验提交，**推荐需要两种宽度时使用**：

```bash
bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh all
```

`all` 是一个四卡作业，55 个条件、55000 次正式题目生成。分开 `4`/`8` 时分别测自己的基线，共 56 个条件、56000 次正式生成。首题额外生成/缓存对照不计入此正式题数。三个 target 各有独立目录；不要同时运行 `all` 和两条分开命令，除非确实需要三套结果。

以下操作仅预览或 CPU 完整准入，不提交 GPU：

```bash
bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh all --check-args
bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh all --preflight-only
```

`--check-args` 无需 Torch、权重和音频。`--preflight-only` 检查已有环境、两个完整 checkpoint、全 MMAR catalog、原成功评测参考；通过记 `READY_FOR_GPU`，失败零次 vc。正常提交也先进行同样 CPU 准入，随后仅调用一次 vc；`SUBMITTED` 只代表入队。

默认参考为原成功 `samsone134m_eval_fp32_v1/float32/mmar`，核对 metadata/scorer、1000 题顺序/题面/空选项和实际音频指纹，允许模型差别。可用 `--reference-root /实际原生356M成功评测根目录` 改为原 native356M 结果；其下必须有 `mmar/{run_config.json,input_catalog.json,evaluation_report.json}` 且完整 PASS。不能使用 S2 或循环模型结果作为这个原生输入参考。实验自己的基线始终由本次 full 微调模型重新推理。

## 结果、两张图与恢复

默认输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_full_s2_layer_reversion_mmar_fp32_step12789_v2/
```

下面按 target 使用 `width4/`、`width8/` 或 `all/`。每套有 `run_config.json`、`admission.json`、`input_catalog.json`、原 scorer 副本、`torchrun.log`、四 rank 报告及 `experiment_report.json`。每条件 `conditions/baseline` 或 `conditions/w4_L01_04` 等包含 raw、progress、原文预测 JSON、官方文本评分及 `evaluation_report.json`。

`analysis/` 包含：

- `window4_mmar_accuracy.png` / `.svg`：29 个 4 层窗口。
- `window8_mmar_accuracy.png` / `.svg`：25 个 8 层窗口。
- 每图上半部分是准确率和基线虚线，下半部分是 drop_pp 和零线；每个窗口有完整层号。
- `summary.json` / `windows.csv` / `ranking.json` / `paired_details.jsonl` / `analysis_report.json`，保存所有数值、分类与逐题配对。

`all` 会在同一 analysis 下生成两张图；分开运行时各自生成对应一张。只有全条件、官方完整 1000 分母、首题对照、恢复状态、来源与 rank 覆盖全部通过且图成功输出，最终才为 `PASS`。

相同命令可以续跑：身份绑定两 checkpoint SHA、协议、全部窗口、源码、输入 catalog、官方 scorer、tokenizer/config 和环境库版本。逐题 fsync/raw 为准，只补缺行；不完整尾行备份后截尾；完整坏行、progress 冲突、来源变化和错目录身份直接拒绝，不覆盖旧实验。若修改计算源码，应指定全新 `--output-root`。完成后再执行仍做准入和重新官方评分，但不再生成已有 1000 行。

2026-12-05 修复 v1 的 worker 身份误判：Transformers 的 `text_config.id2label` 和 `whisper_config.id2label` 在内存中是整数键，保存 JSON 后是字符串键，直接比较必定不等；这可以在纯 CPU 上复现。所有身份字段现在先经过与落盘一致的 JSON round-trip，`identity_format=json_roundtrip_v1`，再严格比较全部字段，不排除模型配置、权重或数据校验。真实变化仍拒绝，并在 rank 报告保存 `identity_mismatches` 的 JSON-pointer 路径/预期值/实际值及 `identity_actual.json`。

本修复默认改用上面的 **v2** 输出根；同步修复后仍使用原 `4`/`8`/`all` 命令即可。v1 失败发生在条件生成之前，保留原 v1 日志和配置，不指定旧 `--output-root` 或旧 `--output-dir`，不需要删除旧目录。实验参数、权重、MMAR 原始评分及资源保持原方案。

若服务器缺 Matplotlib，数字结果保留，状态为 `PASS_NUMERIC_PLOTS_UNAVAILABLE`，退出码 2；不自动安装。不需要重新推理，可在已有 Matplotlib 的环境对保存结果 CPU 重画：

```bash
bash code/RSmol/samsone356m_layer_reversion/run.sh analyze all
# 分开实验分别使用 analyze 4 和 analyze 8。
# 也可直接在含 Matplotlib 的 Python 环境运行，不需要模型/权重/音频：
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
python -B -m samsone356m_layer_reversion.analyze all --output-dir /实际保存的实验目录
```

分析读取冻结 raw/catalog/scorer/报告并校验完整性，使用原 scorer 的 `string_match` 逐题重算并和原 CLI 总分核对。分析不会修复/改写 raw，不导入 Torch/Transformers/音频库。重画后以 `analysis/analysis_report.json` 为最新分析状态；原 GPU `experiment_report.json` 保留当时状态。

## 本地验证范围

`tests/validate_samsone356m_layer_reversion.py` 验证真实小 native32 的完整 block 回退/异常恢复/Parameter 和 tie 保持、独立逐层加载参考、eager/SDPA 六次增量与多 token chunk、原公开生成/cache/观察 parity、实际 schema1 序列化严格恢复和拒绝。

四个真实 CPU 子进程用显式模型/GPU 准入夹具跑全 55×1000 合成题，实际经过数据遍历/音频指纹、逐题存储、原官方 scorer、配对汇总、两图渲染与完整不再生成续跑。另测真实 fsync 的 13+987 中断续跑、partial 备份、错误身份/progress 拒绝、参考篡改、无模型依赖 CPU 分析和实际 Bash 参数/引用/资源链。测试夹具分数不代表真实 MMAR。

身份修复回归使用真实 LlamaConfig/WhisperConfig/WhisperFeatureExtractor 配置，先复现旧整数键误判，再经过真实 JSON 写入/读取/输出 ownership 核验。四个全新进程实际调用生产 `worker.main` 并跨过身份 gate（GPU、模型加载与后续条件计算为明确夹具），确认到达条件函数；错误 checkpoint/配置值/输入及源码字段继续拒绝，诊断落盘后不进入推理。旧 14 项测试使用简化配置且没有跨过此启动 gate，未覆盖这个缺陷；新报告保留旧验证历史。

最终验证环境、数量与限制见 `audit_reports/samsone356m_layer_reversion_validation.json` 和 `..._delivery.json`。本地不加载生产权重，未运行 CUDA、真实四卡3090、峰值显存/吞吐或生产 MMAR 分数；这些以远程作业报告为准。
