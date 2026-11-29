# Samsone-134M：MMAU test-mini / MMAR 完整评测

完整运行MMAU test-mini 1000题和MMAR 1000题，原始生成文本交原官方评分脚本。
复用已在远程小样本跑通的 `samsone_stage1.runtime`、SoundFile/libsndfile解码和torchaudio重采样。
默认FP32、batch1、16k、先重采样后mono、开头30秒/短右补零、原Whisper特征和50音频token；
完整继承Samsone encoder/projector/30层SmolLM2/SEP，原prompt规范化、greedy/cache/max100/EOS设置保持。
不训练、不安装依赖、不使用TorchCodec/FFmpeg、不使用Mizar的32k/fixed20/prompt256/300-token推理。

## 同步和提交

本地Windows仓库根，完整同步清单含本包和第一阶段依赖/配置：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_eval/sync_files.txt
git commit -m "Add full Samsone MMAU and MMAR evaluation"
git push
```

远程Linux仓库根，一次提交两项独立作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_eval_4090.sh all
```

单项提交：

```bash
bash code/RSmol/run_samsone_eval_4090.sh mmau
bash code/RSmol/run_samsone_eval_4090.sh mmar
```

每项 `pdgpu-4090 / 1 GPU / 8 CPU / 32G / 1 node`，沿用原镜像和 `mellow_c8204d8`。
先在提交进程执行一次共享CPU完整模型预检，再逐项核对完整数据、音频来源和官方评分资产。
CPU预检失败不提交；一项数据/提交失败不阻止另一项，整体退出非零。
GPU容器内再次检查实际SoundFile环境、全量数据和严格加载权重。

只检查参数，不读远程资产或提交；或执行实际CPU预检但不提交：

```bash
bash code/RSmol/run_samsone_eval_4090.sh all --check-args
bash code/RSmol/run_samsone_eval_4090.sh all --preflight-only
```

默认checkpoint：
`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt`。
默认文本配置/tokenizer目录 `models/SmolLM2`，Whisper两个官方JSON使用第一阶段随代码配置。
非默认资产可传 `--checkpoint`、`--text-model-dir`、`--whisper-dir`。
`SAMSONE_CONDA_ENV` 可显式覆盖环境；不会自动安装或切环境。
`--dtype bfloat16` 仅显式诊断选项，默认FP32且不自动降精度。

## 数据顺序与评分

MMAU默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAU_test_mini/`：
`mmau-test-mini.json`、`test_mini.parquet`、`test-mini-audios/`、根目录的 `evaluation.py`。
按parquet物理顺序逐条读取并按ID连接官方JSON，保持选项原序；优先原ID.wav，缺失时用parquet原编码音频。
逐条释放编码音频，不把1000条音频一次性留在内存。

MMAR默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR/`：
`MMAR-meta.json`、`mmar-audio/`、`code/evaluation.py`。
按实际metadata原顺序读取，保留空选项槽和全部原选项；不排序、不筛选或补抽。
生成题面与第一阶段相同；标准答案只记录为评测元数据，不另加进模型输入。

沿用现有Mizar评测的官方资产核验：MMAU-v05.15.25的metadata/scorer及分布、MMAR官方ID集合/分布/评分语义，
支持MMAR GitHub/HF的 `answer_prediction` / `model_prediction` 字段差异。
这些是benchmark资产核对，不检查checkpoint训练源码SHA或训练配置。
单项可用 `--dataset-dir`、`--metadata-json`、`--parquet`、`--audio-root`、`--evaluation-script` 覆盖。
`all`不接受歧义的单项数据/评分脚本覆盖；输出根可统一用 `--output-root`。

严格生成全部1000题，任何数据/推理异常停止并保留已完成记录，不跳过题目缩小分母。
只有完整1000条才运行原 `evaluation.py --input ...`；评分字段通过脚本AST识别。
生成文本保持Samsone公开接口原文（仅其原生strip），不去选项字母、不改写为选项正文、不注入答案。
空回答仍进入完整分母，由官方评分计错。主指标使用官方string-match，不混用其它字母命中指标。
保留官方完整stdout/stderr和任务/难度/类别等分项；必须返回码0且有效总分分母1000才记最终 `PASS`。

## 输出、续跑与成功状态

默认独立输出，不混入第一阶段五题结果：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmar/
```

- `run_config.json`：实际checkpoint、数据、音频、tokenizer/配置、后端、环境版本和代码的续跑身份。
- `input_catalog.json`：全部输入的题面/原序/元数据与实际音频内容摘要，不存编码音频。
- `raw_generations.jsonl`：逐题完整元数据、原始文本、两套token IDs、prefix/音频/特征指纹等。
- `progress.jsonl`：逐题已完成状态，raw记录是恢复依据。
- `predictions_fixed_order.json`（MMAU）或 `predictions_official.json`（MMAR）：完整官方schema的1000条预测。
- `official_evaluation.txt`：官方评分脚本完整输出。
- `evaluation_report.json`：覆盖率、空回答数、官方总分/分项、实际模型审计和最终状态。

提交报告及GPU日志位于 `code/RSmol/log/samsone_eval/`。
`SUBMITTED` / `READY_FOR_GPU`只表示提交/预检通过；最终每项 `evaluation_report.json` 的 `PASS` 才表示完整评测成功。
第一题仍执行一次观察调用和一次相同后端下的公开调用对照。
SoundFile后端是明确选择，与原官方FFmpeg波形或生成逐token等值不作保证。

中断后原命令重提，只生成缺少的题；全部生成完但评分失败时，重提会校验模型/输入后仅重跑评分。
不重新采样或修改已完成答案。身份冲突、坏完整行或进度冲突直接拒绝；不覆盖旧拥有者的报告。
仅未写完的JSONL末行会先备份到 `*.partial-*.bin` 后截回完整边界，再补算该题。
输出目录有进程锁，防止并发写同一任务；需要重新实验可显式给新的 `--output-root`。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
git diff --check
```

验收包含第一阶段真实CPU模型/音频回归，以及两项完整1000题、13题中断续跑、坏行/身份/进度拒绝、
官方评分脚本实际子进程和真实Bash入口。全量流程的metadata/parquet/audio为合成夹具，GPU模型和资产准入为明确夹具；
不以本地结果冒充生产GPU/权重或真实benchmark分数。
两个官方评分脚本测试缓存需事先存在于 `.cache/samsone_eval_reference/`，测试本身不联网；
来源为项目原登记的Sakshi113/MMAU commit110127f和ddlBoJack/MMAR commit3bce090的evaluation.py。
完整词表测试仍需要第一阶段manifest登记的本地Samsone官方源码。

评分来源：[MMAU](https://github.com/Sakshi113/MMAU/blob/110127f54c0dfba3faa5ec9feee4a7e4148679c5/evaluation.py)、
[MMAR](https://github.com/ddlBoJack/MMAR/blob/3bce090a967db576c8ad433b290a8da582d6d2a0/code/evaluation.py)。
