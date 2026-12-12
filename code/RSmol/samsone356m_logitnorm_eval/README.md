# Samsone356M LogitNorm checkpoint：MMAU / MMAR 完整评测

本包独立适配 **schema101、R3.5195 三出口 LogitNorm 训练**的最终 checkpoint。两个任务都使用 **单张3090**（`pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node`），沿用原镜像、`mellow_c8204d8` 和 Transformers4.54.1。

固定目标，不搜索 latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_151349137648162/formal/checkpoints/model--step-12789.ckpt
```

## Checkpoint 恢复与推理

`runtime.py` 使用原训练包的离线构造器完整加载原发布356M，核固定初始化 SHA256，再安装实际 schema101 decoder，恢复全部训练 state（包括 projector、32层LM、FinalNorm 和共享 concat gate）。严格检查 route/schema、完整 recipe/LogitNorm 配置、formal 非 smoke、step12789/游标[3,0]、按保存实际 rows 重算 geometry、合同自身 checksum、键/shape/FP32/finite、冻结原发布值与 frozen checksum、绑定 embedding/head、命名参数分组以及加载后的逐值一致性。拒绝旧 schema2、含 LoRA/stepbias 的 schema102 和其他训练路线。

模型只读恢复，不创建优化器，不恢复训练 optimizer/scheduler/RNG，不扫描训练数据；训练 source/data seal 保留为溯源信息。仍需远程原发布 checkpoint：`models/Samsone/samsone_356m_model_bf16.ckpt`，其 SHA256 必须为 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。

推理结构为 L1～13 → [L14～25 + 学得共享 gate]×3 → L26～32 → 一次 FinalNorm/head，即 **56次 block、3次 gate、一次 norm、原始T3 logits**。每遍 gate 都作用于全序列，保留学得参数；不会重新初始化 gate。训练时的70次 block/三出口不用于生成。**R/tau 和 .07/.29/.64 损失权重仅用于训练，推理不缩放 logits、不平均三个出口、不改为字母 likelihood。**

`recurrent.py` 仅为每次逻辑层调用提供独立的56槽 KV cache，保留原物理层编号和 Parameter 对象。每项首题在真实前缀上比较 prefill＋两个增量 token 与原 schema101 decoder 的完整无缓存重算，要求 FP32 `atol=rtol=1e-4` 且 argmax 相同；再检查有/无观察器的完整原生生成一致。参考模型共享只读参数，不额外复制一套完整GPU权重。

## 与之前的可比性

- 直接复用 `samsone356m_eval.arguments.protocol()`、原 `samsone_eval.data/scoring/storage` 及成功原模型评测比较器。
- FP32 参数及前向、batch1、seed1234、eval/inference_mode、禁用 AMP/TF32。
- 原 SoundFile float32 解码、torchaudio 各声道重采样16k、原生 mono、首30秒/右补至480000、Whisper50音频 token＋两 learned SEP。
- 原题面及原选项槽位/顺序，原生小写ASCII规范化＋精确 ` answer: `；不加题面 EOS、固定256 padding 或额外答题指令。
- 原公开 Samsone API / HF greedy、beam1、cache、最多100 new tokens、EOS0、原 decode/strip。上下文8192，检查完整 prefix＋100，禁止截断；不套用训练500上限。
- MMAU test-mini **完整1000题、Parquet物理顺序**，优先ID.wav，否则原编码bytes；MMAR **完整1000题、原metadata顺序**，保留空选项。不是分析实验的995题子集。
- 原始生成文本直接交给原官方 scorer；空答案照计1000分母，不跳题、不补题。

默认成功参考根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`。每项要求参考内 `run_config.json`、`input_catalog.json`、`evaluation_report.json`，必须完整1000题PASS。比较协议、metadata/scorer hash、ID/顺序/题目/选项/GT/题面/原音频内容；不要求不同权重的模型 prefix 相同。可用 `--reference-root` 指定此前成功的原356M FP32评测根（包含 `mmau/`、`mmar/`），缺失或不一致不会绕过。

CPU与计算节点的路径允许挂载别名：先比较原参考，再用完整 audio-root/dataset-relative 路径、scope 和原编码内容SHA构造稳定catalog；根外文件保留绝对身份。每题仍读取当前节点实际路径，不按 basename 混同文件。CPU准入绑定 checkpoint/source/catalog/assets/native prompt，GPU重新核验。输出锁、逐题fsync/checksum、损坏partial备份及同身份补缺沿用旧实现。

## 提交命令

Windows本地修改 → 用户commit/push → Linux仓库同步。`sync_files.txt` 包含本次实现、依赖、测试与审计文件；没有自动推送、安装或提交GPU。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh mmar
```

也可一次提交两个独立任务；CPU模型只加载一次，分别检查两个完整catalog/题面后释放：

```bash
bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh all
```

纯参数预览不导入Torch、不读权重或数据；CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh all --preflight-only
```

单项可覆盖 `--checkpoint`、数据/scorer路径及 `--output-dir`，仍严格检查该训练路线；`all` 的统一输出覆盖用 `--output-root`。某个数据集准入/提交失败会单独记录，另一个已准入任务可继续；共享模型失败则零提交。日志和提交报告在 `code/RSmol/log/samsone356m_logitnorm_eval/`。

## 输出与续跑

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_logitnorm_eval_fp32_step12789_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/step-12789/
├── mmau/
└── mmar/
```

每项查看 `evaluation_report.json`、`official_evaluation.txt`、MMAU的 `predictions_fixed_order.json` / MMAR的 `predictions_official.json`、`raw_generations.jsonl`、`input_catalog.json` 和 `run_config.json`。成功必须 `status=PASS`、`rows_completed=1000`、官方 `reported_rows=1000`、首题 cache/reference 与生成一致性通过。失败可同一命令续跑；已完成题目不重复生成。完整1000题已有输出时仍做环境/输入/模型准入，再只重评分；此入口不承诺无权重重评分。

## 本地验证范围

离线验收脚本 `tests/validate_samsone356m_logitnorm_eval.py` 使用现有依赖。数值验证使用真实小native32、完整34111 BPE/输出头、非恒定学得gate、eager/SDPA缓存与原训练T3、原生HF生成、实际WAV及完整1000题官方scorer/续跑夹具。小audio encoder/features、生产初始化构造接口和vc为明确夹具；不代表生产checkpoint或CUDA已实跑。结果及失败历史保留在 `audit_reports/samsone356m_logitnorm_eval_validation.json`，交付检查见相邻 delivery 报告。Windows本地torchaudio ABI适配仅存在于测试启动器，不进入Linux生产代码。
