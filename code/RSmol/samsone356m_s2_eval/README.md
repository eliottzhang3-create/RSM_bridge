# Samsone356M S2：两个最终 checkpoint × MMAU/MMAR

Windows 本地维护核心代码，经 GitHub 同步到 Linux；权重、原始音频、评测集和输出仍在远程。本包隔离新增，原 Samsone134M/356M、训练包及分析实现不改。入口 `run_samsone356m_s2_eval_3090.sh`。

## 注册模型

| `--model` | 训练版本 | 固定 run | 最终 step |
| --- | --- | --- | --- |
| `full` | `samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1` | `formal_20261203_171653358432114` | 12789 |
| `l14_25x3_frozen_adapter` | `samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1` | `formal_20261204_160943771896231` | 12789 |

默认 checkpoint 为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/<训练版本>/<run>/formal/checkpoints/model--step-12789.ckpt`，不搜索 latest。两者均为原封存 S2 StrongAC 直接答案＋AVQA，272824条、GBS64、3epochs，4263 updates/epoch，完成游标 `[3,0]`；与 merged AudioMCQ/CoT 版本分开。

`full` 恢复 schema1，全32层单遍和已训练 projector/LM。Frozen Adapter 恢复 schema3：原 Samsone 权重全冻结，新增11,561,477参数，其中 LoRA3,256,320；L1–13 → L14–25 ×3 → L26–32，共56次逻辑 block，final norm一次。复用原八卡训练包的 `adapters.py`、`recurrent.py`，不使用另一路 `_direct_4gpu` 或 concat gate 结构。

## 可比性与恢复规则

评测协议与 `samsone356m_eval` 完全相同：FP32参数/前向、batch1、eval、inference_mode、无AMP/TF32、seed1234；SoundFile float32，各声道先16k再mono，首30秒/右补480000，再原Whisper特征、50音频token及两SEP。题目/选项原序，原生小写ASCII归一化，末尾精确 ` answer: `，题后无EOT、无固定256补齐。

使用原公开 `Samsone356M.__call__` 和 Hugging Face greedy generate，单beam、KV cache、最多100个新token、EOS0及原decode/strip。生成原文直接交原数据集官方 `evaluation.py`；不做字母likelihood、标签抽取或正文改写。MMAU1000保持Parquet物理序、官方ID、优先ID.wav否则原bytes；MMAR1000保留原metadata及空选项编号。空答仍计1000分母，坏题停止后补缺，不跳题/换题。

提交端每个模型做一次CPU完整权重准入。仅恢复模型，严格检查schema/route/完整recipe/geometry/step/cursor/FP32、自身contract checksum、初始化SHA、全部tensor键/shape/dtype/finite、冻结参数和冻结checksum、绑定embedding/head别名；加载后逐值验证。原初始化为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，以FP32构造比较。历史训练源码SHA只记录溯源，不因当前源码SHA不同拒绝模型；不恢复optimizer/scheduler/RNG，不扫描训练集。

Frozen Adapter每题只运行一次原Whisper/pooler/projector，通过局部hook捕获Whisper1–4的raw block输出（第4层在final LayerNorm之前），同窗平均到150位置，原独立投影/归一化进入crossattention。完整prefill按训练执行三轮音频回注/SEP重置/两次文本entry/24次mixer。增量仅计算新增文本，旧音频/SEP已分别保存在56个逻辑KV槽；不重复追加音频，不改物理layer_idx。Whisper记忆及hook每题结束或异常时清理。

首题必须通过prefill＋两步增量对完整无cache重算的FP32 logits对照（atol/rtol均1e-4，top1相同），Frozen Adapter参考直接调用原训练decoder；另比较有无观察hook的完整生成IDs/原文/输入prefix。正式生成逐步检查32/56层轨迹、KV长度、有限FP32 logits；Frozen Adapter还检查entry/mixer/audio/norm次数。未通过则不评分。

原生SmolLM2-360M config/tokenizer使用已交付 `samsone356m_eval/assets/smollm2-360m`；完整BPE、34111剪枝映射、32×960/15:5 GQA及Whisper配置离线验证，无下载/安装/自动音频后端回退。

## 同步和提交

本地审阅后通过GitHub同步；本实现不会自动stage/commit/push。

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_eval/sync_files.txt
# 审阅 diff 后自行 commit/push。
```

远程RSLAM仓库根，一次提交四项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_eval_3090.sh all
```

或分别提交四项：

```bash
bash code/RSmol/run_samsone356m_s2_eval_3090.sh mmau --model full
bash code/RSmol/run_samsone356m_s2_eval_3090.sh mmar --model full
bash code/RSmol/run_samsone356m_s2_eval_3090.sh mmau --model l14_25x3_frozen_adapter
bash code/RSmol/run_samsone356m_s2_eval_3090.sh mmar --model l14_25x3_frozen_adapter
```

每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，原环境 `mellow_c8204d8` / Transformers4.54.1。四项同时排队申请四张卡；也可逐项复用一张卡。`all --model full` 或 `all --model l14_25x3_frozen_adapter` 每次提交该模型的两个任务。

```bash
bash code/RSmol/run_samsone356m_s2_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_s2_eval_3090.sh all --preflight-only
```

`--check-args`只预览参数/vc命令，不读权重/数据、不导入Torch、不提交；`--preflight-only`做CPU模型/环境/数据与参考比较，不提交。`SUBMITTED`仅代表入队，`READY_FOR_GPU`仅代表CPU准入。

默认与之前356M评测一样，以成功的原134M FP32结果核对完整输入和协议：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`。需要三个文件：`run_config.json`、`input_catalog.json`、`evaluation_report.json`，且原官方1000题评分PASS。也支持显式 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32` 使用已成功的原356M结果；不假设其已经完成，不自动绕过检查。两种参考只允许原FP32原生协议，逐题核对问题、选项、ID、prompt、音频内容、metadata及scorer摘要；模型权重和prefix不要求相同。

## 输出与恢复

默认根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_eval_fp32_step12789_v1/`，下分 `<model>/<固定run>/step-12789/{mmau,mmar}/`；不混写旧模型结果。可 `--output-root` 改总根，单模型/单任务才允许 `--output-dir`。

主要文件：`evaluation_report.json`、`run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、`official_evaluation.txt`、MMAU `predictions_fixed_order.json` 或 MMAR `predictions_official.json`。提交报告和JOB日志在 `code/RSmol/log/samsone356m_s2_eval/`。

复用原逐题fsync/内容checksum、输出锁、身份冲突拒绝、partial尾备份及补缺。中断后重跑相同提交命令；已完成1000题时仍准入模型/输入但不再生成，只重跑官方评分。最终以 `evaluation_report.json: status=PASS`、`rows_completed=1000`、`official_evaluation.status=PASS`及`reported_rows=1000`为准。

## 本地验证范围

`tests/validate_samsone356m_s2_eval.py`运行离线CPU验证，报告 `audit_reports/samsone356m_s2_eval_validation.json`。包含真实小Whisper4/32物理层/56逻辑KV槽、完整原tokenizer、开启已学习分支的eager/SDPA多长度增量对原训练完整重算、原公开生成及上下文清理、生产960维meta参数库存、实际schema1/3序列化和严格拒绝、四组各1000合成输入的原官方scorer子进程、恢复/提交参数链。本地测试的mel特征、原模型准入及vc是明确夹具；远程生产checkpoint、3090 CUDA、峰值显存/吞吐和真实分数需提交后验证。

最终完整回归 **59/59通过、0skip**（约255秒），包含原有43项和新增16项。初轮夹具漏设剪枝映射的失败及修复后14项复验保留在validation_runs；最终以latest为准。本地Python3.13/Torch2.15CPU/Transformers4.54.1；torchaudio扩展ABI适配仅用于本地测试，不进入生产代码。
