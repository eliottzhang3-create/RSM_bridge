# Samsone 完整 AudioMCQ＋过滤 AVQA：三个最终 checkpoint 的 MMAU／MMAR

独立包 `samsone_ac_full_avqa_eval/`，绑定用户指定的三个 step12336，默认六项：每模型 MMAU1000＋MMAR1000。沿用原始成功 `samsone_eval` 的 FP32 原生生成和官方评分协议。既有训练、原始评测与旧 S2 评测代码不修改。

本地 Windows 修改核心代码，经 GitHub 同步；checkpoint、数据和结果在远程 Linux。不自动安装依赖、commit/push 或申请 GPU。

## 精确模型和恢复

| `--model` | 固定 run | 执行结构 | block／gate／KV 槽 |
|---|---|---|---|
| `l11_25x3` | `formal_20261201_085427850546290` | L1～10 → [共享 L11～25＋共享 gate]×3 → L26～30 | 60／3／60 |
| `l11_22x3` | `formal_20261201_092517276599273` | L1～10 → [共享 L11～22＋共享 gate]×3 → L23～30 | 54／3／54 |
| `full` | `formal_20261201_105252303734358` | 原生 L1～30 单遍 | 30／0／30 |

三个 checkpoint 的完整路径已登记：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_25x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261201_085427850546290/formal/checkpoints/model--step-12336.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261201_092517276599273/formal/checkpoints/model--step-12336.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261201_105252303734358/formal/checkpoints/model--step-12336.ckpt
```

不扫描 latest。注册的是合并数据 789456 行、GBS128、每轮6168步、两轮12336步、cursor=[2,0] 的版本。检查 route、schema（循环2、单遍1）、FP32、合并数据格式、500-token训练合同、冻结策略和循环合同，并验证 checkpoint 内保存合同的自身 checksum；源码 SHA 仅溯源，不要求与当前训练源码相同。

加载顺序：原发布 Samsone 完整 strict 加载作为构造和冻结参考 → 循环模型安装各自原训练 decoder → strict 覆盖完整训练 state。保留训练后的 projector、全部30层 decoder、final norm 和 gate，不重置 gate，不执行额外 post_init。核对初始化 checkpoint SHA、全部 tensor keys/shape/dtype/finite、恢复后逐值相同、冻结 encoder/SEP/embedding 与初始化相同，以及三份 embedding/head 别名和 Parameter 绑定。

两个循环模型 state 名称和形状相同，额外核对循环范围、三轮次数、完整 schedule 和门控公式，拒绝只改 route 的错误模型。第一轮和最后一轮均门控：L11～25 在 block 第25/40/55次后；L11～22 在第22/34/46次后。三轮共用训练后的 Linear(1152,576)，按 `[candidate,previous]` 计算 gate，融合本轮完整块输出与本轮块输入；final norm一次。

只恢复模型。checkpoint 中 optimizer/scheduler/RNG 不恢复，不构造训练 optimizer，不读取训练全库或重新验证训练 manifest；训练数据 seal 和源码身份保留到审计。初始化默认 `models/Samsone/samsone_134m_model_bf16.ckpt`，构造依赖原 SmolLM2 配置/tokenizer及随 stage1 提供的 Whisper 配置。

## 与此前评测保持一致

直接使用原 `samsone_eval.arguments.protocol('float32')`、数据顺序、输入构造、日志存储和官方评分代码：

- 全参数及前向 FP32，batch1、eval、无 AMP/TF32、seed1234。
- SoundFile/libsndfile FP32解码 → torchaudio逐声道16k → 原生mono → 首30秒或右补零480000 → 原Whisper特征、50audio＋两个学习SEP。
- 原问题和原序选项，经原生规范化后精确追加 ` answer: `。题面无 EOT，无固定256/PAD17；使用真实动态 prefix/mask。
- 原公开 Samsone → AudioLM → HuggingFaceLM → HF generate；greedy、单beam、KV cache、最多100个新token、首EOS0停止，原decode/skip_special_tokens/strip。
- 保留原始生成文本交原官方 `evaluation.py`；不抽取最终字母、不替换答案正文、不额外清洗 CoT。训练含 CoT 不改变此次100-token生成上限和评分规则。
- MMAU按parquet物理1000行和官方ID，原ID.wav优先、否则原编码bytes；MMAR按metadata原1000顺序，保留空选项槽和编号。空回答保留完整1000分母，错误停止后续跑，不跳过或补抽。
- 官方 scorer 成功且明确报告完整1000分母才 PASS。保留原官方总分、分项及stdout/stderr。

循环缓存仅作用于当前评测实例。物理层共享权重，各次逻辑调用独立KV；不改物理layer_idx、Parameter对象、mask/RoPE。每forward核验60/54次轨迹、三次gate精确位置、一norm、完整等长KV槽。

循环任务首题在真实native prefix上做prefill＋两步增量，与对应原训练RecurrentDecoder无cache完整重算对照：logits atol/rtol1e-4且argmax相同。失败直接停止。探针即使遇EOS也继续验证两步，不改变正式生成的EOS停止。三个模型首题都比较观察／无观察公开调用的tokens/text/prefix一致性。

提交前与GPU节点只读核对此前成功的原始Samsone FP32评测，默认参考根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/
```

根下 `mmau/`、`mmar/` 各需要 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。检查PASS/1000、原协议/初始化checkpoint/metadata/scorer、逐题ID/顺序/问题/选项/prompt/音频bytes。挂载路径可不同，音频内容须相同；训练后projector输出不与原模型做相等要求。参考结果移位时使用 `--reference-root /absolute/original/float32`；缺失或差异具体报错，不跳过核对或改写旧结果。

## 同步与提交

本地仓库根，由用户检查后执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_ac_full_avqa_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add merged AudioMCQ AVQA Samsone checkpoint evaluation"
git push
```

远程仓库根，一次提交全部六项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all
```

按模型提交，每条两项：

```bash
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all --model l11_25x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all --model l11_22x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all --model full
```

六条单项命令：

```bash
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmau --model l11_25x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmar --model l11_25x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmau --model l11_22x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmar --model l11_22x3
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmau --model full
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh mmar --model full
```

每项独立 `pdgpu-4090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境 `mellow_c8204d8`。每个选中模型CPU完整加载一次，再逐任务核对数据和原结果；模型或任务失败独立记录，继续处理其它任务。

```bash
# 不读模型/数据、不导入Torch、不提交
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all --check-args
# 实际CPU模型加载、输入与原结果核对，不提交GPU
bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all --preflight-only
```

支持 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`。单模型可用 `--checkpoint` 指向同路线/同最终step的副本；单项支持数据路径覆盖和 `--output-dir`。输出禁止与原参考结果或checkpoint目录重叠。

## 输出与续跑

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_eval_fp32_step12336_v1/
```

其下按 `<model>/<registered_run>/step-12336/<mmau|mmar>/` 保存。每项包含 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema预测、`official_evaluation.txt`、`evaluation_report.json`。提交报告和队列日志在 `code/RSmol/log/samsone_ac_full_avqa_eval/`。

相同命令可续跑，仅补未完成题；已完成1000题时只重评分。逐题fsync，partial尾先备份；完整坏行、身份和进度冲突拒绝，进程锁防并发。模型加载前失败在新输出旁写 `*.failure-*.json`。最终以六份evaluation_report的PASS和官方1000分母为准；SUBMITTED/READY_FOR_GPU只表示提交/预检。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_ac_full_avqa_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验证两个长循环的真实FP32小30层Llama、非恒定已训练gate、eager/SDPA、多个prefix长度和六步增量缓存对原训练完整重算；60/54独立KV、正确物理层次数和gate位置、Parameter与值保持；576宽/9heads/3KVheads/664128参数gate的短序列；三个模型实际生产checkpoint序列化与严格恢复、错误路线/范围/格式/步数/初始化及损坏state拒绝；原生EOS/100token生成；六项合成1000题实际调用原官方scorer、空答/原序/空槽/续跑；实际Bash入口和提交失败隔离。

同时回归原stage1和原始完整eval。旧S2评测测试的历史训练路线已随用户先前任务改名/切换数据，本次不维护这些旧版本。测试复用其独立fixture helper。

小encoder/features/模型tokenizer、合成1000题和最终训练步数元数据明确为fixture；原stage1另覆盖真实音频前端、完整官方tokenizer/词表映射。CPU通过不表示生产checkpoint/CUDA/4090或真实分数已通过。报告在 `audit_reports/samsone_ac_full_avqa_eval_validation.json`；`parent_sources.json`记录已有母本与训练源码摘要，供本地核对未改，不作为训练源码SHA加载门槛。

本次完整本地CPU验收 **47/47通过，0 skip**：新适配18项＋原stage1/完整eval29项；用时约202秒。原训练与既有评测101份基线文件摘要保持。沙箱拒读已有SoundFile后获准沙箱外离线验收，无安装依赖或联网。

交付检查通过：11份Python3.10语法、两个Bash入口及README四块Bash命令、175项同步清单存在且未被Git忽略、新进程六项预览无Torch导入。Bash信号管道受沙箱限制后经批准完成沙箱外离线语法检查。
