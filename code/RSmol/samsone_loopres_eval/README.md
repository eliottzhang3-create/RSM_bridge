# Samsone L11～22×3 LoopRes：MMAU／MMAR 完整评测

2026-12-02资源更新：两项均为每项1张3090，入口已改名为 `run_samsone_loopres_eval_3090.sh`。保留8CPU/32G、FP32及原评测协议；本次5/5入口测试通过，不重复运行模型数值测试。下方57/57为此前完整适配验收。当前sync_files为288项，git_add_paths为289项（额外含旧4090入口删除路径）。

独立包 `samsone_loopres_eval/`，固定评测用户指定的 schema3 最终 checkpoint，默认 MMAU1000＋MMAR1000 两项。复制隔离自此前成功的 `samsone_ac_full_avqa_eval`，复用原始 Samsone FP32 生成、输入、官方评分与续跑机制；训练和既有评测代码不修改。

本地 Windows 修改核心代码，经 GitHub 同步；权重、音频和结果在远程 Linux。不自动安装依赖、commit/push 或提交 GPU。

## 固定模型与严格恢复

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261201_162639566531639/formal/checkpoints/model--step-12336.ckpt
```

模型标识 `l11_22x3_loopres`，只有此模型，不扫描 latest。对应合并数据 `ac_full_avqa_merged_v1`、789456行、GBS128、每轮6168步、两轮12336步、cursor=[2,0]，训练全FP32，单学习率组3e-5→3e-6。

实际结构：

```text
L1～10 → [共享 L11～16 / 共享 L17～22] ×3 → LoopRes readout → L23～30 → final norm/head
```

保留30个物理层，54次Transformer调用、六个block、72次子层读取＋一次readout，无concat gate。P为L10输出；每个block从U=None开始，attention/MLP更新累加到U；每次读取P、上一轮两个block、本轮已完成block、当前U（存在时），窗口W=1。第三轮不直接读取第一轮，最终readout精确读取P/B2.1/B2.2/B3.1/B3.2，最多5源。六个block完成于第16/22/28/34/40/46次层调用后。

直接复用训练包原 `LoopResLayer` 和 `LoopResRead`，FP32源轴softmax后混合原始value；保留训练后的逐层逐轮query、static key、共享read norm和readout，共105984个新增参数。没有新增gate或新融合规则，没有重新初始化已恢复参数。

加载顺序：原发布 Samsone134M 完整strict构造冻结参考 → 安装本路线原训练LoopRes结构 → strict覆盖完整训练state。核对schema3、route、step/cursor、FP32、数据格式/geometry/500-token训练合同、完整LoopRes结构/信息源窗口/readout合同与保存合同自身checksum、初始化checkpoint SHA。检查全部tensor keys/shape/dtype/finite、恢复后逐值相同、冻结Whisper/pooler/SEP/embedding与初始化相同、embedding/head三别名数值和Parameter绑定。

完整恢复训练projector、全部decoder、final norm、LoopRes参数。只恢复模型，不创建/恢复optimizer、scheduler或训练RNG，不扫描训练数据；训练源码SHA和dataset seal只记录溯源，不要求当前源码SHA相同。单模型覆盖副本可用 `--model l11_22x3_loopres --checkpoint /absolute/same_route_step12336.ckpt`。

## 缓存和数值准入

原训练decoder禁用cache。评测仅在当前实例替换forward，原子层和read实现、Parameter对象、physical layer_idx、mask/RoPE保持。54次逻辑attention调用分别使用独立KV槽，三轮共享权重但不共享缓存。LoopRes读取按token独立，当前token的源和U在每次forward重新构建；跨token只保留attention KV，不持久化旧源或跨题隐藏状态。

每forward核验54层轨迹、六block完成位置、全部73次读取的完整源集合、一次final norm、54槽等长及正确增长。首题真实音频native prefix执行prefill＋两步增量，对照同权重的未改训练RecurrentDecoder无cache完整重算：logits atol/rtol1e-4且argmax相同才继续。探针遇EOS后继续两步仅验证缓存，不改变正式生成首EOS停止。首题另比较观察／无观察公开Samsone调用的tokens/text/prefix一致性。

## 保持此前完整eval协议

使用原 `samsone_eval.arguments.protocol('float32')`，不采用内部分析的字母likelihood：

- 全参数和前向FP32，batch1、eval、inference_mode、无AMP/TF32、seed1234。
- SoundFile/libsndfile FP32解码，torchaudio逐声道16k → 原生mono → 首30秒或右补零480000 → 原Whisper特征，50audio＋两个学习SEP。
- 原问题和原序选项，原生规范化后精确追加 ` answer: `；题面无EOT，无固定256/PAD17，动态真实prefix/mask。
- 原公开Samsone→AudioLM→HuggingFaceLM→HF generate：greedy、单beam、KV cache、最多100个新tokens、首EOS0停止，原decode/skip_special_tokens/strip。
- 生成原文直接交原官方evaluation.py，不抽取字母、不替换选项正文、不额外清洗CoT。训练含CoT仍保持100-token输出上限。
- MMAU按parquet物理1000行/官方ID/原序选项，ID.wav优先否则原编码bytes；MMAR按metadata原1000序，空槽与编号保持。空回答计完整1000分母，错误停并续跑，不跳题或补抽。
- 官方scorer成功且报告准确率的完整1000分母才PASS，保留官方总分/分项/stdout/stderr。

提交前和GPU节点只读核对此前成功的原始Samsone评测，默认参考根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/
```

根下mmau/mmar各需 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。核对PASS/1000、原协议/初始化checkpoint/metadata/scorer及逐题ID顺序/问题选项/prompt/音频bytes。允许挂载别名变化而内容相同；不要求训练后的projector输出等于原模型。可用 `--reference-root /absolute/original/float32` 覆盖。缺失或不一致明确报错，不跳过或改写旧结果。

## 同步与提交

本地仓库根，由用户审阅后执行；git_add_paths.txt同时列出已删除的旧4090入口，确保同步改名：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_loopres_eval/git_add_paths.txt
git diff --cached --stat
git commit -m "Add Samsone LoopRes final checkpoint evaluation"
git push
```

远程仓库根，分别提交两项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_loopres_eval_3090.sh mmau
bash code/RSmol/run_samsone_loopres_eval_3090.sh mmar
```

也可一次提交两项：

```bash
bash code/RSmol/run_samsone_loopres_eval_3090.sh all
```

每项独立 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、原环境 `mellow_c8204d8`。all模式CPU完整模型预检一次，再逐benchmark核对输入与原结果后提交；单项失败不阻止另一项。两条单项命令各自预检。

```bash
# 只预览两项参数，不读资产、不导入Torch、不提交
bash code/RSmol/run_samsone_loopres_eval_3090.sh all --check-args
# 实际CPU模型、输入、原结果核对，不申请GPU
bash code/RSmol/run_samsone_loopres_eval_3090.sh all --preflight-only
```

支持原 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`。初始化默认原发布 `models/Samsone/samsone_134m_model_bf16.ckpt`；配置/tokenizer默认 `models/SmolLM2`、随stage1的Whisper配置。单项可覆盖数据/scorer路径及output-dir；新输出禁止与原结果或checkpoint目录重叠。

## 输出、恢复与状态

默认输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_loopres_eval_fp32_step12336_v1/
```

其下 `l11_22x3_loopres/formal_20261201_162639566531639/step-12336/{mmau,mmar}/`。保留run_config/input_catalog、raw_generations.jsonl、progress.jsonl、官方schema预测、official_evaluation.txt、evaluation_report.json，首题包含缓存对照。提交报告与队列日志位于 `code/RSmol/log/samsone_loopres_eval/`。

重复相同命令可续跑，仅生成缺失题；1000题完成后只重评分。逐题fsync、partial尾先备份、完整坏行/进度/身份冲突拒绝、进程锁防并发。加载前失败写新输出旁 `*.failure-*.json`，不覆盖旧拥有者。最终以两份evaluation_report的PASS和官方完整1000分母为准；SUBMITTED/READY_FOR_GPU不代表评测完成。

## 本地验证边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_loopres_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验证非零LoopRes参数下eager/SDPA、多长度/padding/多步KV与原训练完整重算、完整源集合及54槽独立、576维9:3 GQA/105984参数短前向、生产schema3序列化strict恢复与错误合同/损坏state拒绝、原生EOS/100token和公开调用对照、两项合成完整1000题调用原官方scorer、空答/原序/空槽/13+987恢复、实际Bash入口与CPU失败零提交。回归原stage1/完整eval及LoopRes独立递推测试。

微型encoder/features/model tokenizer、合成1000题准入及最终步数元数据为明确夹具。原stage1另测真实音频前端/完整官方tokenizer；本地CPU通过不代表生产checkpoint/CUDA/3090或真实分数已通过。报告 `audit_reports/samsone_loopres_eval_validation.json`。`parent_sources.json`记录既有训练/评测源码LF摘要供本地核对保持，不作为训练SHA加载门槛。

本次最终完整CPU验收 **57/57通过，0 skip**：新增适配16项＋原stage1/完整eval29项＋LoopRes独立递推12项，约166秒。首轮仅两项续跑测试共用临时目录导致第二项夹具建目录报错，修正测试路径后完整复验通过；生产代码未因该错误变更，历史保留。

初次适配交付检查通过：11份Python3.10语法、两个Bash入口及README三块Bash命令、287项同步文件存在且未被Git忽略、77份母本/训练源码LF摘要保持、新进程两项预览不导入Torch。沙箱拒读已有torchaudio以及Bash信号管道后，经批准使用沙箱外既有依赖离线检查，无安装依赖或联网。
