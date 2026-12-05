# Samsone356M S2 L14～25×3 concat gate：MMAU/MMAR

隔离新增的 schema2 评测包。Windows 本地维护核心代码，通过 GitHub 同步到远程 Linux；checkpoint、数据、音频和输出仍在服务器。原 `samsone356m_s2_eval` 的 full/Frozen Adapter 四项评测、原356M评测及训练代码保持。

## 固定 checkpoint 与训练版本

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

按讨论将用户路径末尾 `.ckptt` 暂作笔误，默认使用 `.ckpt`。不自动搜索/改名/回退；若远程实际文件确为 `.ckptt`，在任一提交命令追加 `--checkpoint /完整实际路径/model--step-12789.ckptt` 即可。

仅注册 `l14_25x3_concat_gate`。原封存 S2 StrongAC直接答案＋AVQA、272824条、GBS64、3epochs、每轮4263 updates，完成step12789/游标`[3,0]`。schema2；原356M初始化为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。

32个物理decoder层、960维、15:5 GQA，执行 `L1～13 → [L14～25 → gate] ×3 → L26～32 → final norm/head`，56次block。共享Linear(1920,960) gate共1,844,160参数，三遍均使用，包括第一遍；第25/37/49次block后做 `g=sigmoid(W·cat(candidate,previous)+b)`、`g*candidate+(1-g)*previous`，previous是本轮完整12层块的输入。gate作用于全部当前序列位置。训练projector、全部32层decoder、final norm和gate，冻结Whisper/pooler、SEP、embedding/绑定head。

## 保持可比的评测协议

协议直接复用 `samsone356m_eval.arguments.protocol`，与此前356M及S2评测完全相同：

- 参数/前向FP32、batch1、eval/inference_mode、无AMP/TF32，seed1234；projector dropout在eval关闭。
- 原SoundFile float32解码，各声道先16k重采样、再mono，首30s/右补480000，原Whisper特征、50audio token和两learned SEP。
- 原题与选项顺序、原生小写ASCII归一化，末尾精确 ` answer: `；题后无EOT、无固定256补齐。
- 原公开 `Samsone356M.__call__`、HF greedy generate，单beam、KV cache、最多100新token、EOS0、原decode/strip。生成原文直接送原官方scorer，无字母likelihood或标签抽取/重写。
- MMAU1000按Parquet物理序、官方ID、ID.wav优先否则原编码bytes；MMAR1000按metadata原序并保留空选项编号。空答仍计1000分母，坏题停止后补缺，不跳题/替换。

继续读取成功原生评测的 `run_config.json/input_catalog.json/evaluation_report.json`，逐题核对原题、选项、ID、prompt、音频内容、metadata及scorer摘要。默认参考为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，和此前356M/S2入口一致；允许用 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32` 指定已完成的原356M结果。两种参考均要求原FP32生成协议及完整1000题官方评分PASS，不绕过缺失/失败参考。模型权重和模型prefix可以不同。

## 模型恢复与56槽缓存

原356M离线构造器严格加载初始完整checkpoint并转FP32，安装原训练包 `samsone356m_s2_l14_25x3_concat_gate.recurrent`，再恢复训练权重，最后启用评测cache。原gate值完整加载；不会在已恢复权重后重装或重置gate，不复制物理层/Parameter，不改物理 `layer_idx`。

验证schema2、固定route/完整训练recipe/geometry/step/cursor/FP32、保存合同自身checksum及原初始化SHA，全部模型state键/shape/dtype/finite、冻结参数逐值/冻结checksum、embedding/head别名及加载后逐值一致。历史训练源码SHA只记溯源，不以当前源码SHA拒绝checkpoint；不恢复optimizer/scheduler/RNG，不扫描训练数据集。

每次逻辑block执行有独立KV槽，共56个；共享物理层的三遍参数仍同一份。prefill及后续新增文本均保留三次gate和一次final norm；旧audio/SEP正常保存在各轮cache，不重新编码或重复追加。正常每题音频只编码一次，没有Frozen Adapter的Whisper记忆/LoRA/音频回注。

首题必须通过：prefill＋两步增量对原训练decoder无cache完整重算的FP32 logits比较（atol/rtol均1e-4、top1相同）；有无只读观察hook的完整生成IDs/原文/prefix/文本tokens一致。正式每步核对56层、三次gate位置、一次norm、56槽等长与有限FP32 logits；所有hook用后移除，异常也清理。初始probe在EOS后仍可受控续两步，不写入正式回答。

## 同步与提交

本地审阅后自行commit/push，无自动暂存/提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_concat_gate_eval/sync_files.txt
git diff --cached --stat
```

远程RSLAM根，分别提交两项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh mmar
```

也可一次提交两项（与上面二选一）：

```bash
bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh all
```

每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，原 `mellow_c8204d8` / Transformers4.54.1。两项同时排队申请两张卡；可逐项复用一张。一次all的CPU模型准入只做一次，再分别提交两项。

```bash
bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh all --preflight-only
```

`--check-args`仅参数/vc命令预览，不导入Torch/读权重和数据；`--preflight-only`检查CPU模型、环境、完整数据及参考，不提交GPU。`READY_FOR_GPU`只指准入、`SUBMITTED`只指入队。

## 结果与续跑

独立输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_concat_gate_eval_fp32_step12789_v1/`，下分 `l14_25x3_concat_gate/formal_20261204_162009193873395/step-12789/{mmau,mmar}/`。可`--output-root`改总根；单项可`--output-dir`。日志/提交报告在 `code/RSmol/log/samsone356m_s2_concat_gate_eval/`。

保留 `run_config.json/input_catalog.json/raw_generations.jsonl/progress.jsonl/evaluation_report.json/official_evaluation.txt`；MMAU预测为 `predictions_fixed_order.json`，MMAR为 `predictions_official.json`。逐题fsync/输出锁/checksum/身份冲突拒绝/partial尾备份机制复用原实现。中断后重跑同一命令补缺；完整1000后仍做模型和输入准入，复用生成记录仅重新官方评分。

完成标准为 `evaluation_report.json: status=PASS`、`rows_completed=1000`、`official_evaluation.status=PASS`及`reported_rows=1000`。

## 本地验证范围

离线验证入口 `tests/validate_samsone356m_s2_concat_gate_eval.py`，报告 `audit_reports/samsone356m_s2_concat_gate_eval_validation.json`。覆盖真实小32层/56槽/nonconstant gate的eager/SDPA完整重算对照、首轮与三轮gate边界、原公开生成及EOS100、完整官方tokenizer、生产960维meta参数和实际960维gate运算、真实schema2序列化与错误拒绝、两项各1000合成输入跑原官方scorer/空答分母、13＋987续跑、真实Bash命令参数链及无Torch/无资产预览。初始模型准入、音频encoder/features、封存检查及vc为明确夹具；远程真实checkpoint/CUDA/3090显存吞吐与评测分数需生产执行后确认。

最终完整回归 **59/59通过、0skip**（约148秒），包含原43项及新增16项，初轮16项通过记录保留在validation_runs。本地Python3.13/Torch2.15CPU/Transformers4.54.1；torchaudio扩展ABI适配仅存在于测试进程，不进入生产实现。
