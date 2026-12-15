# 两遍 Option Orthograd 的1000步选项范数诊断

独立复制 `samsone356m_s2_twopass_option_orthograd`，新增本包和 `run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh`。前三组范数诊断、原Orthograd训练和评测及共享依赖不修改，不需要重跑原三组。Windows本地维护代码，经GitHub同步到Linux；生产权重、封存S2、原音频与GPU均在服务器。

## 初始化和训练

精确使用：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/formal_20261214_132552594086383/formal/checkpoints/model--step-12789.ckpt
```

首先按母本完整strict构造原发布Samsone356M（发布SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`），再安装原L14–25两遍concat gate，严格校验来源schema104、原route/完整recipe、原三epoch完成游标 `[3,0]`、12789步、全部模型张量、冻结值和绑定head别名、原optimizer/RNG载荷。只恢复模型，完整恢复已学得projector、LM32、FinalNorm和gate，不重置gate；新建AdamW，不恢复原optimizer/scheduler/RNG。

源checkpoint始终使用上述固定完整输入路径；内容身份严格比较完整文件大小和SHA256。不同节点resolve后的物理挂载路径不参与内容比较；文件内容变化仍拒绝并打印expected/actual。此规则覆盖CPU初始化、GPU节点准入、模型恢复和最终复核，沿用此前修复。

正式执行局部step1～1000，不保存训练checkpoint。8×3090、64CPU、256G、1node，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`/Transformers4.54.1；FP32、micro2×GA4×8=GBS64、seed1234、原封存S2和epoch0顺序。冻结音频encoder、SEP、绑定embedding/head，训练projector、LM32/各Norm/FinalNorm、共享gate；projector dropout.5。无AMP/TF32/GradScaler/梯度裁剪/activation checkpointing/KV cache。

保持原三epoch学习率日程，从局部0重新运行前1000步；不压缩成1000步cosine。N272824时12789步日程、warmup640；gate min2e-6/max4e-5、其他min1e-6/max1e-5，原AdamW beta(.9,.999)/eps1e-8/WD.01和参数分组保持。与前三组主参数学习率和训练批次一致。

## 两遍架构及原loss

```text
L1–13 → [共享L14–25 → 共享concat gate] ×2
各遍gate后状态 → 完整共享L26–32 → FinalNorm/head，分别得到T1/T2
```

训练51次block、两个gate及两个出口，Coda不回流后续Core。原有两个出口本来就参与训练；诊断直接复用两个出口的原始首字母logits，不增加额外forward或监督。

首字母有效选项去均值得x，r=||x||₂；当r>1e-4时，使用 `r.detach() * (x / r.clamp(min=1e-6))`，其他情况保持x。前向等于原始logits（FP32舍入范围），反向去掉中心化选项径向梯度，切向1倍；选项均值/其梯度和非选项直接梯度保持。不是固定半径LogitNorm，没有R/tau或附加惩罚。原 `loss.py` 保持字节一致。

```text
letter_loss = 全局真实样本上的 (0.20 CE_T1 + 0.80 CE_T2) 均值
text_loss = T2首字母后分隔符/正文/EOS原始CE总和 / max(全局剩余token数,1)
loss = letter_loss + 1.0 * text_loss
```

首字母在完整34111词表上做gold集合CE，支持原等价答案集合，正文首字母不重复计入。两个分母覆盖整个update的所有rank/GA真实样本，world/N与world/U抵消DDP平均，无额外除GA；optimizer_update保持母本算术。前向恒等的正交反向并不保证原始范数或T2/T1不增长，正文监督、共享上游参数和AdamW仍可改变输出尺度。

## 日志内容

在step25、50……1000统计当前更新所有GPU/GA实际样本，通常64条，40条JSON打印并保存 `formal/metrics.jsonl`。数据来自该次更新前的训练前向，不是最近25步平均。每条附当前有序训练行的 `current_batch_sha256`，可与前三组逐步匹配。没有固定probe或额外测试集，没有T3。

以下位于每条 `option_diagnostic`，只读取原生 ` answer: ` 末尾已有空格、预测首个答案字母的位置的有效选项token logits：

| 字段 | 含义 |
|---|---|
| `raw_metrics_by_exit.T1/T2.option_logit_l2_mean` | 有效选项原始logits向量L2均值 |
| `option_centered_norm_mean` | 有效选项去均值L2均值，主要范数指标 |
| `option_accuracy` | 原始选项argmax是否在gold集合 |
| `option_max_probability_mean` | 有效选项子集softmax的最大概率均值 |
| `small_centered_norm_fraction` | 去均值范数≤1e-4的比例 |
| `raw_norm_ratio_mean.T2/T1` | 逐样本范数比后求有效均值，另记有效分母数量 |
| `transitions.T1->T2` | 错→对/对→错/净纠错/预测不变比例 |
| `unchanged_wrong_samples`、`unchanged_wrong_confidence_delta_mean` | 选项不变且两端错误的数量及概率后减前，空组null |

同时保留母本总loss、letter_loss、两个首字母CE、text_loss、实际样本/token数、原均值/LabelMass、LR/梯度及性能字段。共同范数、概率和纠错全部基于原始logits，在诊断统计中不应用loss变换。低范数排除和错误子集均按实际数量聚合。

精确1000步、40个间隔记录、训练覆盖和冻结值复核后 `training_report.json` 为 `PASS`，`optimizer_steps=1000`、`diagnostic_records=40`、`checkpoint_saved=false`。执行预算完成不等于新三epoch覆盖完成。无checkpoint续跑，中断后该组从头重跑。后台原字节复制可在预算结束时停止，检查错误后按本作业owner token清理，不等待全库复制完成。

## 同步与正式提交

本地仓库根审阅：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_twopass_option_orthograd_diagnostic/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated two-pass Orthograd option norm diagnostic"
git push
```

服务器仓库根正式提交一个8卡作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh
```

没有target参数，不使用旧三组入口的all。可选 `--check-args` 纯预览，或 `--preflight-only` 仅CPU完整模型/来源/数据准入。正常准入成功才一次vc提交；失败零提交。无需预先运行smoke。支持data/released-checkpoint/text/Whisper/output/index-cache/worker覆盖，源训练checkpoint固定；不接受resume/smoke/save开关。

输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_twopass_option_orthograd_diagnostic_from12789_1000updates_fp32_v1/
    <提交时间>/formal/
```

`--output-dir DIR` 使用 `DIR/formal`。提交日志与admission在 `code/RSmol/log/samsone356m_s2_twopass_option_orthograd_diagnostic/`。不要复用旧admission配置。

## 与已有三组比较

四组比较器完全独立，不修改原三组模块或其源码身份。只读各组已完成的报告与日志，核同一数据seal/训练几何/主参数LR/全rank训练覆盖和40个当前批次hash。兼容母本LR公式约1e-21量级的浮点舍入差异，错误批次或不完整日志仍拒绝。默认stdout输出每组的全部/前10点/后10点/四阶段汇总；加 `--csv` 输出40×4条展开记录。

远程根目录激活原环境后，替换ORTHOGRAD_RUN为本次实际输出目录：

```bash
export PYTHONPATH="$PWD/code/RSmol${PYTHONPATH:+:$PYTHONPATH}"
PREVIOUS_ROOT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_option_norm_diagnostic_from12789_1000updates_fp32_v1/20261213_211741626042360
ORTHOGRAD_RUN=/absolute/path/to/new/orthograd_submission_time
python -B -m samsone356m_s2_twopass_option_orthograd_diagnostic.compare \
  --previous-root "$PREVIOUS_ROOT" --loop-orthograd "$ORTHOGRAD_RUN"
```

也可显式传 `--full32`、`--loop-ce`、`--loop-logitnorm` 三个实际目录，不依赖共同父目录。最终出口对齐为单遍T1、普通循环T3、LogitNorm T3、Orthograd T2；循环过程共同比较T1→T2。错误不变子集的置信度增量按该子集样本数加权，不平均各批次均值。

看Orthograd是否在范数比减弱的同时保持/提高净纠错，以及范数随训练变化和错误答案增信。比值接近1不足以证明行为改善。四组的循环次数、中间监督权重和原训练checkpoint不同，不是正交梯度单因素因果实验；各自loss只看自身趋势，当前训练批次的准确率不是独立评测分数。

## 本地验收范围

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_twopass_orthograd_diagnostic.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

报告为 `audit_reports/samsone356m_twopass_orthograd_diagnostic_validation.json`。核验母本loss/循环/数据/初始化核心字节保持和原更新算术、真实小32层native LM/完整34111头/BPE/eager与SDPA双出口及完整尾部、首字母因果性、母本/监测开关的loss/全部梯度/RNG一致、正交反向解析参考、schema104模型完整恢复和错误来源拒绝、新AdamW空状态/原日程、挂载别名和文件内容变化；两真实OS进程Gloo运行生产trainer1000步、40日志、尾5样本/空微批、实际model_bundle=None准入及最终复核、零checkpoint。四组比较器用显式合成已完成日志验证，不构造虚假生产模型分数。

1000步控制流使用小参数夹具，音频/features、生产checkpoint准入边界、环境和作业接口有明确夹具；Windows torchaudio ABI适配仅测试。未安装联网、未读取服务器生产权重或训练库、未实际提交GPU，不代表CUDA/NCCL/3090显存吞吐或最终实验结论已验证。
