# 三组已训练 Samsone356M 的选项范数诊断

本地 Windows 只维护代码；经 GitHub 同步到 Linux。生产权重、封存 S2、音频和 GPU 均在服务器。本实现不修改原三条训练路线，也不覆盖其输出。

## 固定实验

| target | 隔离训练包 | 初始化来源 |
|---|---|---|
| `full32` | `samsone356m_s2_full_option_norm_diagnostic` | full_projector_lm，formal_20261203_171653358432114，step12789 |
| `loop_ce` | `samsone356m_s2_loop_ce_option_norm_diagnostic` | l14_25x3_concat_gate，formal_20261204_162009193873395，step12789 |
| `loop_logitnorm` | `samsone356m_s2_loop_logitnorm_option_norm_diagnostic` | multipass_option_logitnorm，formal_20261212_151349137648162，step12789 |

完整绝对路径固定在 `protocol.py`。三个来源均为用户指定的 `model--step-12789.ckpt`，不搜索 latest。源 schema 分别为 1、2、101。先用原发布 Samsone356M 严格构造对应模型，按原 checkpoint 合同校验完整来源，再恢复全部模型权重，包括 projector、32 层 LM、FinalNorm 和循环组已学得 gate。源文件 SHA 与准入绑定，拒绝错误 route/schema/recipe/完成游标、损坏张量、冻结值或绑定 head 不一致。原 optimizer/RNG 载荷只用于校验来源，不恢复到新训练。

源文件身份使用指定输入路径＋完整文件大小/SHA256，CPU/GPU 节点解析出的挂载路径不参与内容比较。例如同一输入在一个节点 resolve 到 `/mnt/cloudstorfs/...`、另一个节点 resolve 到 `/hpc_stor03/...` 时，内容相同即可通过。输入仍必须是 protocol 中的完整指定路径，文件内容改变仍拒绝并输出 expected/actual 明细。此规则同时用于节点准入和完整模型恢复，避免只修复第一次校验、随后再次失败。

每组独立 **1000 个 optimizer update**，局部 step 从 1 开始，新建 AdamW、随机状态和学习率游标。8×3090、64 CPU、256G、1 node；原镜像、`mellow_c8204d8`、Transformers4.54.1、FP32、micro2×GA4×8=GBS64、seed1234。冻结音频编码器、SEP、绑定 embedding/head，训练 projector、LM32、FinalNorm，循环组另训练原共享 gate。无 AMP/TF32/GradScaler/梯度裁剪/gradient checkpointing/KV cache。

三组保留各自母本的完整 loss 与优化器更新算术：单遍和普通循环为原生完整答案/EOS CE，普通循环只监督最终 T3；LogitNorm 保留 R3.5195、三出口首字母权重 .07/.29/.64、T3 后续文本 CE 及独立全局分母。归一化前的 raw logits 用于三组共同诊断，监测不向 loss 增加任何项。

重新从原三 epoch 学习率日程的局部起点运行前1000步，不把日程压缩到1000。若 S2 仍为272824条，原日程12789步、warmup640。常规组 LR 1e-6→1e-5，循环 gate 2e-6→4e-5。三组共用封存 S2、同一 seed 和当前批次顺序。没有固定探针或额外验证集。

## 日志定义

只在 step25、50……1000聚合当前更新所有 rank/GA 的实际样本，打印并写入 `formal/metrics.jsonl`，共40条。通常每条64样本，空 rank/补位样本不计数。时间口径为该次 optimizer 更新前的训练前向。`current_batch_sha256` 绑定该步完整有序训练行，供三组匹配。

统一指标位于每条日志的 `option_diagnostic` 内。所有选项指标在原生 ` answer: ` 末尾已有空格、预测第一个答案字母的位置读取。对有效候选字母 token 的 logits 组成向量 a，使用有效槽位及原始等价 gold 集合；答案正文、EOS 和题面其他位置不进入这些指标。

| 字段 | 定义 |
|---|---|
| `raw_metrics_by_exit.T*.option_logit_l2_mean` | 有效选项原始 logits 向量的 L2 范数均值 |
| `raw_metrics_by_exit.T*.option_centered_norm_mean` | r=\|a-mean(a)\|₂ 的样本均值；主要比较指标 |
| `raw_metrics_by_exit.T*.option_accuracy` | 有效选项 argmax 是否属于 gold 集合 |
| `raw_metrics_by_exit.T*.option_max_probability_mean` | 原始有效选项 softmax 的最大概率均值 |
| `raw_metrics_by_exit.T*.small_centered_norm_fraction` | r≤1e-4 的样本比例 |
| `raw_norm_ratio_mean.T2/T1`、`T3/T2` | 逐样本 r后/r前，再求有效样本均值；排除前一范数≤1e-4，另记有效数量 |
| `transitions.T1->T2`、`T2->T3`、`T1->T3` | 错→对、对→错、净纠错、预测不变比例 |
| `unchanged_wrong_samples`、`unchanged_wrong_confidence_delta_mean` | 选项不变且始终错误的样本数，以及后减前的最大选项概率；空组为 null |

单遍只有 T1。两循环组各有 T1/T2/T3。普通循环仅打印步增加14次尾部 block 的无梯度读出：同一训练输入与实际 post-gate H1/H2 各通过共享 L26～32、FinalNorm/head；T3 使用原训练输出。无额外音频/projector 前向，早出口不回流后续循环。观测保存恢复 RNG，并在异常时移除 hooks。LogitNorm 本来就有三出口，直接复用归一化前 logits，绝不把固定半径后的范数当作 raw 范数。

不保存任何训练 checkpoint；中断后需要重跑该组。只保留作业日志、40条指标、配置/来源审计及完成报告。正式完成要求 `training_report.json` 中 `status=PASS`、`optimizer_steps=1000`、`diagnostic_records=40`、`checkpoint_saved=false`。后台原音频按原实现复制，1000步结束后停止未完成复制，再按本作业 ownership token 清理；无需等待全库复制完毕。

## 同步与提交

本地仓库根审阅并同步：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_option_norm_diagnostic/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated three-model option norm diagnostic training"
git push
```

远程仓库根提交三个独立作业，每个8卡；若同时运行共24卡：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh all
```

也可分别提交，和 all 二选一：

```bash
bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh full32
bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh loop_ce
bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh loop_logitnorm
```

`--check-args` 纯预览，无 ML/资产访问、无 GPU 提交；`--preflight-only` 完成 CPU 模型/来源/封存数据准入后退出；正常每项准入成功才提交一次 vc。`all` 中一组失败不会阻止其他组准入提交，整体返回非零，失败组可单独重提。支持原 data/config/worker 覆盖；初始化来源、1000预算、25间隔、8卡配方固定，无 resume/smoke/save 开关。

若旧版本在 `GPU-node admission` 报 `source checkpoint changed after admission`：更新代码后重新运行同一提交入口，让它生成新的 CPU admission 和输出时间戳。不要复用旧 admission JSON，不必删除原 checkpoint 或旧失败输出。旧异常未包含字段差异，因此不能仅据此断言远程文件确实改变。

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_option_norm_diagnostic_from12789_1000updates_fp32_v1/
    <提交时间>/{full32,loop_ce,loop_logitnorm}/formal/
```

`--output-dir BASE` 会使用 `BASE/<target>/formal`。提交日志在 `code/RSmol/log/samsone356m_option_norm_diagnostic/`。

## 对比

在远程 RSLAM 根激活原环境后，用三组实际输出目录读取日志；同一 all 提交可使用同一个 RUN_ROOT：

```bash
export PYTHONPATH="$PWD/code/RSmol${PYTHONPATH:+:$PYTHONPATH}"
RUN_ROOT=/absolute/path/to/the/submission_time
python -B -m samsone356m_option_norm_diagnostic.compare \
  --full32 "$RUN_ROOT/full32" --loop-ce "$RUN_ROOT/loop_ce" \
  --loop-logitnorm "$RUN_ROOT/loop_logitnorm"
```

末尾加 `--csv` 可把全部40×3条展开到 stdout，按需重定向保存。比较器要求三组均完成、同一数据/训练几何和每步相同样本 hash，拒绝缺失/重复间隔或错批次。默认打印各出口在已采样更新上的样本加权均值与最后一步完整指标。

看范数增长及循环比值，再结合净纠错和错误不变样本的增信幅度。比值变大但净纠错接近零、错误答案持续增信，支持“主要放大当前选择”的解释；净纠错为正说明也在改善选择。三个来源已经分别训练，且 LogitNorm 同时改变中间监督和 loss 权重，不能把组间差异单独归因于归一化。原始 loss 只看各自趋势，不直接比较绝对值。当前批次不同时间点会波动，必要时对三组使用相同平滑窗口。

## 离线核验边界

验收入口：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_option_norm_diagnostic.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

报告在 `audit_reports/samsone356m_option_norm_diagnostic_validation.json`。包含真实小尺寸32层 native LM、完整34111头/BPE、eager/SDPA、监测开关的 loss/全部梯度/RNG 一致、真实尾部和未来答案因果性、完整源 payload 严格恢复，以及两个真实 Gloo 进程运行三个生产训练器各1000步/40条/尾批空微批/零checkpoint/比较器。1000步控制流测试使用明确的小参数训练夹具；不是生产模型1000步训练。音频/features/生产checkpoint和作业接口均有明确夹具，Windows torchaudio ABI 适配只用于测试。未访问服务器生产权重或训练库，未实跑 CUDA/NCCL/3090/vc，不声称实际显存、吞吐或诊断结论已经验证。

跨节点身份回归覆盖：三组真实源 payload 完整恢复在两种模拟 resolved 路径下审计相同；实际文件同路径等长内容变化或大小变化仍失败，报错含 expected/actual；两个 Gloo 进程的1000步控制流使用实际 `model_bundle=None` 准入分支，核验新 admission JSON→节点准入→模型构建审计比较→最终复核。生产权重与挂载路径在这些控制流测试中是明确的接口夹具。
