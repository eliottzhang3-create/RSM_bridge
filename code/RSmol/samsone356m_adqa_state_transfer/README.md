# ADQA：Loop 三遍状态替换到微调 Full32

一个作业，**4×3090 / 32 CPU / 128G / 1 node**。每卡一份 Full 和 Loop；按原始题序 `row_index % 4` 分题，不使用训练 DDP。每题在同一张卡完成两个干净基线及所需的全部替换。只用原生题面和精确 ` answer: `，不添加额外指令。

## 固定模型与题目

受体为微调后的 Full32：

```
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt
```

供体为训练后的 concat-gate Loop56：

```
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

从原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 初始化，调用原 schema1/schema2 strict 恢复，完整恢复 LM、各自 projector、Loop 学得 gate，验证冻结参数与 embedding/head 绑定。FP32/eval/inference_mode，关闭 AMP/TF32；无训练、生成、teacher forcing、KV cache、优化器/RNG 恢复。

完整 `data/ADQA/eval.jsonl` 的 3000 题重算 Full 和 Loop 干净基线。**评分仅取最后提示位置预测的下一个选项字母**，在原始非空选项字母中 softmax/argmax；不是完整选项文本 likelihood，也不是官方自由生成分数。保持原槽编号和原选项顺序；重复正确选项使用 gold slot 集合，概率相加，预测任一 gold slot 均正确。

只纳入本次 Full 首字母读出正确的全部题目，统一分析，不按 Loop 对错拆分。已有结果是 990 题，代码记录实际数量并报告是否等于 990；不硬凑数量，不根据替换结果重新选题。若不是 990，先核查 `baseline_all3000.jsonl`、模型身份及题面后再解释曲线。

两模型分别通过原公开前端编码同一题音频，不能复用另一模型的训练 projector 输出；文本 token 和位置必须完全对应。音频按原 16k/mono/首30秒或补480000/Whisper50/两SEP规则。只做必要的完整相对路径、存在、非空、目录边界校验；不做音频内容哈希或全库预解码。

## 恰好 108 个替换条件

物理层 `k=14..25`，供体遍次 `t=1,2,3`，位置 `audio/options/readout`：`12×3×3=108`。按 pass1 的36个、pass2的36个、pass3的36个执行。若入选990题，共106920个替换续跑；另外有全3000题的两个干净基线和每卡首题数值对照。

| 项目 | 精确定义 |
|---|---|
| 供体状态 | 对应 Transformer block 的 attention + MLP 残差均完成后的输出，未经 final norm |
| Loop 对应逻辑层 | pass1=k；pass2=k+12；pass3=k+24 |
| k=25 | 取 C1/C2/C3，位于逻辑25/37/49后的 gate **之前**；不是融合后的 H1/H2/H3 |
| audio | 位置1～50，不含位置0和51的SEP |
| options | 所有非空原槽的标签、分隔符、选项正文的完整BPE位置；不含问题或 answer cue |
| readout | 最后一个提示 token，即 `answer: ` 后用于预测首个字母的位置；不输入答案字母或GT文本 |
| 受体位置 | 同题、同一物理层、同一位置，始终是干净 Full32 状态 |
| 剩余计算 | 覆盖指定行后，用 Full 的 k+1..32 层、原 final RMSNorm、真实 lm_head 完成最后位置读出 |

Full 干净前向保存各层全序列状态；每次复制对应层状态，只覆盖指定行，其他行逐值保留 Full 原值。后续仍跑完整序列，保留原始全局位置、RoPE、因果注意力。不同条件互不累积。供体始终是干净 Loop，其三次 gate 按训练方式自然运行。不做归一化、尺度匹配、插值或学习对齐。

**pass1 替换是跨模型兼容性对照**；不是未替换 Full 基线，也不能预期与 Full 相同。主要看同题/同层/同区域的 pass2−pass1、pass3−pass1；另报告各条件相对干净 Full 的损伤。仅凭跨模型替换后下降，不能断言供体信息质量差。

## 提交、续跑和单独分析

Windows 本地审阅并将新文件通过 GitHub 同步后，在远程仓库根目录执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_adqa_state_transfer_4gpu_3090.sh adqa
```

一次提交一个四卡作业。原镜像和 `mellow_c8204d8` 环境不变，不安装依赖。提交前完成 CPU 功能环境检查、完整题面分词/区域检查、两个模型依次 strict 恢复并释放；计算节点重新 CPU 准入，再启动4个独立进程，每个进程在导入 Torch 前绑定调度器分配的卡。GPU worker 再验完整身份；JSON 往返统一整数配置键，保留全部配置字段。

纯参数预览，不读权重/数据/导入模型库或提交：

```bash
bash code/RSmol/run_samsone356m_adqa_state_transfer_4gpu_3090.sh adqa --check-args
```

只做 CPU 准入，不提交：

```bash
bash code/RSmol/run_samsone356m_adqa_state_transfer_4gpu_3090.sh adqa --preflight-only
```

默认输出：

```
outputs/RSmol/samsone356m_adqa_loop_state_transfer_fp32_step12789_v1/adqa
```

默认输入清单：`data/samsone356m_adqa_loop_state_transfer_fp32_step12789_v1/adqa/manifest.json`。日志：`code/RSmol/log/samsone356m_adqa_state_transfer/`。

同一命令可续跑。每个 rank 的 `samples.jsonl` 先保存每题干净 Full/Loop 基线及冻结的入选标记，入选题紧随108个替换结果。每条 raw 和 progress 都 fsync、checksum；不完整尾行先备份再截断，完整坏行或身份变化拒绝混跑。已完成题目不再编码/前向；中断题重算干净锚点并核对冻结基线，只补缺失条件。最后要求四个不同 GPU UUID、完整3000题不重不漏、每个入选题完整108条件、模型值和参数对象不变。完成后自动 CPU 分析。

只重画（不加载模型或音频，不导入 Torch）：

```bash
bash code/RSmol/samsone356m_adqa_state_transfer/run.sh analyze adqa
```

复制回本地后可用 `--output-dir` 指向完整输出根目录重画。分析不依赖输入清单中的远程源路径仍存在。缺 Matplotlib 时保留全部数值并退出2，不自动安装。

## 输出与读图

完成标志：`experiment_report.json` 为 `PASS`，包含 `rows=3000, conditions=108, selected=N, patches=108*N`；`scientific_status=READY` 表示数值对照 top1 一致，`REVIEW_REQUIRED` 需查看各 rank 的 `controls.json`。数值误差本身只记录，无人为容差阈值或强制相等门槛；shape、finite、权重、身份和覆盖错误则终止。

`analysis_b10000_seed1234/`：

- `transfer_audio/options/readout.png/svg`：三遍替换后的条件准确率、正确字母概率；虚线为同批题的干净 Full。阴影为逐题 bootstrap 点态95%CI。
- `paired_vs_pass1.png/svg`：三个位置区域的 pass2−pass1、pass3−pass1，准确率差和正确概率差均用百分点，正值表示后续遍次更好。
- `condition_metrics.csv`：108条件的保留/破坏题数、准确率、gold集合概率、gold margin、稳定gold NLL、归一化选项熵、label mass及CI和相对Full差值；状态norm/相对替换幅度/cosine为诊断。
- `paired_vs_pass1.csv`：72个配对比较，逐题改善/恶化数和上述指标的差值及CI。
- `selection.jsonl`、`baseline_all3000.jsonl`：冻结入选列表及两个模型的基线读出。
- `paired_question_metrics.npz`：全部入选题的逐条件指标矩阵及pass2/3−pass1配对矩阵；行ID、条件名、指标名齐全。
- `summary.json`：真实入选数量、全题基线计数、资源身份、统计定义和科学解释限制。

bootstrap 默认10000次/seed1234，所有条件共用按题抽样，区间是**点态**，不宣称108条件同时置信或多重比较校正。Full入选后的干净准确率必然100%，图上的条件准确率不可称全ADQA准确率。错误Loop标签被替换后采纳的数量仅为合并cohort诊断，不另拆两个主分析组。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_state_transfer.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

使用已有离线CPU依赖。真实小模型的32/56层、完整BPE和34111头、WAV、原schema1/2序列化恢复、全部108条件的独立原生Full挂钩参考和逐条件断点续跑均实际执行。完整3000/990编排的模型输出/GPU身份及vc提交使用显式夹具；首13条验证真实fsync，其余大cohort用明确的快速append测试夹具，不改变生产持久化代码。生产checkpoint/CUDA/3090的显存、吞吐和结果仍需远程运行确认。

旧实现不修改；`sync_files.txt` 列出新实现及实际依赖。`audit_reports/samsone356m_adqa_state_transfer_*` 保存来源保护、验证和交付记录。不会自动 stage/commit/push 或提交远程作业。
