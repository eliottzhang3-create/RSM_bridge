# MMAR：Options 只保留指定循环边界更新

一个 **pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node** 作业。沿用同一 Loop step12789，MMAR 原1000题中的同一995有效GT题，与既有原生题面敲除实验完全同ID、原序、类别及5项排除。所有995题都运行，不按Full/Loop正误筛选。

Windows本地仅源代码，经用户GitHub同步到远程Linux；模型、数据、音频、GPU均使用远程已有文件。本实现隔离新增此目录和入口，保留既有训练及分析源码；没有替用户stage/commit/push、安装依赖或提交GPU。

## 七个条件

“保留更新”表示使用模型原来学到的gate张量，**不是把gate设成1**。“关闭”仅在对应循环末尾将Options位置的有效gate设为0。

| 条件 | 保留Options更新的遍次 | Options有效gate置0的边界 |
|---|---|---|
| baseline | 1、2、3 | 无 |
| keep_1 | 1 | G2、G3 |
| keep_2 | 2 | G1、G3 |
| keep_3 | 3 | G1、G2 |
| keep_12 | 1、2 | G3 |
| keep_13 | 1、3 | G2 |
| keep_23 | 2、3 | G1 |

不增加全0条件。主对比为六条件各自减去baseline；同更新次数内比较keep_1/2/3以及keep_12/13/23，区分更新时间和保留次数。

固定模型：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

从原 `models/Samsone/samsone_356m_model_bf16.ckpt` 初始化后，复用原schema2完整strict恢复，含全部LM、projector、训练后shared gate、冻结原值/checksum、embedding/head绑定、step12789/3epochs/cursor[3,0]/recipe检查。不恢复optimizer/scheduler/RNG、不扫描训练库、不重新初始化gate。FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/训练更新。

## 干预精确定义

原生32物理层；前段L1～13，共享核心L14～25三遍，尾部L26～32。三次gate位于逻辑25、37、49之后，gate不额外占逻辑层号。

```text
C_t = Core(H_{t-1})
G_t = sigmoid(W concat(C_t, H_{t-1}) + b)
H_t = G_t * C_t + (1-G_t) * H_{t-1}
```

若该遍Options更新关闭，将 **H_t的Options行复制为该遍入口H_{t-1}的Options行**；所有通道一起复制。没有置零隐藏向量、gate参数或gate logits。其余位置保留当前轨迹下原gate融合的结果。每个条件从干净H0重新运行，后续C_t/G_t沿自身干预轨迹重算，不复用baseline的候选状态或gate。

Options范围逐题由完整原生BPE offsets和字符来源确定，含所有非空原槽的字母、分隔符与正文，排除Question、answer cue、末尾读出位置、SEP及音频；空槽保持原编号但不干预/不计候选softmax。

这是**循环末端的Options更新旁路**。每一遍内部的12层仍然正常计算Options，Answer仍可在该遍内部读取变化后的Options。它不等价于逐层冻结Options，也不等价于仅Answer位置更新。特别是keep_1使H2/H3边界上的Options等于H1，keep_3使H1/H2边界上的Options等于H0；其他位置持续正常更新。

每题公开音频前端只编码一次、前段L1～13只运行一次。每个条件36核心block+三个完整七层尾部=57block；全部七条件共13+7×57=412正式block/题，995题共409940正式block。每个条件在gate后的H1/H2/H3分别对**完整序列**运行真实L26～32、final RMSNorm及head，保存T1/T2/T3最后提示位置34111维FP32 logits。T3是主终点；T1/T2沿用最终训练权重，不是单独训练的浅模型或逐层logit lens。

原序前12题额外对每个条件使用原训练no-cache forward+临时gate输出hook诊断T3，异常时移除hook；只共享只读Parameter，不复制整套GPU模型。数值误差仅记录，不设新allclose容差门槛；top1不同标REVIEW_REQUIRED。shape/finite/状态身份/覆盖错误会失败。

## 题面、评分与统计

只原生Question+原序Options+精确 ` answer: `，沿用小写ASCII规范化；没有额外字母回复指令或第二套提示版本。GT仅用于评分，不喂入模型，不生成答案，也不计算完整选项文本的likelihood。

主准确率为最后提示位置对所有有效非空原槽裸字母token取argmax，命中原GT槽即正确。条件gold概率/NLL在有效候选内部softmax；全词表gold概率/NLL使用完整34111词表；同时保存label mass及稳定log mass，两者满足：

```text
NLL_full = NLL_conditional - log(label_mass)
margin_top1 = max(z_gold) - max(z_valid_wrong)
margin_set  = logsumexp(z_gold) - logsumexp(z_valid_wrong)
```

MMAR本批995题每题一个有效GT。输出选项归一化熵、gold概率、两种NLL、两种margin、label mass、最大候选概率及候选logits/概率/预测。先检查label mass分位数和低于99%/95%的占比，避免把词表泄漏混入候选重排解释。

默认10000次、seed1234按题共同bootstrap，所有条件/出口共享题目抽样权重；95%为点态区间，非同时区间。逐题配对保存修复wrong→correct、损害correct→wrong、两类不变及预测变化。类别Signal43/Perception404/Semantic411/Cultural137，以及baseline正误组，只作描述分组，不筛题。

现有四个条件还构成G1正常前提下G2/G3关闭的2×2：

```text
I_F = F_keep1 - F_keep13 - F_keep12 + F_baseline
```

交互项分别按准确率、NLL等指标解释，正值只代表该指标增大，不统一解释为有益协同。不额外混入上一轮logits模长/方向Shapley实验。

若关闭某边界提高准确率并改善NLL，支持该边界Options更新有害；单凭此不能直接证明“表征坍缩”或确定训练改动。若无改善，也不能排除循环内部的Options变化有影响，因为本干预仅作用于边界。

音频仍为原SoundFile FP32、各声道16k→mono→首30秒/补480000→Whisper50/两SEP。只检查路径存在、非空、根边界，不hash音频内容或全库预解码。

## 同步与提交

本地审阅并通过GitHub同步。本实现未替用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mmar_option_gate/sync_files.txt
git diff --cached --stat
git commit -m "Add MMAR options gate retained-update experiment"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mmar_option_gate_3090.sh mmar
```

可选纯参数预览（无Torch、无数据/权重读取、无提交）：

```bash
bash code/RSmol/run_samsone356m_mmar_option_gate_3090.sh mmar --check-args
```

仅CPU准入，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_mmar_option_gate_3090.sh mmar --preflight-only
```

CPU环境/完整数据和原生题面/strict模型准入成功、释放模型后才vc。节点CPU复核，再启动独立worker，在Torch导入前绑定唯一调度器卡。沿用原镜像/mellow_c8204d8，无torchrun/DDP/自动安装。

默认输出：

```text
outputs/RSmol/samsone356m_mmar_option_gate_retained_updates_fp32_step12789_native_v1/loop/mmar
```

manifest：`data/samsone356m_mmar_option_gate_retained_updates_fp32_step12789_native_v1/mmar/manifest.json`；提交日志：`code/RSmol/log/samsone356m_mmar_option_gate/`；计算进度：输出根`worker.log`。

同一命令可断点续跑，按原序逐题、每题baseline后六条件保存。完整题零新编码/前向；部分完成题重新编码和干净前段一次，只重跑缺失条件。完整坏行/错身份/坏artifact拒绝混用；partial尾部备份再修复；artifact先于raw/progress原子持久化，孤儿文件核身份后重算、记录差异再替换。源码/模型完整值/Parameter及head tie/输入最终复核；config身份JSON往返稳定。

## 结果与回传

完成应有`experiment_report.json`：`status=PASS, rows=995, condition_records=6965, exits=20895`，另看`scientific_status`。READY仅说明数值诊断top1保持，不代表实验假设成立。

完整FP32 logits保存在`worker/logits/0000/baseline.npz`等6965个NPZ，每个3×34111，带题目/条件/输入/实验身份。未压缩约2.65GiB，压缩后视结果而定；不保存全序列隐藏张量。`worker/conditions.jsonl`是逐条件权威记录，`progress.jsonl`可从raw修复。

完成自动分析，或仅CPU重算/重画：

```bash
bash code/RSmol/samsone356m_mmar_option_gate/run.sh analyze mmar
```

CPU分析从完整FP32 artifact重算，无Torch/音频/权重依赖，也不要求远程原路径在本地存在。不同NumPy的FP64归约误差只记录；预测差异标REVIEW_REQUIRED。缺Matplotlib保留数值退出2，不安装。

`analysis_b10000_seed1234/`包含以下7组PNG/SVG：

| 图 | 内容 |
|---|---|
| final_condition_metrics | 七条件T3准确率、gold概率、两种NLL、熵、label mass |
| paired_vs_baseline | 六条件相对baseline的配对变化与95%CI |
| exit_trajectories | 各条件T1～T3准确率/NLL/熵轨迹 |
| gate_effective_updates | 原始gate、有效gate与Options实际边界更新幅度 |
| repairs_harms | 每条件错变对、对变错的题数 |
| late_gate_interaction | G2/G3关闭的2×2交互 |
| category_deltas | 四类MMAR题的T3准确率变化，描述性 |

另有`exit_metrics.csv`（20895出口）、`paired_vs_baseline.csv`（17910配对）、`gate_updates.csv`、`late_interaction.csv`、`category_deltas.csv`、`summary_metrics.csv`及含同更新次数配对/CI/类别和baseline正误组的`summary.json`。CSV概率/准确率单位0～1，图中百分比/百分点已×100，NLL单位nats。

**请回传整个默认输出目录，尤其worker/logits全部NPZ、conditions/progress/worker_report，以及根run_config/input_manifest；不要仅传图。**

## 验证边界

本地离线验证入口：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mmar_option_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

真实小Loop、训练后gate、完整BPE34111头与WAV；七条件三出口对独立原训练forward+原生七层Llama coda；逐值旁路/其他位置原融合/内部仍更新/候选重算/GT盲性/412次block/异常恢复/schema2完整加载。完整995×7编排使用明确合成logits和GPU夹具，但真实NPZ、fsync、fresh worker、中断续跑及CPU分析。真实MMAR1000→995元数据/类别/全部BPE核对，不声称本地音频已解包或生产checkpoint/CUDA/3090显存吞吐已验证。

验证证据位于`audit_reports/samsone356m_mmar_option_gate_*`，旧源文件字节保护；RM仅前插本次交付历史。

最终完整离线CPU **11/11通过，0 skip**，主体443.861秒，验证451.244秒，518份既有文件保持原字节。完整995×7持久化夹具覆盖了非零修复/损害和对应净准确率恒等式；真实MMAR提示长度65～245，无截断。实际Bash入口的`--check-args`另以明确的conda激活夹具通过，未调用vc。7组图经夹具视觉检查，label mass显示0～100%避免近100%时放大浮点差异。验证不是生产模型实验结果，真实显存/吞吐/科学结论待远程运行。
