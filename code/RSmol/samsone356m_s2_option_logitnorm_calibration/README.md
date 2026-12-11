# Samsone356M：Option-Subspace LogitNorm 第一阶段标定

仅实现第一阶段：从**原发布 Samsone356M**初始化三遍循环，在原封存 S2 **训练集均匀随机抽取1000条**，输出首选项字母 logits 与半径/温度报告。不会选择 R/tau，不会创建 optimizer 或启动微调。第二阶段须等用户根据真实报告确定 R/tau 后单独实现。

Windows 本地维护代码 → 用户经 GitHub 同步 → 远程 Linux 持有权重、数据、音频并通过 vc 作业执行。此目录复制隔离原 `samsone356m_s2_l14_25x3_concat_gate` 初始化、循环、原生文本处理和完整360M配置/BPE；原包及已有实验不修改。

## 固定初始化和采样

默认源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

完整 strict 加载原 Whisper/projector/LM/SEP 后逐值转 FP32，保留32物理层、960维、MLP2560、15:5GQA、34111绑定embedding/head。然后安装共享 `Linear(1920,960)` gate，W=0、bias=-2；不从 step12789 或其他项目训练 checkpoint 开始。加载器额外拒绝带 route/contract/schema_version/optimizer_inventory 等项目训练标记的 checkpoint；每次启动核对新gate全部值。

默认训练数据：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

先验证原S2 seal、metadata、sample_key原录音映射和文件stat，不重新构建/过滤原数据，不读音频内容或计算音频内容hash。`random.Random(1234).sample(range(N),1000)` 无放回抽样，按抽取顺序编号，封存原训练行号、ID、sample_key和来源计数。不会按正误/模长/概率筛题；失败不换题。原训练集不足1000则失败，不缩小样本。

当前原S2 contract要求四个非空选项，metadata自带 choices、gold_option_index、gold_choice、gold_letter。完整原生tokenizer验证原答案首token就是裸gold字母，保存全部原答案和EOS token作边界审计；同原文、仅大小写/空白等价的gold正文槽位合并为gold集合，不因ASCII清洗造成碰撞而合并不同正文。

统计函数按每题有效原槽工作，支持变长K、空槽排除及多gold；本入口继续遵守原封存S2四选项合同，不为满足变长K偷偷改数据。

## 正式标定前向

单张 `pdgpu-4090`、8CPU、32G、1node，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，环境 `mellow_c8204d8`。单进程，无torchrun/DDP。CPU完整模型/环境/样本准入并释放模型后提交一次vc；计算节点CPU重新准入后启动fresh GPU worker，在导入Torch前绑定唯一调度器卡。

FP32 / eval / inference_mode / seed1234，关闭autocast、TF32、cache、dropout和梯度。原SoundFile FP32→各声道16k→mono→取前30秒或右补480000点→Whisper/pooler50token→原projector，每题音频编码和projector各一次。

输入为与原teacher-forcing序列答案开始前**逐token一致**的前缀：

```text
[SEP][audio50][SEP][原S2题面经原生规范化 + 精确 " answer: "]
```

不增加letter-only回复指令、chat template、题面EOS或固定256padding。首字母在最后prompt token位置读出，GT不输入模型。原完整题面+答案+EOS仍验证500-token上限，不截断。

```text
L1～L13 → [共享 L14～L25 → 共享 gate] × 3 → H1/H2/H3
H1/H2/H3各自 → 完整共享L26～L32 → final RMSNorm → 原lm_head
```

每出口使用gate后的完整序列，Coda不回流下一次Core。49共享block+21尾部block=70正式block/题，3gate/3norm/3head；1000题70000正式block、3000出口。每个head仅计算最后prompt位置的完整34111维FP32 logits。原序前12条另外对复制母本的完整56block循环前向做独立T3诊断；额外672block/12head单列，不算入70000。误差/全词表与候选top1仅诊断，top1不同标REVIEW_REQUIRED；shape/NaNInf/参数身份/权重变化仍失败。

## 数值报告与用户决定

CPU NumPy FP64从原始FP32 artifact重算：每题每出口在有效选项内去均值，统计L2模长。**R标定仅用T1全部1000题等题权统计**，输出M/median、Q75及0/1/5/25/50/75/95/99/100分位数、按来源/K描述、r≤1e-4比例和原始跨遍模长比（分母≤1e-4记null，不加epsilon）。

候选M、1.1M、1.2M、Q75分别列R、tau=1/R、是否在[0.9M,1.5M]及推荐[M,1.2M]内；越界Q75明确标注，不自动裁剪/选用。对候选仅做离线FP64子空间重构诊断：保留均值与非选项logits，r>1e-4缩放，其他保留原值，计算完整词表gold集合NLL、候选条件NLL、Label Mass及熵。原始与重构结果分别保存，不能把保留均值解释为Label Mass数值不变。

M≤1e-4时状态DEGENERATE_CALIBRATION，不虚构半径。正常状态AWAITING_USER_RADIUS；所有输出selected_radius/selected_tau始终null。统计来自训练样本，不是heldout效果或选优泛化证据。没有实现Torch训练loss，离线候选重构不是推理缩放。

已确认第二阶段目标仅作为metadata/README记录：

```text
L_letter = sample_mean(0.07 LN_CE_T1 + 0.29 LN_CE_T2 + 0.64 LN_CE_T3)
L_text   = T3原始logits在首字母之后的所有答案token/分隔符/正文/EOS上的token_mean CE
L_total  = L_letter + 1.0 L_text
```

两项分母解耦；不额外平均二者，不添加附加惩罚，不detach范数分母。训练和推理改造留到用户确定R/tau后。推理最终只用原始logits，不要求加载或应用R。

## 同步和提交

本地仓库根：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_option_logitnorm_calibration/sync_files.txt
git diff --cached --stat
git commit -m "Add released Samsone356M fresh-gate option LogitNorm calibration"
git push
```

远程RSLAM仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_option_logitnorm_calibration_4090.sh
```

旧 `_3090.sh` 入口作为兼容入口也提交到单卡4090。

同命令可续跑同身份输出。以下分别只预览、只CPU准入，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_option_logitnorm_calibration_4090.sh --check-args
bash code/RSmol/run_samsone356m_option_logitnorm_calibration_4090.sh --preflight-only
```

可覆盖 `--checkpoint FILE --data-dir DIR --text-model-dir DIR --whisper-dir DIR --output-dir DIR`，但源必须为完整发布权重；没有--radius/--tau/--train或训练checkpoint恢复参数。默认模型配置、完整BPE、Whisper配置随代码提供，所有权重来自发布ckpt，无联网下载或自动安装。

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
samsone356m_option_logitnorm_calibration_released_fp32_n1000_seed1234_v1/
```

完成需 `experiment_report.json.status=PASS`、samples1000/exits3000；另查scientific_status。SUBMITTED只表示入队。worker.log和worker_report.json保存实际GPU进展和失败原因。

逐题原子NPZ、fsync/rename后再questions.jsonl/progress.jsonl各自fsync；中断只重做未完成题，完成题不再音频编码/前向。半行先备份后修复，progress可从完整questions补齐。孤儿NPZ先核身份再重算并记录差异；完整坏行、坏NPZ、错身份、超前progress拒绝。输出进程锁、JSON往返配置身份、源码LF规范化、模型完整state与Parameter对象/tie最终复核保持。源码/模型/数据变化用新的输出目录，不混写历史结果。

每题保存3×34111 FP32 logits，1000题未压缩约**0.381GiB**，实际NPZ压缩率取决于数据；不保存全序列隐藏状态。

回传**整个输出目录**，尤其：

- `analysis/summary.md`：M/Q75和候选温度表，用户从这里开始看。
- `analysis/radius_report.json`：完整分布、两个Label Mass、候选CE和分组。
- `analysis/radius_candidates.csv`、`per_sample_raw.csv`、`per_sample_candidates.csv`。
- `input_manifest.json`、`run_config.json`、`model_audit.json`、`worker_report.json`、`raw_complete.json`。
- `questions.jsonl`、`progress.jsonl`和`logits/`全部1000个NPZ。

只重算CPU报告，不加载Torch/模型/音频、不要求原远程数据路径存在：

```bash
bash code/RSmol/samsone356m_s2_option_logitnorm_calibration/run.sh analyze
```

转移结果后可在任意已有NumPy的Python环境执行：

```bash
PYTHONPATH=code/RSmol python -B -m samsone356m_s2_option_logitnorm_calibration.analyze --output-dir /path/to/copied/output
```

## 离线验证边界

验证入口使用现有本地CPU依赖，不安装、不联网、不提交vc：

```powershell
python -B tests/validate_samsone356m_option_logitnorm_calibration.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

实际结果见 `audit_reports/samsone356m_option_logitnorm_calibration_validation.json`。真实小32层Llama、完整BPE/34111头、原生SoundFile重采样/mono/crop、独立原训练forward和七层Coda用于数值检查；小audio features/encoder、封存样本/GPU全1000输出及vc均为明确夹具。测试专用torchaudio ABI适配不进入生产。未加载远程生产权重/数据或运行CUDA，不将CPU验收写成实际4090、吞吐或M/Q75已通过。

资源切换前的完整离线CPU验证 **14/14通过、0跳过**，测试主体101.471秒，总验证109.303秒；73份受保护既有文件原字节保持。包含完整1000条的13条中断后续987条、完成零新前向、坏artifact/错身份拒绝、无Torch/无源音频的fresh CPU重算、fresh worker在Torch导入前绑定卡、CPU失败零提交及成功后只提交一次vc。模型构造器另核实Path参数和整数配置键可保存完整CPU/GPU审计JSON。CUDA/提交测试使用明确的接口夹具。该次完整验证源码SHA256为 `5bb7b486d9394d61e553b5ea71aa151f4c076d258662de9d7e9a2a4d69505f76`；验证历史保留在报告的 `runs`。

2026-12-11资源调整：第一阶段改为 **pdgpu-4090 / 1GPU / 8CPU / 32G / 1node**。相关3项回归测试全部通过、0跳过，覆盖新旧入口真实Bash预览、提交资源、CPU失败零提交及一次vc交接；任务参数和科学协议与调整前逐值相同，固定提交命令只有partition不同。当前源码SHA256为 `7b876a714240a4a31bb41ba4a45b221a62338d191199d35b85665787797bd71f`，详情见 `audit_reports/samsone356m_option_logitnorm_calibration_4090.json`；仍未实际提交GPU。
