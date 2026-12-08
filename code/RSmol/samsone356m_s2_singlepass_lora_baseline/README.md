# Samsone356M S2 单遍 primary LoRA baseline

独立路线 `samsone356m_s2_singlepass_lora_baseline`。从已交付的 `samsone356m_s2_l18_28x3_delta_reentry_sigmoid0` 复制可复用代码后隔离修改，保留初始化、封存S2、分段填充、完整答案loss、DDP、原字节staging和完整恢复合同基础。源码保护摘要见 `parent_sources.json`。本地Windows维护核心代码，经GitHub中转；权重、数据、音频和正式执行在远程Linux。

## 模型与对照口径

完整strict加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 后逐tensor转FP32，再装LoRA。使用随代码交付的完整SmolLM2-360M配置和BPE，不下载基础模型权重覆盖Samsone。保持32个不同物理层、hidden960/MLP2560/15:5GQA/原RoPE/34111裁剪词表和embedding-head绑定。

```text
原Whisper/pooler -> 可训练原projector -> 原SEP/audio50/SEP/完整文本
    -> layers[0] -> layers[1] -> ... -> layers[31]
       每层仅一组primary LoRA
    -> 原final norm/head -> 完整S2答案与EOS监督
```

整个序列顺序单遍，共32次block、一次final norm。训练不建立Prefix KV，模型不安装loop_t2/t3、回环投影/norm、步数嵌入、beta或出口门控。分段仅用于保持与循环版相同的数据对齐和position_ids，前向处理完整序列。

全部32层七投影 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 均有一组primary LoRA，rank16/alpha32/scale2/dropout0，A Kaiming、B0。原32层所有基础矩阵/norm、final norm、Whisper/pooler、SEP、embedding/绑定head冻结；原projector全部参数（含LayerNorm）训练，保持dropout0.5。原Parameter对象、tie和physical layer_idx保持。只有encoder可no_grad；projector及后续Transformer保留反向图。

| 可训练部分 | 参数量 |
|---|---:|
| 全32层七投影primary LoRA | 8,683,520 |
| 原projector全部 | 1,292,160 |
| **合计** | **9,975,680** |

这条对照同时减少循环计算及额外循环参数，因此比较的是完整循环方案相对标准单遍LoRA的收益，不能单独分离计算深度与额外参数的贡献。

## primary 初始化逐值对齐

仅使用相同seed不足以保持所有primary A相同：循环版在安装LoRA前构造共享Linear，并在循环区间各primary后初始化两个额外bank，改变后续RNG顺序。

baseline在CPU安装时使用临时张量复现这些Kaiming随机数消耗；临时张量立即释放，不注册Parameter、buffer或模块，也不参与forward/optimizer/checkpoint。primary本身构造顺序和公式与原版一致，保持初始全部primary A/B及安装后的CPU RNG逐值对齐。`reference_loop_rank=8` 仅用于初始化随机数顺序，不表示安装或执行循环。meta库存不分配真实存储。

CPU/GPU构建审计保存 `primary_initialization_sha256`。离线对照直接构建两条路线核对所有baseline state、primary摘要、安装后的CPU RNG，另用真实rank16/8配置核对。训练仍按seed1234+rank重新设定训练RNG、相同S2 epoch顺序；不同前向含不同随机运算，不能据同seed声称两条路线训练全过程dropout掩码相同。

## 数据、mask与loss

只读 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2` 原封存StrongAC直接答案＋AVQA，不用CoT生成库或补回过滤行。复用完整原生prompt一次BPE/offset精确切分Question/Options，拼回IDs必须与原native一致；保留原规范化、选项顺序和精确 ` answer: `。坏边界明确失败，不静默丢行或截断。

```text
P = [SEP][audio50][SEP][Question]
S_train = [Options][" answer: "][完整答案如 a) option][EOS0]
[P左填充到max_prefix] [S右填充到max_suffix]
```

Options同batch统一物理起点。position_ids按每样本有效mask累计减一，排除左pad；所有32层使用同一原序列位置。显式标准因果mask，valid query看不到pad key；pad query仅看自身dummy避免全mask softmax，每层输出归零。真实序列上限500、split填充后batch宽度独立上限1000，不截断有效token。无双向Options。

完整答案正文与一次EOS0作为shifted CE目标；音频/SEP/Question/Options/cue/pad label=-100。head只计算受监督前驱位置，仍覆盖完整34111词表；EOS与PAD同ID0按mask区分。microbatch目标token mean→实际GA mean→活跃rank mean；每个样本每epoch只记一次，全量shuffle，尾批不补样不丢弃，空rank零贡献。

音频沿用SoundFile FP32→各声道16k→mono→首30s或补480000→Whisper50，每条一次编码/投影。CPU准入只核seal/stat/tokens，不做全库音频解码或内容哈希。保留shared-first后台原字节去重staging，tmpfs要求全量唯一原音频＋32GiB余量，全部完成后统一更新边界切换；先回收producer，再按owner token清理。独立前缀 `samsone_s2_singlepass_lora_356m_`。

## 训练与学习率

8×pdgpu-3090、64CPU/256G/单节点，micro2×GA4×8=GBS64，2epochs/seed1234。原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 与既有 `mellow_c8204d8`/Transformers4.54.1。参数/前向/梯度/AdamW moments全FP32，无AMP/TF32/GradScaler/KV cache/activation checkpoint。

| 参数 | LR调度 |
|---|---|
| projector全部 | 首次2e-5，全程cosine到最后2e-6，无warmup |
| 全部LoRA | 首次1e-6，ceil5% warmup到1e-4，再cosine到最后1e-5 |

LoRA和projector的完整LR曲线逐update与循环版对应组相同。AdamW betas(.9,.999)/eps1e-8，矩阵WD.01、projector norm/bias WD0，归约后全部可训练参数clip norm1。优化器三组：projector矩阵、projector norm/bias、LoRA；没有循环版额外norm/gate等参数，因此没有空的other-no-decay组。每个Parameter唯一入组，冻结原参数排除。

N取实际seal，每轮ceil(N/64)。若N272824，则4263步/轮、总8526/warmup427/尾56；每半轮保存2132/4263/6395/8526，keep4。metrics保存实际各组LR、全rank聚合loss、clip前gradient_l2；`singlepass_diagnostics_rank0_last_micro`记录32层/一次norm和有效Suffix输出RMS，状态统计不含pad。

## 本地同步与远程提交

本地仓库根审阅后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_singlepass_lora_baseline/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M single-pass LoRA baseline"
git push
```

远程Linux仓库根首次训练：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_singlepass_lora_baseline_3090.sh
```

无资产/无Torch参数预览，或只CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_singlepass_lora_baseline_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_singlepass_lora_baseline_3090.sh --preflight-only
```

普通入口先完成CPU完整模型/S2/token索引准入，再单次vc提交八卡。默认route/output/index为 `samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1`，默认远程输出 `outputs/RSmol/<route>/formal_<timestamp>/formal/`；log/admission在仓库 `code/RSmol/log/samsone356m_s2_singlepass_lora_baseline/`。

首次不传resume。schema7保存完整原模型/projector/primary LoRA、具名AdamW/moments、两条LR、游标/各rank RNG，以及代码/数据/初始化/配置BPE/环境合同。拒绝循环schema6/旧alpha/schema5及错rank/错LR/冻结值/额外loop或gate state。只接受同路线同合同原outer root最新完整未完成checkpoint，恢复时metrics超前内容先备份后回退：

```bash
bash code/RSmol/run_samsone356m_s2_singlepass_lora_baseline_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

两轮精确覆盖/最终[2,0]、冻结state保持、最终完整checkpoint重读一致及原字节staging完成，才写training_report.json PASS与TRAINING_PASS。READY_FOR_GPU/SUBMITTED只表示准入或入队。

## 验证与生产边界

离线CPU验证入口 `tests/validate_samsone356m_singlepass_lora.py`，结果及失败历史见 `audit_reports/samsone356m_singlepass_lora_validation.json`，交付摘要见同名前缀delivery报告。真实小native32 Llama/Whisper4、完整官方BPE和WAV前端，合成mel/S2、初始生产checkpoint准入及vc/conda/GPU为明确夹具；生产库存用meta，另测真实960维15:5GQA/七LoRA/projector反向。两rank Gloo使用明确小几何运行生产trainer，检查轮内/轮边界恢复、尾部空rank、全部模型/AdamW/RNG。

2026-12-08完整22项离线CPU测试通过、0skip，测试约181.2秒。连续、轮内和轮边界恢复最终全部模型/AdamW逐tensor相同，max_abs0，scheduler/游标/各rank Python/NumPy/Torch RNG一致。primary A/B、原模型state和安装后CPU RNG与delta源路线逐值对齐，实际rank16/8对照通过。首轮沙箱拒读既有SoundFile后获准离线沙箱外验证，无安装联网；完整测试首轮全部通过，生产GPU未运行。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_singlepass_lora.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

独立显式七投影LoRA/q/k/v→RoPE→因果softmax/32层输出及全部梯度对照；B0原生单遍等价、已学习有效矩阵合并对照；primary初始化/原state/RNG与循环源模型逐值对齐；32次全序列/一次norm/无cache/原position，首步B/projector及后续A学习，冻结/tie/唯一优化器、完整答案EOS与音频一次、batch-vs-single/因果/长split宽度/完整BPE错误/CPU准入/完整checkpoint及Bash提交链均纳入验证。

本地CPU不代表生产checkpoint/CUDA/NCCL/3090实际显存、吞吐、收敛或真实评分通过。后续评测需注册本baseline的schema7并恢复primary LoRA；旧schema6循环评测注册不能直接替代该恢复合同。
