# Samsone356M S2：L14～L25共享三遍与共享concat gate

本地Windows维护核心代码，GitHub中转，生产权重、数据、音频、训练输出在远程Linux。独立复制当前samsone356m_s2_full_finetune，迁入134M L9～L12路线的共享concat gate机制；原训练和评测保持。完整来源摘要见parent_sources.json。

## 模型与梯度

初始化为`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。使用与原356M路线逐字节相同的完整strict构造器、官方360M配置和完整tokenizer。逐tensor校验并转FP32后才安装循环，不重置原层、projector或embedding/head绑定。

```text
L1～L13 → [共享L14～L25完整十二层块 → 共享gate融合] × 3 → L26～L32 → 原final norm/head
```

32个物理层，56次block执行，零基循环范围13..24；各循环层三次，其余一次。gate位于第25/37/49次block后，三遍包括第一遍均融合。每轮保存本轮完整块输入previous，以candidate=F(previous)计算：

`g=sigmoid(Linear(cat([candidate,previous],dim=-1)))`

`hidden=g*candidate+(1-g)*previous`

同一个Linear(1920,960)三遍共享，weight=0、bias=-2，初始g≈0.119202922，新增1844160参数。门控对全部音频/SEP/题面/答案/PAD位置逐token逐通道作用。原mask/RoPE/物理layer_idx保持，final norm只在末尾一次。

完整三遍计算图不detach，原层与gate的Parameter均只保留一份。autograd将三处调用的梯度贡献自然相加，不额外除以3；GA4和DDP仍执行原有归约，每optimizer更新只step一次。初始化门控并非恒等映射，不宣称新56次执行与原32层单遍logits相同。

冻结Whisper/pooler且始终eval、学习SEP、文本embedding及其原绑定head；训练projector、全部32层decoder、final norm与gate。生产meta参数库存：projector1292160、LM314635200、gate1844160，共317771520可训练参数。

## 固定训练配方

| AdamW组 | max LR | min LR | 成员 |
|---|---:|---:|---|
| gate | 4e-5 | 2e-6 | 共享gate的weight/bias |
| other | 1e-5 | 1e-6 | projector、全部32层（含共享L14～L25）、final norm |

仅两组，按唯一Parameter入optimizer一次。betas(.9,.999)、eps1e-8、WD.01，包括bias/norm。两组按各自端点从min线性warmup到max，再cosine回min；warmup=ceil(total_updates×5%)，最后真实更新各自使用min，跨epoch不重启。gate/other峰值比4、末端比2，不使用固定倍数调度。metrics保存lr_used_by_group/lr_next_by_group，兼容标量lr字段为other组。

保持母本FP32参数/前向/梯度/AdamW moments，无AMP/TF32/GradScaler/梯度裁剪/KV cache/gradient checkpointing，projector dropout0.5。8GPU×microbatch2×GA4=GBS64，3epochs，seed1234。pdgpu-3090/8GPU/64CPU/256G/1node、原镜像与mellow_c8204d8。vc申请8卡、torchrun八进程、CPU准入与训练合同统一采用此配方。

## 数据、序列与后台复制

只读复用`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，原S2 StrongAC直接答案＋AVQA，格式samsone_s2_original_recording_paths_filtered_v2。完整seal/产物/原序metadata/sample_key原录音映射/stat核验保持；拒绝merged AudioMCQ weak/CoT格式，不重筛、不补回排除行、不重建manifest。AVQA旧chunk仅溯源。

完整360M tokenizer/BPE及34111映射，原native规范化、空system、精确` answer: `，动态`[SEP][audio50][SEP][prompt][完整答案][一次EOS]`，仅答案/EOS shifted CE；总长度500超限明确失败，不截断。loss仍HF有效答案token均值→实际microbatch次数均值→活跃rank均值。

CPU准备不读音频内容。训练按需SoundFile FP32→各声道16k→mono/首30秒或右补480000→Whisper；坏音频带sample_key/行/路径全rank失败。shared-first后台去重原字节复制、tmpfs/cgroup容量＋32GiB余量、完整后optimizer边界统一切本地、跨挂载bytes/mtime及同节点替换防护保持。退出先停止回收producer，再按精确root/token清理；每次恢复重新staging。

每轮完整确定性shuffle，无补齐、重复或丢尾。完整更新每卡8条、4次microbatch；历史N272824对应每轮4263更新、总12789、warmup640；尾56每卡7条按2+2+2+1处理，三轮818472次样本暴露。GBS不变，更新总数、两组学习率日程与半轮保存2132/4263/6395/8526/10658/12789均保持，保留最新4份。所有数值由实际seal动态计算。

## GitHub同步和远程提交

用户在本地仓库根审阅、提交代码：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_concat_gate/sync_files.txt
git diff --cached --stat
git commit -m "Restore Samsone356M recurrent S2 training to 8 GPUs with GBS64"
git push
```

远程仓库根正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh
```

无需重新准备已封存S2。可先预览或只CPU预检，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh --preflight-only
```

常规入口先CPU完整模型/数据预检，成功后单次vc提交；同作业内做真实来源探针和首步梯度审计，无独立smoke作业。入口支持checkpoint/data/config/output/index-cache/worker覆盖，不安装依赖。第一次不传resume，使用默认新时间戳目录。

输出根`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/`，训练在`formal_<timestamp>/formal/`。index_cache独立；日志/admission在`code/RSmol/log/samsone356m_s2_l14_25x3_concat_gate/`。

## 完整恢复与完成判定

schema2完整checkpoint包含全部模型/gate、两组具名AdamW库存/moments、分组scheduler、epoch/update游标、每rank RNG及代码/数据/index/初始化/资产/环境合同。仅本路线同合同、原outer root的最新完整未完成checkpoint可full-resume；四卡GA8、单遍/134M/其他范围或配方拒绝。首次使用默认新时间戳目录；原输出根和入口名称保持。恢复不会清gate、重置optimizer/LR/RNG。

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

入口自动定位原outer root。checkpoint之后metrics先备份再回退，坏完整行拒绝。最终须三轮精确覆盖、游标[3,0]、最终完整checkpoint重读相同、冻结值及后台复制通过，才输出training_report.json PASS/TRAINING_PASS。SUBMITTED/READY_FOR_GPU不是训练完成。

## 本地验收与生产边界

2026-12-03按用户要求恢复八卡GA4。完整运行代码身份与原93项全部通过的八卡版本一致；本次另做配置/更新几何/真实Bash参数预览与语法核对，未重复93项训练数值测试。恢复记录见同报告`resource_restore_8gpu_20261203`。以下四卡验收仅为历史记录。

原八卡GA4版本完整本地离线CPU验收 **93/93通过，0跳过**，约457秒。包含本路线与未改原356M训练、stage1和356M评测回归；完整结果和环境记录于上述报告。首轮仅补充960维测试漏传原生projector的mask，补齐测试调用后完整复验；生产实现未因此改变，失败历史保留。四卡GA8调整的增量验收单独记录于同报告的`resource_update_20261203`，原93项记录为历史证据。

2026-12-03四卡GA8增量验收 **9/9通过、0跳过**，约106秒；四个真实CPU Gloo进程运行生产trainer，GBS64/65条合成数据/三轮连续与两种恢复的模型和AdamW moments按严格FP32容差数值一致，逐位一致标记及最大差异见报告resume_comparisons。冻结值和更新计数保持精确相同。另核对完整更新8次microbatch、历史尾批7次microbatch、两组全部12789处LR、四卡提交/清理/准入及旧八卡合同拒绝；未重复完整93项。

离线验证入口：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_l14_25x3_concat_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验收范围包含真实小32层FP32原生LM/projector/loss、56调用/3gate/eager与SDPA独立递推、39处循环/门控输出梯度、三份独立参数展开的梯度和对共享梯度、真实960维15:5 GQA及门控反向、生产meta库存、完整官方tokenizer与S2原录音stat-only索引、两组全部LR位置及严格checkpoint。保留四个真实CPU Gloo进程运行生产trainer的测试，明确以65条合成数据和4×micro2×GA8测试几何执行三轮连续/轮内及轮边界恢复对照；正式入口固定8×micro2×GA4。小encoder/features、合成输入与vc/conda/CUDA接口为明确夹具；原stage1另测真实音频/Whisper前端。

实际验收结果见audit_reports/samsone356m_s2_l14_25x3_concat_gate_validation.json。CPU验收不代表生产checkpoint/CUDA/NCCL/3090反向显存、吞吐或收敛通过。56次执行增加计算图与激活需求，保留用户指定micro2/FP32，显存以远程实测为准。旧单遍评测器不能直接加载新gate/56次结构，后续评测需对应适配。本交付不自动暂存、commit/push、读取远程生产资产或提交GPU。
