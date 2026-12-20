> 入口变更（2026-12-21）：四槽两循环、六槽两循环、六槽三循环的原 Stage1 公共入口现均为“发布权重直接训练 S2、Stage1 学习率”。当前工作流见 [direct-S2说明](../samsone356m_mesh_direct_s2_variants/README.md)。
> 本文其余内容保留为切换前两阶段实现的历史记录；原入口不再用于本文 Stage1 提交及旧 run 恢复，旧 Stage2 合同仍仅接受其匹配的历史 Stage1 来源。

# Samsone356M MeSH 记忆槽消融：B4 / B6 × Stage 1 / Stage 2

四套训练均从原版五槽 MeSH 两阶段代码复制隔离。本地 Windows 仅维护核心代码，用户经 GitHub 同步到远程 Linux；权重、封存 manifest、原始音频和实际训练均在远程。旧训练、baseline、aggressive 和评测实现保持原样。

| 实现目录（均在 code/RSmol） | 槽位 / routers | schema / stage | 初始化 |
| --- | --- | --- | --- |
| samsone356m_mesh_l14_28x2_4slot | 4 / 6 | 458 / MESH_B4_STAGE1 | 原发布 Samsone356M |
| samsone356m_mesh_l14_28x2_4slot_stage2 | 4 / 6 | 459 / MESH_B4_STAGE2 | 显式传入四槽 Stage 1 最终 23086 |
| samsone356m_mesh_l14_28x2_6slot | 6 / 6 | 460 / MESH_B6_STAGE1 | 原发布 Samsone356M |
| samsone356m_mesh_l14_28x2_6slot_stage2 | 6 / 6 | 461 / MESH_B6_STAGE2 | 显式传入六槽 Stage 1 最终 23086 |

每条 route 是对应目录名加 `_fp32_2epochs_gbs128_v1`。四套输出、log、index_cache、私有 tmpfs 和 checkpoint stage/schema 分开。Stage 2 不搜索 latest，也没有旧五槽来源默认值；缺少 `--checkpoint`（包括 `--check-args`）时在 conda/CPU/GPU 操作前退出。

## 保持的架构与训练行为

原生 32×960、FF2560、15:5 GQA、34111 裁剪词表与绑定 embedding/head。路径 `layers[0:13] → layers[13:28] × 2 共享 → layers[28:32] → final norm/head 一次`，32 个物理层、47 次逻辑执行。每次 forward 新建 S 槽：m0 是 Prelude 前完整多模态嵌入（含音频投影、SEP 和文本），其余 S−1 槽全零；padding 位置置零。

六个独立 `Linear(960,S,bias=True)`，四槽新增 23,064 参数，六槽新增 34,596 参数。所有槽均加性可写。Prelude 路由 query/value 为 Prelude 输出；循环路由 query 为对应 Core 输入，write value 为 Core 输出；第二次 write 后 read_final 进入 Coda。全部反传，无 detach、循环缩放、额外 norm、LoRA 或辅助 loss。路由日志记录 S 个概率、entropy 和有效 token 数，空 rank 占位不计入统计；优化器始终是五个具名参数组，与槽数无关。

Stage 1 六个 router weight 全零，四槽当前按用户后续要求使用 `ROUTER_INIT_BIAS_B4_SAFER`，六槽仍为原 `ROUTER_INIT_BIAS_B6`，见各包 contract.py。四槽 SAFER：三组 write 主槽 bias=5.5，read_pre=[0,5.2,-3,-3]、read_0=[0,5,1.5,-2.5]、read_final=[-1,-1,4.2,1.2]。六槽 m4/m5 使用给定负偏置；未改成激进初始化。Softmax 百分比为展示近似值，训练以 bias 数值为准。

四槽 Stage 1 此次应从发布权重新建默认时间戳 run，不传旧 run 的 resume。四槽 Stage 2 的来源 recipe 校验直接引用当前 Stage 1 contract，接受新 SAFER 最终23086并拒绝旧 bias 配方；Stage 2 文件及其临时构造 bias 保持原样，随后全部被来源已训练 state 覆盖，不重新初始化已学 routers。其余三套实现的生产文件保持原字节。该初始化调整尚未证明能解决真实训练中的非有限梯度。

Stage 2 校验同槽 Stage 1 的 schema、route、stage、完整 recipe（含初始 bias）、23086 / cursor[2,0] / 两轮、1477384 行 geometry、发布初始化 SHA、scheduler 元数据及 contract checksum；逐项校验完整 state 的键、shape、FP32 有限值、冻结 checksum/逐值参照、绑定 head 别名和五组具名库存，随后 strict 覆盖全部模型值。已学 Projector、LM32/final norm、六个 router 的 weight **及 bias** 完整继承，不重新初始化 router。错槽、旧五槽、错阶段、非最终来源和变更 recipe 均拒绝。加载完整 checkpoint 载荷但不构造来源 optimizer，不安装旧 moments/scheduler/RNG/游标，也不访问 Stage 1 训练数据；新 S2 从 step0、新 AdamW/日程/seed 开始。

两阶段均固定 2 epochs、seed1234、8 GPU × micro4 × GA4 = GBS128。FP32 参数/激活/梯度/Adam moments，dropout0、无 AMP/TF32/Scaler/KV cache/activation checkpoint。冻结 Whisper/pooler 且 eval、SEP、绑定 embedding/head；Projector、全部 LM32/final norm 与 routers 从首步训练。native shifted answer+EOS CE：各 rank-local microbatch 的有效目标 token 均值，再平均实际 micro 次数和活跃 rank；保持早期 356M 的 microbatch 均值协议。

AdamW(.9,.999)、eps1e-8、foreach/fused=False；Projector/LM 矩阵 WD.01、norm/bias/router WD0。GA/DDP 后一次 global clip1。5% linear warmup 后 cosine，跨两轮连续且首/峰/末实际更新端点精确。每轮 randperm(seed+epoch)，无放回、补齐、丢尾或跨轮拼尾。原生音频前端、SEP/prompt/标签、动态右 padding、context8192、max_tokens=None 保持；完整答案和 EOS，无 500 限制或监督截断。

| 阶段 | 数据目录（/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar 下） | Projector 首/峰/末 | LM32/final norm 首/峰/末 | routers 首/峰/末 |
| --- | --- | --- | --- | --- |
| Stage 1 | samsone134m_spri_stage1_full_single_reasonaqa_v4 | 1e-6 / 3e-5 / 3e-6 | 1e-6 / 5e-5 / 5e-6 | 1e-6 / 1e-4 / 1e-5 |
| Stage 2 | s2_samsone_paths_filtered_v2 | 1e-6 / 1e-5 / 1e-6 | 1e-6 / 2e-5 / 2e-6 | 1e-6 / 4e-5 / 4e-6 |

Stage 1 保持完整原始目标（含 CoT）及原六 view 计数，N=1477384，每轮11543 / 总23086 / warmup1155 / 尾8条。Stage 2 使用封存 S2 完整直接答案与已核定原录音，不重筛/去重；按实际 seal 行数 N 算每轮 ceil(N/128)、总两倍、warmup ceil5%。历史 N=272824 时每轮2132 / 总4264 / warmup214 / 尾56条。尾批以实际曝光计算，不把历史 S2 行数作为硬编码筛选配额。

## 远程提交四条路线

在远程 RSLAM 仓库根目录执行。Stage 1 默认发布权重为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256 锁定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。Stage 2 仍需要该文件作为构造及冻结值参照，可用 `--base-checkpoint` 指定挂载别名；`--checkpoint` 始终是匹配槽位的已训练 Stage 1 文件。

四槽 Stage 1：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_3090.sh
```

四槽 Stage 1 正式完成后，手动替换以下 **B4 Stage 1** 路径，再提交四槽 Stage 2：

```bash
B4_STAGE1_CKPT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_4slot_fp32_2epochs_gbs128_v1/formal_REPLACE_WITH_B4_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_stage2_3090.sh --checkpoint "$B4_STAGE1_CKPT"
```

六槽 Stage 1：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_3090.sh
```

六槽 Stage 1 正式完成后，手动替换以下 **B6 Stage 1** 路径，再提交六槽 Stage 2：

```bash
B6_STAGE1_CKPT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_6slot_fp32_2epochs_gbs128_v1/formal_REPLACE_WITH_B6_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_stage2_3090.sh --checkpoint "$B6_STAGE1_CKPT"
```

每条正式命令可先追加 `--check-args` 只预览（不读模型/数据），或追加 `--preflight-only` 仅 CPU 准入。预览成功仅说明参数有效，不代表 checkpoint 内容或生产资产通过检查。默认 pdgpu-3090 / 8 GPU / 64 CPU / 256G / 单节点 / 原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` / mellow_c8204d8 / Transformers4.54.1。CPU 成功才一次 vc submit，失败零提交。

默认输出 `outputs/RSmol/<对应route>/formal_<timestamp>/formal`；launcher 最后打印精确 output/config/log 路径。后台 raw-byte staging 使用各自 `/dev/shm/samsone356m_mesh_b4_s1_`、`b4_s2_`、`b6_s1_`、`b6_s2_` 前缀与 owner token，两轮共一份，optimizer 边界切换。最长样本 actual micro4/GA4 两次临时更新后恢复模型/RNG 并丢临时 moments；OOM 不自动改 batch/精度或截断。

## 完整断点恢复

保留原四条路线的 full-state resume：全模型、五组具名 Adam moments、scheduler/next LR、每 rank Python/NumPy/CPU/CUDA RNG、游标、代码/环境/数据/来源内容身份。每1000更新、warmup/轮边界/末步保存，保留三关键点和最近两普通 checkpoint。只接受同 schema/route/stage/完整合同、原 outer output、最新完整未完成快照。

Stage 1 在相同入口传 `--resume-checkpoint /原outer/formal/checkpoints/model--step-STEP.ckpt`。Stage 2 恢复时仍显式传原 **同一份 Stage 1 来源**，再传本路线 **Stage 2 断点**；两者用途不同：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_4slot_stage2_3090.sh \
  --checkpoint "$B4_STAGE1_CKPT" \
  --resume-checkpoint "/ABSOLUTE/B4_STAGE2_OUTER/formal/checkpoints/model--step-STEP.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_6slot_stage2_3090.sh \
  --checkpoint "$B6_STAGE1_CKPT" \
  --resume-checkpoint "/ABSOLUTE/B6_STAGE2_OUTER/formal/checkpoints/model--step-STEP.ckpt"
```

源路径、权重内容、槽位、阶段、数据或代码合同变更均不能冒充原 run 恢复；原始 source 文件应继续保留。完成需两轮精确覆盖、2N曝光、冻结值保持、最终完整快照重读一致以及 training_report PASS / TRAINING_PASS。

## 同步与本地验证

`sync_files.txt` 是四套实现、共享依赖、文档和测试的合集；旧来源原字节保护见 `parent_sources.json`。用户自行审阅再 Git 提交；本任务不自动 stage/commit/push 或执行生产作业。

本地 PowerShell（文件路径只针对本地代码）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_slot_ablation/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated four and six slot MeSH two-stage training"
git push
```

远程同步：

```bash
git pull --ff-only
```

离线验证入口 `tests/validate_samsone356m_mesh_slots.py --slots {4,6} --stage {1,2}`。覆盖独立 S 槽公式/梯度、全部层与 routers、生产960 meta形状、microbatch CE、真实封存数据/WAV、两进程 Gloo 空 rank、micro4/GA4 两轮及轮内/轮边界完整恢复、最长探针/staging/启动清理；另以 `--test test_samsone356m_mesh_slot_isolation` 检查四路线身份、全部 LR 步、缺省来源失败和4/5/6槽交叉拒绝。tiny encoder/features、合成最终23086完成元数据和 conda/vc 是明确测试夹具，未读取生产 checkpoint/全库真实音频，也未验证 CUDA/NCCL 显存、吞吐或收敛。旧离线环境 TorchAudio native 扩展兼容处理仅位于测试启动器；正式 Linux 音频后端保持原样。

最终本地检查：四槽 S1/S2 分别 15/17 项，六槽 S1/S2 分别 15/17 项，交叉隔离 6 项，共 **70 项通过，0 skip**。逐路线证据为 `audit_reports/samsone356m_mesh_b{4,6}_stage{1,2}_validation.json`，交付静态复核为 `audit_reports/samsone356m_mesh_slots_delivery.json`。四槽 S1 首轮发现启动模块路径替换错误，修复后完整重跑通过；报告保留失败历史及后续成功记录。

四槽 Stage 1 后续切换 SAFER 初始化后，重新完整运行四槽 S1 15 项、S2 17 项和交叉隔离 6 项，共 **38 项通过，0 skip**；包括新的精确 bias/零 weight、旧 bias 来源拒绝、已学 routers 逐值继承、完整两轮训练及恢复。六槽生产代码未变，交付检查保留其原32项成功记录并核当前代码身份相同。该结果为离线小模型验证，SAFER 的真实356M稳定性仍需远程重新训练确认。
