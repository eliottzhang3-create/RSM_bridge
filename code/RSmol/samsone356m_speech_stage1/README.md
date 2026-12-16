# Samsone 356M Speech Stage 1

本路线从 `samsone356m_s2_full_finetune` 复制隔离原生 356M 构造、32 层训练、完整恢复与提交设施，接入已经完成的 Speech Stage 1 数据。旧路线和数据准备工具保持原字节，保护摘要见 `parent_sources.json`。本地 Windows 维护代码，经用户 GitHub 同步到远程 Linux；生产权重、音频及 GPU 仅在远程，不自动 commit/push/提交作业。

## 训练合同

| 项目 | 实现 |
| --- | --- |
| 初始化 | `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 完整 strict 加载，继承已训练 projector/SEP/Whisper/LM。文件名 bf16 不代表本次训练精度。 |
| 架构 | 原生 32 个独立 decoder，hidden 960、MLP 2560、15:5 GQA、原 RoPE/epsilon、34111 裁剪词表。无循环/适配器改造。 |
| 训练参数 | projector、全部 32 层 decoder、final norm。 |
| 冻结 | Whisper encoder 和 pooler，始终 eval；学习 SEP、embedding 与绑定 lm_head，保留权重绑定。 |
| 精度 | 沿用母本全 FP32，参数/梯度/AdamW moments 全 FP32，无 autocast/GradScaler/TF32。 |
| 批次与轮数 | 单节点 8 GPU × 每卡 microbatch 2 × GA 8 = GBS 128；1 epoch，seed 1234。 |
| LR | ceil(5%) warmup，首次真实更新 1e-6、warmup 最后更新 6e-5；随后 cosine，最后真实更新 6e-6。 |
| AdamW | betas (.9,.95)、eps 1e-8、WD .01；单参数组，沿母本包括 norm/bias 的 decay。 |
| Dropout | 所有 Dropout p=0；LM attention_dropout=0，冻结 encoder eval。 |
| 裁剪 | 全部梯度累积/DDP 同步和有限性检查后，所有可训练参数统一 clip_grad_norm_=1，然后 optimizer.step。 |
| 长度 | 含两 SEP 和 50 个音频位置，总长最多 1024；动态右 padding，不固定 pad 到 1024；不截断监督。 |
| loss | 沿用原生 HF shifted CE，仅完整目标及一次 EOS 监督。每个 microbatch 的有效目标 token 均值，再平均实际 microbatch 和活跃 rank；不改变为整个 GBS 的统一 token 均值。 |

400000 条固定清单对应 **3125 次更新、157 步 warmup**；保存完整 checkpoint 于 500/1000/1500/2000/2500/3000/3125，保留最新 4 份。所有计数由清单重算，完整训练只消费已混排的固定顺序一次，不在线重抽 prompt/音频/情绪或改变重复曝光。

生产 preflight 明确要求 240000/120000/40000 三任务配额，错误数据在加载权重前阻断。发布初始化 SHA256 固定为项目已核定的 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`；`--checkpoint` 可指定同内容的其它位置，不能悄悄换成旧实验训练权重。

## 数据与最终音频

- 训练文本：`/hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3`。
- 最终音频映射：`/hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1`。
- 逐行关联原 `train.jsonl` 和 `train_audio.jsonl` 的 row_index/draw_id/candidate_key/audio_id，核对 `audio_map.jsonl`、文件引用计数与两个封存 manifest 的绑定。
- 直接使用保存的 pre/post token IDs、response mask；不再在线文本规范化、lowercase 或 tokenization，不使用 original_target 作标签。索引仍核对 lowercase、精确 answer cue、一次 EOS、连续监督 mask、原 token 长度和 1024 上限。
- 输入统一为 `[SEP][audio50][SEP][prompt incl answer: ][完整答案][EOS0]`。DailyTalk 仅 audio_t + `respond. answer: ` → text_t+1，无历史文本；Stage 1 不加 CoT 标签。
- CPU preflight 仅检查 metadata SHA、引用覆盖、音频 stat 和模型，不执行全库音频解码或再次物化 SWBD。

实际用户回传资产为 SWBD 240000 个短 WAV + Para 120000 个 Emilia MP3 + Daily 21227 个 WAV = **381227 个唯一文件，31660770980 字节，29.486391 GiB**；训练曝光分别为 240000/120000/40000。大小和文件数在入口中从封存清单复核，不将旧切片前 44.2GB 当预算。

## 节点 staging 与音频前端

同一次 GPU 作业内先在 rank0 按 `staging_files.jsonl` 完整复制全部唯一音频到 `/dev/shm/samsone_speech356m_<job-token>`，有界 I/O 线程（默认 4），对源流与目标回读均核完整 SHA256，完成后所有 rank 开始探针和正式训练。原始共享资产始终只读，无 tar。复制进度每 50000 文件输出，最终 `STAGING_ALL_RANKS_READY`。

容量检查包含逐文件分配块保守预算、目录/metadata 余量、inode，以及 tmpfs 所用 cgroup 可用内存；额外保留 32GiB 给模型、索引和 DataLoader，作业申请 256G。编码音频 29.486GiB 不等于总主机内存需求。复制阶段其他 rank 在集体同步等待，进程组超时设为 6 小时以容纳共享存储慢速复制；不会在未完成复制时读取局部 staging。

训练读取短 WAV/原 MP3/原 Daily WAV，由 SoundFile FP32 解码，每声道转 16k，再原生 mono 与右补 480000，Whisper 前端。实际解码超过 30 秒或损坏时带 draw_id/task/row/path 集体失败，不默默跳样本或截长音频。完整数据的实际可解码性在训练按需验证，资产核验本身不冒充解码 PASS。

CPU 线程池预取下一 optimizer window，与当前 GPU 计算重叠，内存中最多保留当前与下一窗口；默认每 rank 4 loader threads，总数须计入 64 CPU。prefetch 的异常在主线程集体汇报；退出先回收预取和解码线程，再清理该作业 token 所拥有的准确 staging 根目录。拒绝未知所有权和 symlink，不删除源音频。实际吞吐/显存仍以远程作业为准。

## 同步与正式提交

本地仓库根审阅并提交本包同步清单：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_speech_stage1/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M speech stage1 training with verified audio staging"
git push
```

远程 RSLAM 仓库根执行正式入口，CPU preflight 成功后只提交一次 vc 作业：

```bash
git pull --ff-only
bash code/RSmol/run_samsone356m_speech_stage1_3090.sh
```

固定资源 `pdgpu-3090 / 8 GPU / 64 CPU / 256G / 1 node`，沿用已有镜像与 `mellow_c8204d8`。同一作业内对三任务及各任务最长序列做实际来源/labels/SEP/EOS/因果探针，首个真实更新检查 projector、32 层和 final norm 的非零梯度与全部冻结角色。无需额外提交独立 GPU smoke 作业。

可选参数预览及 CPU-only preflight：

```bash
bash code/RSmol/run_samsone356m_speech_stage1_3090.sh --check-args
bash code/RSmol/run_samsone356m_speech_stage1_3090.sh --preflight-only
```

支持 `--data-dir`、`--audio-dir`、`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--output-dir`（outer root）、`--index-cache-root`、`--stage-workers`、`--loader-workers`。首次训练不传 resume。严格复用完整 360M 配置/tokenizer 资产，不下载基础模型权重或退回 134M。

默认输出根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage1_fp32_epoch1_gbs128_v1/formal_<timestamp>/formal/`。
提交配置与 JOB 日志：`code/RSmol/log/samsone356m_speech_stage1/`。索引缓存独立，不能覆盖封存数据。`CPU_READY/SUBMITTED/STAGING_READY` 均不代表训练完成。

## 恢复、指标和完成判定

完整 checkpoint schema 201，绑定本路线/原训练与音频 seal/索引/代码/初始化内容/环境/完整配方，保存全部模型、具名 AdamW moments、scheduler、游标及各 rank Python/NumPy/CPU/CUDA RNG。拒绝旧 S2/其它路线、错误 GBS、旧代码或改变数据的 full resume；只接受原 outer root 最新完整未完成 checkpoint。

```bash
bash code/RSmol/run_samsone356m_speech_stage1_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

恢复时自动使用原输出根，从保存的下一个固定样本窗口继续，重建节点 staging；不重置 AdamW/LR/RNG。checkpoint 之后的 metrics 先备份再回退，完整坏行拒绝。

CPU admission 还绑定待恢复 checkpoint 的完整内容 SHA；GPU 节点加载前后均复核，防止同路径/同 step 的文件在提交后被替换。

`metrics.jsonl` 每次更新持久保存，默认每 25 步打印：loss、三任务各自有效答案 token 均值 loss/有效 token 数/曝光数、实际 LR、裁剪前后 norm、是否裁剪、数据等待/计算时间、rows/s 和 local 读取模式。主 loss 与分任务 loss 的归一化口径不同，文档上述两处已分别定义。

正式成功要求 1 epoch 精确覆盖、3125 次更新（由实际清单推导）、最终完整 checkpoint 重读逐值一致、冻结参数保持、训练报告 `training_report.json.status=PASS` 和日志 `TRAINING_PASS`。每 rank 保存覆盖摘要；Stage 2 接续训练配置仍待单独确定。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_speech_stage1.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

测试使用真实旧 audit/build/本次 materialize 形成合成封存数据、实际 MP3/WAV/Whisper 前端、真实宽度 16 的原生 32 层 LM/projector FP32 反向与两个 CPU Gloo rank 的 GA8 完整训练/恢复。小音频 encoder/features、GPU资源/提交工具是明确测试夹具，不能替代远程生产权重、8 卡 NCCL/3090 显存或收敛验证。已有本地 torchaudio CPU ABI 适配仅存在测试入口，生产代码无此适配。

最终本地验收 **15/15，通过、0 跳过，约 92 秒**。包括固定配额/序列/原始 tokens 与映射、三种真实音频前端、原生32层 loss/梯度/因果探针、staging SHA 与不足空间拒绝、两进程 GA8/裁剪/一行尾批/完整恢复、checkpoint 篡改与真实 Bash 单次提交/失败清理夹具。82 份既有文件摘要保持；完整结果见 `audit_reports/samsone356m_speech_stage1_validation.json`，交付检查见 `audit_reports/samsone356m_speech_stage1_delivery.json`。
