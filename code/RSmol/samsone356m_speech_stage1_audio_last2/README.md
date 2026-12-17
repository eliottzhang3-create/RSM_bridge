# Samsone356M Speech Stage 1：解冻 Whisper 后两个 block

从 `samsone356m_speech_stage1` 复制隔离的新对照路线。只新增 Whisper 后两层训练和相应的双学习率、梯度/冻结检查及恢复状态；原冻结版训练、共享 vendor 和全部数据准备工具保持原字节。保护清单在 `parent_sources.json`。本地 Windows 写代码，经用户 GitHub 同步，生产权重、数据与 GPU 运行均在远程 Linux；不自动 commit/push/提交作业。

## 精确训练范围

Whisper-tiny 有 4 个 encoder block。本版本只解冻索引 `layers.2`、`layers.3`（第 3、4 层），完整参数路径前缀：

```text
audio_lm.audio_encoder.encoder.encoder.layers.2.
audio_lm.audio_encoder.encoder.encoder.layers.3.
```

两层包含 attention、FFN、bias 及各层内部 LayerNorm，生产尺寸合计 3548160 个参数。独立的 encoder 输出 `layer_norm` 继续冻结；它与 pooling 仍参与梯度传递，不 detach、不包整个 encoder 的 no_grad。卷积、位置 embedding、第 1、2 层、输出 LayerNorm、pooler 保持 eval；后两个 block 随训练/评测切换。Whisper functional dropout、attention dropout、activation dropout 和 LayerDrop 均为 0。

| 参数组 | 范围 | 起始 LR → 峰值 → 最后更新 |
| --- | --- | --- |
| `main` | Projector、原生 LM 全部32层、LM final norm | `1e-6 → 6e-5 → 6e-6` |
| `audio_last2` | Whisper 第3、4个 block（含各层内部norm） | `1e-7 → 6e-6 → 6e-7` |
| 冻结 | 音频前端/前两层/独立输出norm/pooler、SEP、文本embedding及绑定lm_head | 不进入optimizer |

两个明确命名的 AdamW 组覆盖全部可训练参数一次，无重叠/遗漏。共用相同的 157 步 warmup 和 cosine 进度，音频组始终为主组的 0.1 倍；warmup 最后一步分别为 6e-5/6e-6，最后真实更新分别为 6e-6/6e-7。

其余配方沿用：全 FP32、无 AMP/TF32/GradScaler；AdamW betas(.9,.95)、eps1e-8、WD.01（包括norm/bias）；dropout0。8张3090 × 每卡microbatch2 × GA8 = GBS128；1epoch/400000行/3125更新/seed1234。GA和DDP同步后，两组所有可训练参数一起进行一次全局 norm clip1，再 optimizer.step，不按组独立裁剪。无activation checkpointing、无KV cache。

相同原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 完整 strict 初始化，继承全部已训练权重，SHA锁定项目既定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。不从冻结版的训练结果或其优化器状态开始。原生32×960/MLP2560/15:5GQA/34111词表/绑定head与发布初始化实现保持。

## 数据与 staging

直接复用已完成的两个目录：

- `data/SamsoneSpeech/stage1_400k_v3`：240000 SWBD ASR + 120000 ParaSpeechCaps Emilia + 40000 DailyTalk回复曝光。
- `data/SamsoneSpeech/stage1_audio_v1`：381227 唯一最终音频，31660770980 字节（29.486391 GiB）。

不重新audit、切片、筛选或抽样。索引逐行关联训练和最终音频映射，核manifest/SHA/引用覆盖/音频stat，直接使用已封存的小写tokens/mask；不在线重新清洗或tokenization。原混排顺序完整消费一次，总长含音频50位置和两SEP最多1024，不截断。DailyTalk仍只有 audio_t + `respond. answer: ` → text_t+1，无历史。loss保持原生答案+EOS shifted CE、microbatch有效token均值再按实际micro/rank平均；分任务loss另按任务有效答案token汇总。

同一次作业内rank0完整原字节复制唯一音频，源流SHA和目标回读SHA均核对，通过后全部rank开始训练。路径为 `/dev/shm/samsone_speech356m_audio_last2_<job-token>`，与冻结版隔离；默认4个I/O线程，无tar。检查逐文件分配块/inode、tmpfs/cgroup可用内存和32GiB训练余量；作业沿用64CPU/256G/8GPU/1node/pdgpu-3090。原音频只读，退出仅按精确root/token清理本作业副本。

CPU预检不做全库音频解码。训练按需SoundFile FP32→每声道16k→mono/右补480000→Whisper，实际解码超过30秒或损坏携draw/task/row/path集体失败，不跳样本/截长音频。每rank默认4个CPU解码线程，最多预取下一更新窗口，与当前计算重叠。

## 梯度与显存验证

新版本在同一次作业内保留原生序列/标签/SEP/EOS/32层因果探针，并对每个任务的最长保留样本执行实际microbatch2前向/反向，检查音频第3、4层、projector、全部LM32层与final norm的非零有限梯度。探针清空grad并恢复RNG，不执行optimizer.step、不改变模型/AdamW/LR，之后再进行正式更新。

每个 `AUDIO_LAST2_BACKWARD_PROBE_PASS` 记录两组梯度norm及CUDA peak_allocated_bytes。fresh时AdamW moments尚未分配，日志明确 `optimizer_moments_materialized=false`；所以该探针验证当前反向峰值，首次真实更新还要承担AdamW moments/DDP等开销，不将探针冒称全程显存保证。解冻层处理pooling前1500位置，不能按只增加约355万参数估计激活开销；仍保留既定micro2/GA8，不自动改批次或降精度。

新版本的未来token扰动因果探针采用与原prefix比较一致的FP32 rtol/atol=1e-4，避免要求CUDA逐位相同；首答案token argmax、labels/SEP/EOS、有限loss和层轨迹仍必须通过。该数值检查不修改模型输出、监督或训练loss，旧冻结版本保持原实现。

## 同步与提交

本地仓库根审阅提交新包同步清单：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_speech_stage1_audio_last2/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated speech stage1 with Whisper last2 and grouped learning rates"
git push
```

远程 RSLAM 仓库根提交：

```bash
git pull --ff-only
bash code/RSmol/run_samsone356m_speech_stage1_audio_last2_3090.sh
```

沿用已有镜像和 `mellow_c8204d8`，CPU preflight成功才提交一次八卡vc。同一作业自动执行staging、探针和正式训练，不额外提交GPU smoke。可选纯预览及仅CPU预检：

```bash
bash code/RSmol/run_samsone356m_speech_stage1_audio_last2_3090.sh --check-args
bash code/RSmol/run_samsone356m_speech_stage1_audio_last2_3090.sh --preflight-only
```

支持与母本相同的 `--data-dir/--audio-dir/--checkpoint/--text-model-dir/--whisper-dir/--output-dir/--index-cache-root/--stage-workers/--loader-workers`。默认独立输出：`outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_<timestamp>/formal/`；日志 `code/RSmol/log/samsone356m_speech_stage1_audio_last2/`，缓存独立。

## 保存、恢复和完成判定

checkpoint schema202/独立route，保存完整模型、两组具名参数库存/AdamW moments、两组next LR、scheduler进度、游标、各rank Python/NumPy/CPU/CUDA RNG及代码/双数据manifest/初始化/环境合同。冻结摘要排除音频后两层，仍逐值核其余冻结参数。拒绝schema201冻结版、组交换/缺moment/错LR或其它路线的完整恢复；只允许本路线原outer root的最新完整未完成checkpoint。

```bash
bash code/RSmol/run_samsone356m_speech_stage1_audio_last2_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

完整快照仍500/1000/1500/2000/2500/3000/3125保存、保留最新4份；恢复不重置优化器、两组学习率、游标或RNG，metrics超出快照前缀先备份再回退。CPU和GPU继续核resume文件内容SHA。

metrics每步持久写、每25步打印，增加 `lr_used_by_group/lr_next_by_group/gradient_group_l2/gradient_group_l2_after_clip`；保留主/分任务loss、实际样本数、数据等待、计算时间、吞吐和全局裁剪前后norm。首步完整角色梯度在 `first_gradient_rank*.json`，模式/可训练参数库存与探针写 `config_audit.json`。

成功要求精确1epoch/400000曝光/3125更新、冻结值不变、最终完整checkpoint重读逐值一致，`training_report.json.status=PASS` 和日志 `TRAINING_PASS`。SUBMITTED/CPU_READY/STAGING_READY/反向探针PASS都不等于正式训练完成。

## 本地验证入口

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_speech_stage1_audio_last2.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

包括真实生产尺寸Whisper4×384/FF1536/6heads/1500位置单样本反向；小尺寸但真实四层Whisper＋32层Llama的CPU/Gloo完整训练与双组恢复；精确冻结范围/梯度图、曲线端点/比例、原数据索引、真实音频前端、staging和Bash提交失败处理。小LM、较短Whisper位置、合成权重数据及conda/vc接口是明确测试夹具；生产权重、CUDA/NCCL八卡显存和收敛须远程验证，测试不冒充远程实跑。

最终 **22/22 项通过，0 跳过，151.23 秒**；测试期间源码身份稳定，100 份母本/共享producer等既有文件保持原字节。双进程恢复前精确核对模型、两组AdamW和各rank RNG；续训与连续训练在FP32 rtol1e-5/atol1e-8内一致。数值探针另测3.27e-5漂移可过、.01改变及NaN拒绝。报告见 `audit_reports/samsone356m_speech_stage1_audio_last2_validation.json` 和 `audit_reports/samsone356m_speech_stage1_audio_last2_delivery.json`。
