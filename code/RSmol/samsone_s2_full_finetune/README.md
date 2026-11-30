# Samsone134M → S2：FP32 projector + 30层LM，冻结embedding，2 epochs

独立入口 `code/RSmol/run_samsone_s2_full_finetune_3090.sh`。本地 Windows 修改代码，经 GitHub 同步到远程 Linux；生产数据、权重和训练输出留在远程。参考 Mizar S3 全量微调的提交、后台原音频复制、完整状态保存和恢复方式，模型与序列采用 Samsone 原生实现。现有 Mizar、Samsone 推理/评测/分析、S2 准备代码不变。

## 固定训练配置

| 项目 | 配置 |
|---|---|
| 初始化 | `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt` 完整严格加载，再以FP32训练 |
| 冻结 | Whisper音频编码器和pooling始终eval；独立学习SEP、文本embedding及其绑定的输出head权重固定初始化值 |
| 训练 | 完整projector、文本模型30层及final norm；保持原生embedding/head权重绑定 |
| 原生模型 | Whisper-tiny → 50×384 → NonLinearProjector(384,576)，dropout=0.5 → 原30层LM/34111词表 |
| 精度 | 参数/前向/梯度/AdamW moments均FP32；无autocast/BF16/FP16/TF32/GradScaler |
| 优化器 | AdamW，所有可训练参数统一LR和weight_decay=0.01；betas=(0.9,0.999)，eps=1e-8，amsgrad=false，maximize=false；其余开关为原生默认 |
| LR | max=2e-5，min=1e-6；前ceil(总更新×5%)线性warmup，从min到max；之后cosine，最后实际更新使用min |
| epochs | 2，每轮全manifest确定性打乱，seed1234；尾批保留，无重复补齐/丢弃/重采样 |
| batch | 8 GPU × microbatch4 × GA4 = GBS128；不足完整批时使用实际GA/活跃rank |
| 其他 | 无梯度裁剪/GradNormTracker、无KV cache、无gradient checkpointing |
| 资源 | pdgpu-3090 / 8 GPU / 64 CPU / 256G / 1 node；已有mellow_c8204d8和原镜像 |

原checkpoint文件名含bf16不代表本次使用BF16训练。加载时逐值验证其BF16→FP32转换，训练中强制FP32。按用户最新补充冻结文本embedding，与原生冻结配置一致。embedding与输出head共享同一参数，因此两者均冻结，不拆开权重绑定；这份参数不进入AdamW，包含所有state_dict别名的冻结指纹在保存/恢复时检查。SEP是独立参数，按“只训练projector和文本模型”的要求冻结。

## 数据与原生序列

默认数据目录：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`。

只接受已发布的v2 `manifest.json`、原 `train.json` 和按sample_key的 `audio_path_map.json`。CPU预检验证完整seal/产物/映射/文件stat，构建只读、带seal的token与音频路径索引；不逐文件打开/解码音频。不使用原Mizar固定来源数量或S3池大小。远程S2是否生成完成须由预检确认；不存在/未完成就报错，不回退其他数据集。

监督来自保留的原S2 input/完整answer，metadata不改写。运行时使用复制的原生QATextDataset和原生文本预处理（lowercase、原生空白/ASCII/重复符号规则），空system prompt，精确 ` answer: `。题面与 `answer + <|endoftext|>` 分别tokenize后拼接，再映射34111词表；完整答案保留字母、括号和选项正文，不用分析实验的裸字母目标。

直接调用未修改的 `samsone_stage1/vendor/samsone/models/multimodal/audio_lm.py` 原生训练forward：

```text
[learned SEP][audio50][learned SEP][prompt + " answer: "][complete answer][EOS]
 0            1..50    51           52..
```

按原生训练动态右padding、真实attention mask；音频/SEP/题面/padding的labels=-100，仅完整answer和最后EOS监督。EOS和PAD虽均为0，但通过位置mask区分，EOS不会被忽略。原生HF shifted CE按每microbatch有效答案token求均值，再按实际microbatch及活跃rank求均值，与参考trainer一致。尾部空rank只用零loss上下文参与DDP，不消耗或统计训练行。

上限500包含音频和两个SEP；索引阶段超过上限或词表缺失直接报错，禁止静默截断。native_sources.json记录原生文本源文件及唯一namespace import适配；数值序列拼接不重写。

音频按sample_key查真实单原录音；AVQA旧chunk1/2仅作溯源。训练按需SoundFile FP32解码→逐声道16k重采样→原生mono→首30秒或右补零480000→原生Whisper特征。不恢复逐文件解码审计，不生成预处理音频或encoder特征缓存。坏音频记录sample_key/行号/实际路径并全rank失败，不跳过、不随机替换。

设最终N条，steps_per_epoch=ceil(N/128)，total_steps=2×ceil(N/128)，warmup_steps=ceil(total_steps×0.05)。预检打印实际N、尾批、更新数及保存位置，索引记录各来源计数；跨epoch不重启LR。

2026-11-30用户回传远程 `S2_DATASET_PASS`：保留272,824，排除17,128，decode_status=NOT_CHECKED、audio_content_read=false。保留来源：AVQA26,509、AudioCaps49,486、Clotho1,991、CompA-R48,045、LP-MusicCaps-MTT7,871、MusicCaps631、SpeechCraft113,975、TACOS24,316。此集合对应每epoch2,132步、两轮4,264步、warmup214步，每轮最后56条；保存step1066/2132/3198/4264，最终文件为 `model--step-4264.ckpt`。代码仍从实际seal动态计算，不把回传数写成额外准入门槛。

## 同步与正式提交

本地由用户提交推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_full_finetune/sync_files.txt
git diff --cached --stat
git commit -m "Add FP32 Samsone S2 finetuning with frozen text embeddings"
git push
```

远程仓库根目录运行。参数预览不读取权重/数据，不激活conda，不提交GPU：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_full_finetune_3090.sh --check-args
```

只执行完整CPU预检（metadata/index、完整初始化权重严格加载、tokenizer/模型配置、恢复状态）：

```bash
bash code/RSmol/run_samsone_s2_full_finetune_3090.sh --preflight-only
```

正式训练，内部先CPU预检，成功后只提交一次8卡作业：

```bash
bash code/RSmol/run_samsone_s2_full_finetune_3090.sh
```

指定独立输出和数据目录：

```bash
bash code/RSmol/run_samsone_s2_full_finetune_3090.sh \
  --data-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone_s2_fp32_run1
```

支持 `--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--index-cache-root`、`--stage-workers`、`--loader-workers`。Whisper默认随代码的官方配置，不需要额外基础权重。GPU模型值全部来自完整Samsone checkpoint。Miniconda覆盖沿用 `RSMOL_CONDA_BASE` / `MELLOW_CONDA_BASE`，不自动安装或联网下载依赖。

2026-11-30 GPU-node admission修复：旧代码把封存音频的device/inode当作跨节点身份，CloudStor不同挂载可能误报retained audio identity changed。现沿用Mizar S3原字节复制的大小/mtime检查方式，已发布音频在CPU/GPU核验及复制前后均要求存在、普通非空、bytes和mtime_ns一致；device/inode只保留溯源。复制前后同一节点仍比较完整stat，防止复制时文件被替换。大小/mtime真有差异会打印具体字段及expected/actual，不增加音频内容hash或解码审计。既有v2 manifest无需重建；更新代码后运行常规入口，会按新代码身份生成索引并使用默认新时间戳输出。本次报错发生在模型加载/optimizer更新之前，不使用--resume-checkpoint重提，不复用失败输出目录。

与已跑通Mizar S3入口一致，在torchrun之前创建formal目录；rank的早期失败报告也会自行创建父目录。如果输出I/O连诊断都无法写入，仅在stderr补充写入错误并重新抛出原训练异常，避免二次FileNotFoundError覆盖根因。

## 保存、恢复、输出

默认输出：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`。

保存总更新进度25%、50%、75%、100%的完整checkpoint（相当于约0.5/1/1.5/2epochs），保留最新4份。文件名 `checkpoints/model--step-<实际step>.ckpt`，不硬编码旧1066。包含原生audio_lm.*完整模型、具名优化器清单/AdamW moments、scheduler位置、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG、数据/index/初始化/配置/环境/本路线代码身份。全checkpoint也可由现有Samsone weights_only加载器读取，不混入不安全的NumPy对象。

中断后从最新完整checkpoint恢复，自动使用原outer root：

```bash
bash code/RSmol/run_samsone_s2_full_finetune_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

拒绝不同配方/数据/初始化/源码/环境、非FP32、错游标、缺moments/RNG、别名冲突、冻结参数改变，以及有更新完整checkpoint的旧恢复点。恢复前备份并截回checkpoint之后的metrics；坏完整行拒绝，未写完末行可回退。正式输出锁避免并发，fresh要求新空目录。SHA用于本次训练与续训配对，不设置Samsone旧训练源码准入门槛。

作业内按唯一真实路径后台复制原始字节到本作业 `/dev/shm/samsone_s2_ft_*`，容量须覆盖全部唯一原音频并预留32GiB，受tmpfs和cgroup共同限制。复制期间立即用共享源文件训练；全文件复制成功后各rank在同一optimizer边界切换本地文件。只复制原始字节，不解码审计。退出回收producer并只清理本作业所有权匹配目录。

主要输出：admission JSON与GPU日志在 `code/RSmol/log/samsone_s2_full_finetune/`；formal目录含config_audit、attempt配置、trainable_params、首轮梯度审计、逐步metrics、每epoch/rank覆盖报告、checkpoints和最终training_report。GPU作业内先执行每个保留来源的一条真实音频原生labels/SEP/EOS、30层轨迹、训练/推理prefix和未来答案因果隔离探针，不新增单独smoke作业。只有最终 `training_report.json` 的PASS及完整两轮覆盖/最终checkpoint重载通过才表示训练完成；READY_FOR_GPU或Submitted不表示训练成功。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_full_finetune.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

真实FP32原生30层小Llama/projector/完整34111词表、原生序列/loss/梯度、真实SoundFile/重采样、sealed S2索引、尾批采样、完整checkpoint与双进程CPU Gloo生产训练循环/中断恢复。音频encoder和特征在小模型训练测试中为明确夹具，原有stage1真实前端/加载等回归也执行。Windows双进程直接设置rank env绕开当地Torch elastic缺libuv；生产Linux torchrun保持原样。本地既有Torch/torchaudio ABI适配仅存在于显式测试进程，生产无适配。

报告 `audit_reports/samsone_s2_full_finetune_validation.json` 保留失败历史。本地验收不证明远程生产checkpoint、CUDA/NCCL、3090显存/吞吐或训练收敛已通过。训练不创建新验证集，不自动运行评测；完成checkpoint可另接现有Samsone评测。

当前和历史验收结果分别记录于报告，冻结embedding补充后的验收同时检查共享head无梯度、未进入optimizer且权重不变，并拒绝恢复时embedding/head被改动。两个真实Gloo进程运行完整生产训练循环，9条两轮/8+1尾批及空rank、step1中断后恢复，对照最终模型与AdamW状态。全量本地参考S2按实际原生文本处理及词表/EOS/长度检查。远程manifest的272,824条为用户回传发布结果；本地未读取该生产集合或执行GPU训练。

冻结embedding后的最终34/34项CPU回归通过，无skip；含本路线13项和原stage1的21项。完整参考S2的289,952条原生文本序列最长219tokens。13份Python3.10语法、2个入口与README五块Bash语法、87项同步清单检查通过。

跨挂载修复后37/37项训练回归通过（本路线16项+原stage1的21项），另外35/35项stat-only数据回归通过，无skip。双进程完整训练/step1中断恢复夹具在每节点注入不同device/inode，实际执行生产准入与最终核验且恢复后模型/AdamW逐值相同；复制过程同节点文件替换拒绝、早期报告建目录、诊断写入失败不覆盖原异常均通过。Windows测试日志解码及mock恢复环境的中间夹具故障已修正并保留记录。远程此次报错在GPU准入、模型加载和更新前，不是远程训练PASS；仍需用户同步后重提确认。
