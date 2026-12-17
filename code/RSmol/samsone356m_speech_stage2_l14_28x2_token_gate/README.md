# Samsone356M Speech Stage 2：L14–28 两遍与逐 token 标量 gate

从 `samsone356m_speech_stage2_cot` 复制隔离，参考既有 `samsone356m_s2_l14_25x3_concat_gate` 的共享层接管方式。新实现、入口、索引缓存、日志、staging 和 checkpoint route 均独立。160 份母本及共享依赖原字节保护，见 `parent_sources.json`。本地 Windows 仅有代码；用户通过 GitHub 同步到远程 Linux 后读取生产数据、权重并提交训练。

## 循环和融合

```text
L1–13 → [共享 L14–28 → shared token gate] × 2 → L29–32 → final norm → lm_head
```

L14–28 总共执行两遍，不是额外两遍；32 个物理层对应 47 次层调用。原层对象和 Parameter 对象不复制，第二遍继续使用相同参数；final norm 只调用一次。两遍使用相同 token 位置和原生 RoPE/因果 mask，不增加序列长度。

设该遍输入为 x，15 层 Core 的当前输出为 u：

```text
g = sigmoid(Linear(u))                 # [B,T,960] → [B,T,1]
h = g * u + (1 - g) * x               # 标量沿960个hidden通道广播
```

只将当前 Core 输出 u 输入 gate，不拼接 x。**两遍结束后都融合，包括第一遍**；两遍共享同一个 Linear(960,1)。weight 全零、bias=-2，初始每个 token 的 g≈0.119202922；新增961个参数。x/u均不detach，梯度完整流过两次共享调用并累加，不额外除2，无中间监督/辅助loss或新增norm。虽然全部原权重保持，初始前向因循环及融合而与单遍baseline不同。

严格继承 Stage1 后才安装循环和新 gate，不调用 post_init 重置继承权重。当前实现固定 Transformers 4.54.1。训练和生成均禁用 KV cache / activation checkpointing；结束诊断显式逐步重算完整前缀。未来增量缓存需按47次逻辑调用管理，不能直接使用原32层缓存。

## 输入和全量数据

```text
输入：[SEP][audio50][SEP]think and respond. answer:
监督：<think>{完整reasoning}</think><answer>{完整response}</answer>[EOS0]
```

prompt 精确为 `think and respond. answer: `，末尾一个空格，原生 pruned tokenizer 为7个 token。保持小写及现有34111词表；四个标签是普通文本，不扩词表，不训练embedding/head。完整CoT、标签、回复及唯一EOS0参与监督；音频、prompt、padding不监督。

| 数据集 | 每轮行数 | 三轮曝光 |
| --- | ---: | ---: |
| EmotionCOT | 17840 | 53520 |
| HumanSpeech_en | 27006 | 81018 |
| LIME | 120549 | 361647 |
| 合计 | 165395 | 496185 |

默认文本目录：`/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/samsone356m_cot_text_1024_v1`。默认音频目录：`/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1`。复用已准备的165276个唯一FLAC，总13505246495字节（12.577741GiB）；不重新拆Parquet或制作tar。

CPU准入核原视图/资产封存SHA、tokenizer、全目标token与mask、引用覆盖及音频stat；从原 `post_audio_tokens[prompt_tokens:]` 原样取完整目标IDs，只替换固定prompt。instruction/transcript不输入模型，instruction仅溯源。原已排除的 `HumanSpeech_en:humanspeech_82824` 不补回。

新总长度按52+prompt7+完整target含EOS检查≤1024，复用metadata检查0<duration≤30秒。CPU不打开或解码音频、不重复全库时长审计；异常写 `admission_report.json` 明确阻断，不静默删行或截断。新的封存索引缓存独立。每轮合并三集，按seed1234+epoch确定性全局shuffle，不重配比/重抽样/去重监督；每轮尾19条保留，不补样本或丢尾。

## 初始化来源

首次训练默认从同一 Stage1 最终权重开始：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt
```

不是从单遍 Stage2 已训练结果开始。先校验schema202、原audio_last2路线、step3125/cursor[1,0]、完整来源recipe/geometry/scheduler/合同SHA、具名库存、FP32有限张量、冻结值与embedding/head绑定，再strict逐值继承全部已学得Whisper后两层/projector/LM/norm。随后才增加gate；本阶段新建AdamW/scheduler/RNG，不恢复Stage1训练状态。

发布参考仍为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256固定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，只用于原生构造及冻结参照；不会把已学得可训练权重恢复成发布值。源Stage1和发布参考均绑定bytes/SHA到GPU，挂载别名不改变内容身份。原发布构造源码与母本逐字节相同。

## 训练设置

| 组 | 可训练范围 | 初始 → 峰值 → 末尾 LR |
| --- | --- | --- |
| main | projector、LM32层及final norm | `1e-6 → 2e-5 → 2e-6` |
| audio_last2 | Whisper索引2/3（第3/4层，含内部norm） | `1e-7 → 2e-6 → 2e-7` |
| gate | 共享Linear的weight及bias | `1e-6 → 8e-5 → 4e-6` |

- 3epochs，8GPU×micro2×GA8=GBS128；1293更新/轮，总3879，warmup194步。三组独立warmup+cosine全程连续，epoch边界不重启。
- FP32，无AMP/TF32/GradScaler；dropout和LayerDrop均0。原生32×960、MLP2560、15:5 GQA、34111绑定词表不变。
- 冻结Whisper卷积/位置embedding/前两层/独立输出LayerNorm/pooler、SEP和绑定embedding/head；冻结模块仍保持所需梯度传递。
- AdamW betas(.9,.95)、eps1e-8、WD.01，沿母本包含norm和bias，gate bias也采用相同WD。三组精确覆盖全部可训练参数且不重复。
- GA/DDP后全部训练参数统一global clip1，再step。原生loss为每micro有效目标token均值，再平均实际micro/活跃rank；不是全GBS统一token均值。无gate辅助loss。
- 保存500/1000/1293/1500/2000/2500/2586/3000/3500/3879，保留最新4份。

## 节点staging和监控

同一次八卡作业内先将所有唯一FLAC复制到独立 `/dev/shm/samsone_speech356m_token_gate_<token>`；检查源流SHA、目标回读SHA、源前后stat、块/inode/tmpfs/cgroup预算及32GiB训练余量，再开始探针和训练。退出先回收预取/解码线程，仅按owner/token清理本次副本。资源保持pdgpu-3090/单节点8GPU64CPU256G，原镜像和mellow_c8204d8，无tar。

正常训练SoundFile FP32→各声道16k→mono/右补480000→Whisper。实际解码损坏或>30秒集体报错，不跳行或裁剪。每rank默认4线程，有界预取下一optimizer window。循环多执行15层且保留反向图，显存和计算成本增加；不自动改变micro2/GA8/精度。

节点先核真实labels/SEP/EOS、47层轨迹、两次gate和因果关系，再做每集最长样本实际micro2反向及全部训练角色梯度探针，记录峰值。该探针不step，fresh optimizer moments尚未分配；它不保证完整训练显存，八卡生产显存/吞吐仍需远程实测。

每步metrics记录三组LR/梯度norm、global clip前后、各集loss/token/曝光、等待/计算/吞吐。**两遍分别记录gate有效token数、均值/标准差/min/max、g<0.05和g>0.95比例**，跨rank/micro汇总；范围含音频、SEP、prompt和答案，排除padding与空rank占位样本。

结束每集取1条训练样本，仅用59位置音频+固定prompt自由生成：greedy/EOS0/max_new_tokens256，显式完整前缀重算，不用HF generate或KV cache。`generation_sanity.json`保留实际输出、EOS/预算耗尽、标签完整和解析回复，不强修格式。这是训练样本sanity，不是留出集评测。

## 同步和正式提交

本地仓库根，由用户审阅后执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated speech stage2 shared L14-28x2 token gate training"
git push
```

远程RSLAM仓库根：

```bash
git pull --ff-only
bash code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh
```

CPU完整准入通过后只提交1个八卡作业。首次无需传checkpoint参数，默认已绑定Stage1 step3125；首次不要传 `--resume-checkpoint`。

可选预览/CPU准入（均不提交GPU）：

```bash
bash code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh --check-args
bash code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh --preflight-only
```

支持 `--data-dir/--audio-dir/--checkpoint/--base-checkpoint/--text-model-dir/--whisper-dir/--output-dir/--index-cache-root/--stage-workers/--loader-workers`。默认输出：

```text
outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_<timestamp>/formal/
```

JOB/准入日志在 `code/RSmol/log/samsone356m_speech_stage2_l14_28x2_token_gate/`。

## 中断恢复和完成标准

新schema204/独立route保存全部模型（含学得gate）、三组具名AdamW moments、三组nextLR、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG，以及代码/数据/来源/环境合同。仅同一outer root最新完整未完成快照能full-resume；拒绝单遍Stage2 schema203和Stage1 schema202，不重置gate、moment、LR或shuffle。恢复前备份并回退超出checkpoint的metrics前缀，重新staging。

```bash
bash code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh \
  --resume-checkpoint /absolute/this_token_gate_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

最终必须3轮逐样本覆盖、3879更新/496185曝光、冻结值保持、最后 `model--step-3879.ckpt` 完整重读逐值一致，才写 `training_report.json.status=PASS` / `TRAINING_PASS`。提交成功、staging成功不等于训练完成；生成质量另行评测。

## 本地验证及边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_speech_stage2_l14_28x2_token_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验收使用真实native32小宽Llama和四层小Whisper、完整34111 tokenizer、合成AURAL Parquet→FLAC导出/文本视图/新索引与实际SoundFile/Whisper前端。独立公式核当前输出标量gate、两次融合、47层前向及完整梯度；验证继承参数对象/值和绑定head保持、961参数生产宽度gate、三LR端点、因果性/全角色梯度和真实无cache greedy前缀参考。

双Gloo rank实际执行GA8三轮、单真实样本空rank尾批及轮内/轮边界恢复，核模型、三组AdamW、各rank RNG精确恢复，续训结果在FP32 rtol1e-5/atol1e-8内一致；逐步gate有效token数核对真实样本总长。Bash入口覆盖CPU失败零提交、单次八卡提交和失败清理。生产来源构造、小音频模块及conda-vc是明确夹具；生成格式helper中的脚本化token不代表实际模型生成质量。未读取远程生产checkpoint/音频、运行CUDA/NCCL或提交真实GPU作业；测试适配不进入生产。

最终本地 **20/20通过、0跳过**，测试主体185.443秒、含验证入口192.462秒，源码身份稳定、160份保护文件不变。最终结果及代码身份见 `audit_reports/samsone356m_speech_stage2_l14_28x2_token_gate_validation.json`；交付完整性见同前缀 `delivery.json`。旧单遍Stage2及concat gate实现保持原字节；本实现不自动git暂存/commit/push、安装依赖或提交远程作业。
