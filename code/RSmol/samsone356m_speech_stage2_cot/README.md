# Samsone356M Speech Stage 2：完整 CoT 和最终回复

从 `samsone356m_speech_stage1_audio_last2` 复制隔离训练、staging、Whisper 后两层与具名双组 AdamW/恢复设施，接入 AURAL 三数据集及新的 Stage2 初始化/三轮合同。母本、共享 vendor 和原数据准备代码保持原字节，摘要见 `parent_sources.json`。本地 Windows 代码经用户 GitHub 同步，生产权重、数据和 GPU 在远程 Linux；本实现不自动 git 提交/push、安装包或实际提交 GPU。

## 输入和监督

```text
输入：[SEP][audio50][SEP]think and respond. answer:
目标：<think>{完整规范化reasoning}</think><answer>{完整规范化response}</answer>[EOS0]
```

prompt 精确为小写 `think and respond. answer: `（末尾保留一个空格），原 tokenizer 为 7 个 token。标签使用 `<think>`，不是 `<thnik>`，均为现有34111裁剪词表中的普通文本，不新增special token，不改embedding/head。完整CoT、回复、四个起止标签和唯一EOS0参与监督，音频/prompt/padding全部mask；prompt与target分别tokenize的原生边界保持。

直接读取已经通过的旧视图中的 `post_audio_tokens[prompt_tokens:]`，原样保留全部目标IDs；新索引只替换旧instruction prompt、重建连续response mask和总长度。源normalized reasoning/response及原target逐值检查闭合格式、lowercase、完整EOS；不在线再次规范化、分词CoT或缩短回复。instruction/transcript不进入模型；instruction仅溯源保存。旧封存视图与音频资产不修改。

## 数据和准入

| 数据集 | 每轮行数 | 三轮曝光 |
| --- | ---: | ---: |
| EmotionCOT | 17840 | 53520 |
| HumanSpeech_en | 27006 | 81018 |
| LIME | 120549 | 361647 |
| 合计 | 165395 | 496185 |

默认文本目录 `/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/samsone356m_cot_text_1024_v1`，音频目录 `/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1`。复用原165276个唯一16kHz/mono/16bit FLAC，13505246495字节（12.577741GiB），不重新拆Parquet/复制持久音频/生成tar。原日语回复 `HumanSpeech_en:humanspeech_82824` 继续使用旧视图的排除结果，不补回。

CPU索引检查资产/视图manifest与metadata SHA、tokenizer绑定、引用覆盖、全目标tokens/mask、固定prompt和音频stat。新prompt之后按52+prompt7+完整target含EOS重算1024上限；同时读取已保存duration，检查0<duration≤30秒。此阶段不打开音频内容、不重新解码、读取Parquet或运行全库时长审计。

如出现新超长或metadata>30秒，保存building目录的 `admission_report.json`，携样例和计数明确阻断训练；不静默筛掉记录、截断或改变165395全量合同。通过后 `index.json` 封存records/offsets/唯一staging文件表与准入报告；缓存与Stage1隔离，后续GPU节点按同一seal复核。

每轮对全部三数据集合并后的行做确定性 `seed+epoch` 全局shuffle，完整保留原监督行和共享音频不同目标，不额外重采样/配比/文本去重。每轮尾19条全部保留，不padding补样本或drop_last；尾更新各rank实际3/3/3/2/2/2/2/2条，空micro不计入监督分母。

## 指定Stage1权重起点

默认Stage1 checkpoint固定为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt
```

完整strict继承其学得Whisper第3、4层、projector、LM32、各norm及全部模型状态。来源校验schema202、audio_last2路线、step3125/cursor[1,0]/1epoch完整geometry、Stage1 recipe/scheduler、contract自身SHA、具名参数库存、FP32有限张量/shape、绑定embed-head一致与冻结checksum；加载后全部模型tensor逐值相同。

原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 仍作为构造/冻结参考，SHA锁既定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`；先strict构造发布原模型，再验证冻结值并覆盖Stage1全部学得参数，不把新权重误拒成“发布SHA不同”，也不保留发布模型中的旧projector/LM值。原发布构造代码沿用母本。

这是Stage2新任务初始化：不恢复Stage1 optimizer/moments/scheduler/RNG。读取完整checkpoint载荷本身仍有I/O，但只将模型state加载到训练对象，不构造来源optimizer或恢复来源训练状态。Stage2创建自己的AdamW/学习率与seed。源Stage1与base release的bytes/SHA绑定CPU到GPU，挂载别名不参与内容身份；不扫描Stage1训练数据或重跑旧音频准备。

## 训练配方

| 项目 | Stage2设置 |
| --- | --- |
| 架构/精度 | 原生32×960、15:5GQA、MLP2560、34111绑定词表；全FP32、无AMP/TF32/GradScaler/activation checkpointing |
| 可训练 | projector、全部LM32层及final norm、Whisper索引2/3（第3/4层，含内部norm） |
| 冻结 | Whisper卷积/位置embedding/前两层/独立输出LayerNorm/pooler；SEP、文本embedding及绑定lm_head |
| Main LR | `1e-6 → 2e-5 → 2e-6` |
| Audio-last2 LR | `1e-7 → 2e-6 → 2e-7`，始终主组的0.1倍 |
| 调度 | 全3epoch连续，ceil5%warmup后cosine；不在epoch边界重启 |
| AdamW | betas(.9,.95)、eps1e-8、WD.01（保持含norm/bias）；两个具名组完整覆盖可训练参数 |
| Dropout/clip | 所有dropout/LayerDrop0；GA和DDP同步后全部可训练参数合并一次全局clip1，再optimizer.step |
| 批次 | 单节点8GPU × microbatch2 × GA8 = GBS128；seed1234 |
| 轮数/更新 | 3epochs，1293更新/轮，共3879，194步warmup，总496185曝光 |
| 上限 | 含audio50+SEP2总长1024；动态右padding，不截断目标 |

主loss沿用原生HF完整目标shifted CE：每microbatch有效目标token均值，再平均实际microbatch/活跃rank；不改为全GBS统一token归一。EmotionCOT/HumanSpeech_en/LIME各自loss另按本数据集有效目标token数汇总，用于监控；两种平均口径在日志中区分。

完整checkpoint保存步为500/1000/1293/1500/2000/2500/2586/3000/3500/3879，保留最新4份。所有计数动态从通过的165395行和配置推导；生产入口拒绝错数据量或其它几何。

## 节点staging、前端与探针

同一次八卡作业内，rank0按去重FLAC文件清单有界I/O复制到 `/dev/shm/samsone_speech356m_stage2_cot_<token>`，核源流和目标回读SHA、源前后stat；文件与引用总数/bytes正确后全rank进入训练。检查分配块/inode/tmpfs/cgroup内存，并保留32GiB给训练/索引等；资源沿用64CPU/256G/8GPU/1node/pdgpu-3090。无tar，源资产只读，退出只清理精确root/token拥有的副本。编码音频12.578GiB不等于总内存需求。

训练按需SoundFileFP32→每声道16k→mono/右补480000→Whisper，实际解码>30秒或损坏显式集体失败，不跳行/静默裁剪。每rank默认4个解码线程，最多预取下一optimizer window，与当前GPU计算重叠。先回收线程再清理staging。源读取绑定不锁跨节点device/inode。

同一作业内对每数据集首条/最长完整目标做原生labels/SEP/EOS/因果探针，并执行实际micro2反向/两音频层+LM32+projector梯度检查，记录CUDA峰值。探针不step、不改模型/moments/LR，恢复RNG；fresh时AdamW moments尚未分配，不能把该反向峰值当整个训练显存保证。无需另提GPU smoke。

结束前每集取一条训练样本做固定prompt自由生成诊断，生成输入仅59位置原生prefix，绝不输入目标CoT/答案。greedy、EOS0、max_new_tokens256，超过旧100上限；记录实际输出、EOS/预算耗尽、`markers_complete`和可解析回复，保留输出不强修标签。格式情况是训练样本诊断，不是留出集准确率，也不以是否学会格式代替数值训练完成判断。报告存 `generation_sanity.json`，会写入最终training_report。CPU-DDP测试明确跳过生产结束生成，生成helper另有有/无闭合标签与无目标泄漏测试。

## 同步与正式提交

本地仓库根由用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_speech_stage2_cot/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M stage2 full CoT training from stage1 checkpoint"
git push
```

远程RSLAM仓库根正式提交：

```bash
git pull --ff-only
bash code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh
```

CPU完整metadata/index/模型来源预检通过后只提交1个八卡vc作业，沿用原镜像和 `mellow_c8204d8`。第一次不要带Stage1的 `--resume-checkpoint`；指定Stage1起点已在默认 `--checkpoint` 中。

可选纯预览与CPU-only：

```bash
bash code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh --check-args
bash code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh --preflight-only
```

支持 `--data-dir`（旧AURAL文本视图）、`--audio-dir`（已拆FLAC资产）、`--checkpoint`（完整Stage1最终模型）、`--base-checkpoint`（发布冻结参考）、`--text-model-dir/--whisper-dir/--output-dir/--index-cache-root/--stage-workers/--loader-workers`。路径带空格有完整引用。默认独立输出 `outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_<timestamp>/formal/`，JOB/admission日志 `code/RSmol/log/samsone356m_speech_stage2_cot/`。

## 完整恢复与成功标准

Stage2 schema203/独立route，保存全模型、两组具名AdamW moments、连续scheduler/两组nextLR、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG、Stage1来源和base冻结参考、数据/索引/代码/环境合同。仅本路线原outer root最新完整未完成快照可恢复，拒绝schema202 Stage1/错组/错LR/旧数据。恢复重新staging但不重置优化器、模型、LR、RNG或shuffle进度；metrics超出checkpoint前缀先备份回退。

```bash
bash code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh \
  --resume-checkpoint /absolute/stage2_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

每步metrics记录主/各集loss、token/曝光数、两组LR、裁剪前后norm与分组norm、数据等待/计算/吞吐/local模式，每25步打印。每rank每epoch保存覆盖摘要。最终必须3轮精确覆盖、3879更新/496185曝光、冻结保持及完整最后checkpoint逐值重读通过，才写 `training_report.json.status=PASS` / `TRAINING_PASS`。SUBMITTED/CPU_READY/STAGING_READY不代表训练完成；实际收敛以日志和后续独立评测判断。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_speech_stage2_cot.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

真实合成AURAL Parquet导出/文本视图/固定prompt索引、FLAC解码/Whisper前端，源目标tokens逐值保持和长度/时长阻断；Stage1 schema202模型所有值继承与冻结/tie拒绝、新建optimizer；真实32层小Llama+四层小Whisper原生反向、双Gloo GA8三轮含单行尾批/轮内与轮边界完整恢复；Bash单次提交/CPU失败零提交/退出清理。小模型/合成生产来源及conda-vc接口为明确夹具，本地不加载远程实际checkpoint或运行CUDA/NCCL八卡显存/收敛。测试入口的既有torchaudio CPU ABI适配不进入生产代码。

最终本地 **15/15通过、0跳过，137.592秒**；测试期间源码身份稳定，118份母本/共享producer等既有文件原字节保持。双进程恢复前模型、具名AdamW和各rank RNG逐值核对，继续训练与连续结果在FP32 rtol1e-5/atol1e-8内一致。少量生成helper用明确脚本化token输出测试闭合标签/不闭合标签和59位置无目标泄漏，不把该脚本化内容称为模型真实生成质量。验收报告 `audit_reports/samsone356m_speech_stage2_cot_validation.json`，交付检查 `audit_reports/samsone356m_speech_stage2_cot_delivery.json`。
