# Samsone356M Frozen Adapter：四卡直读共享存储

本目录由 `samsone356m_s2_l14_25x3_frozen_adapter` 复制隔离，原八卡 staging 路线保持。新增独立提交入口、数据读取方式、资源配置、输出和训练合同。本地 Windows 修改核心代码，经 GitHub 同步；权重、封存数据、源音频和训练输出在远程 Linux。

## 资源与训练配方

| 项目 | 本路线 |
|---|---|
| GPU | pdgpu-3090，4×3090，单节点 |
| CPU / 主存 | 32 CPU /128G |
| batch | 每卡micro2 ×GA8 ×4＝GBS64 |
| 轮数 /seed | 3 epochs /1234 |
| 原模型参数 | 全部冻结，原可训练数0 |
| 新增可训练参数 | 11,561,477＝11.561477M |
| LR | max1e-4 /min5e-6；ceil5% min→max warmup，再cosine至最后真实更新min |
| optimizer | AdamW(.9,.999)，eps1e-8；新增矩阵WD.01，gate/norm/bias WD0；两组LR相同 |
| 精度 | 参数/前向/梯度/moments全FP32；无AMP/TF32/scaler/cache/gradient checkpointing |
| 梯度裁剪 | GA/DDP归约后只对新增参数clip全局norm1.0 |
| 音频读取 | 全程 `shared_direct`，不做音频staging |

原32个物理LM层、全部原权重和Parameter对象保留：L1–13一次→共享L14–25三遍→L26–32一次，56次block，final norm一次，三遍完整BPTT。原Whisper/projector/SEP/LM/norm/embedding/绑定head全部冻结，原模块eval，原projector dropout关闭。core/coda保持输入反向图。

架构与八卡版本保持：Whisper第1–4个block原始输出（final LN前）按同10帧窗口池化150位置；每层独立Linear384→384再RMSNorm；上一遍文本经Norm_s和Linear960→4+bias，四个独立sigmoid逐token加权，无聚合后norm。共享Cross Attention内部384维、6头，输出960；逐query融合K/V通过线性分配优化，唯一softmax。第2/3遍共享文本FFN读取concat(Ns(上一遍L25文本),Nh(H13文本))，SwiGLU1920→384→960输出回注残差；每额外遍独立960维state/FFN/audio门控向量，保留文本入口原版RMSMatch。

音频第1遍alpha*A13+(1-alpha)*P_in(Ain)，第2/3遍alpha*P_loop(上一遍L25音频)+(1-alpha)*P_in(Ain)。两个独立960→960 projector单位阵初始化，共享scalar sigmoid alpha初值.9。两枚SEP不参与projector/alpha/mixer，每次core入口恢复H13 SEP。12个text-only rank128 mixer在第2/3遍每个core层前读取上一遍最终L25文本。core七投影q/k/v/o/gate/up/down LoRA rank16/alpha32/dropout0，三遍全序列启用且共享A/B。门控零初始化，LoRA A非零/B零，分支首步零梯度正常、缺失/非finite梯度拒绝。

参数库存不变：Whisper591360、depth head3844、CA1032192、文本FFN1843200、entry norms/gates7680、mixers2983680、音频projector/alpha1843201、LoRA3256320。三遍共享参数不乘三；运行时audit和optimizer双重限制原参数不可训练。

## 直读路径与校验

计算节点直接读取 `/hpc_stor03/...` 的共享源文件，登录节点用于预检/提交，不转发音频，也不在登录节点执行GPU训练。计算节点容器必须能访问与登录节点相同的源路径；无法访问时明确报错，不自动更换数据源。

只读复用 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，原S2 StrongAC直接答案＋AVQA，拒绝merged weak/CoT。不重建封存manifest或补回剔除行。CPU预检核对seal/元数据/路径/stat，不解码全库音频。文本索引缓存仅含元数据、tokens和源路径，仍保留。

每rank使用4个loader线程（`--loader-workers`可调整），按当前GA窗口读取原始音频、解码并提取特征；不预加载整库。解码前后核对封存bytes/mtime，并比较本节点前后完整stat，接受跨挂载device/inode差异，拒绝读取中替换。坏音频、路径不可访问或文件变化带sample_key/row/path全rank失败，不跳过样本。

本包不包含staging模块。训练不启动复制线程、不创建`/dev/shm`目录、不做暂存容量检查、不切换读取路径、不做staging清理；CLI不接受stage-root/stage-token/stage-workers。`config_audit.json`、metrics、checkpoint和最终report均记录`audio_read_mode=shared_direct`、`staging=false`。

SoundFile FP32→每声道16k→mono→首30秒或右补480000→Whisper；完整360M tokenizer/BPE/34111词表和原生`[SEP][audio50][SEP][prompt + " answer: "][完整答案][一次EOS]`保持。仅答案/EOS shifted CE，500上限超长失败。每轮完整shuffle、不补齐或丢尾，保留microbatch token均值→实际GA次数均值→活跃rank均值。

GBS64保持，若实际seal仍N272824：每轮4263更新，总12789，warmup640。完整更新每卡16条、8次micro2；尾56条每卡14条、7次micro2。每四分之一个epoch保存一次，按对应边界向上取整至完整optimizer更新：1066/2132/3198/4263/5329/6395/7461/8526/9592/10658/11724/12789，仍保留最新4份。实际步数来自seal。四卡与八卡microbatch分组和归约顺序不同，不承诺数值逐位相同。减少卡数不降低每卡micro2显存需求；共享存储速度可能影响GPU利用率。

## 同步和提交

本地仓库根审阅后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu/sync_files.txt
git diff --cached --stat
git commit -m "Add four-GPU direct-read frozen Samsone356M adapter training"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh
```

仅CPU预检，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh --preflight-only
```

入口先CPU完整预检，再单次`vc submit -g4 -c32 -m128G -n1`，作业内`torchrun4`。沿用`mellow_c8204d8`和既有镜像，不安装依赖。初始完整发布权重为`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，严格加载转FP32后安装新增模块；不下载base权重覆盖。

独立输出根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_fp32_3epochs_gbs64_v1/`。默认新建`formal_<timestamp>/formal/`，日志/admission在`code/RSmol/log/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu/`，索引缓存也独立。

## 恢复与完成

schema3完整checkpoint含全部原模型和新增参数、具名AdamW库存/moments、scheduler、epoch/update游标、每rank RNG、读取模式和代码/数据/初始化/配置/环境合同。只能同路线同合同、原outer root最新完整未完成checkpoint full-resume。旧八卡staging/concat-gate/单遍checkpoint拒绝，不能直接当本路线完整恢复。

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

入口自动定位原outer root；恢复参数/optimizer/LR/RNG，不重新初始化adapter。metrics超前内容先备份再回退。三轮精确覆盖、[3,0]、全部冻结值、最终checkpoint重读和共享源seal/stat通过后才发布`training_report.json: PASS`。`SUBMITTED`/`READY_FOR_GPU`不表示训练完成。旧单遍evaluator不能直接加载本结构。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_frozen_adapter_direct_4gpu.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

2026-12-04 共18项检查全部通过、0跳过：首轮18项中17项通过，四进程训练已正常结束，但测试读取Windows子进程日志时遇到编码错误；只修正测试日志读取后，四进程连续/轮内/轮边界恢复项单独复验通过，生产代码身份未变。轮内恢复最终模型/AdamW逐值相同；轮边界最大绝对差异均7.450580596923828e-09，符合预先指定的严格FP32容差；全部冻结值、计数、Python/NumPy/CPU RNG精确一致。具体分轮记录和综合验收见报告acceptance及previous_runs。

报告：`audit_reports/samsone356m_s2_frozen_adapter_direct_4gpu_validation.json`。真实小四层Whisper/native32 Llama、合成mel和S2数据夹具；完整生产参数库存用meta构造，另测真实960维15:5 GQA及adapter反向。四进程CPU Gloo使用与生产一致的4×micro2×GA8/GBS64，对65条合成样本三轮、空rank尾批、连续/轮内/轮边界恢复。测试拦截复制/清理接口并检查读取路径全为原音频；vc/conda/CUDA仅接口夹具。

本地CPU不能证明生产原checkpoint、CUDA/NCCL、3090显存吞吐、共享存储性能或收敛已通过。本交付不自动stage/commit/push或提交远程作业。
