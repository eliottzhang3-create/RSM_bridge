# Samsone356M S2：L14–25 ×3 Frozen Adapter

本目录从 `samsone356m_s2_l14_25x3_concat_gate` 复制隔离。原训练、评测及共享 vendor 均不改。Windows 本地维护核心代码，经 GitHub 同步；权重、封存数据、音频和训练输出位于远程 Linux。只训练新增参数，**原 Samsone 参数全部冻结，可训练原参数为 0**。

## 固定架构

32 个物理 LM 层不复制：`L1–13 → [L14–25] ×3 → L26–32`，共 56 次 block，final norm 一次。三遍完整 BPTT，不 detach 第一遍；同一组参数的三遍梯度自然相加，不额外除以三。

Whisper、原 projector、SEP、原 LM 的所有矩阵/归一化/embedding/绑定 head 均冻结。原模块保持 eval，原 projector 的 dropout 不生效；只有新增模块进入训练。core 和 coda 保留计算图，冻结权重仍把梯度传给新增参数。

### Whisper 记忆与文本入口

通过局部、用后移除的 hook，读取 Whisper **第1–4个 block 的原始输出**（第4层也取 final LayerNorm 之前）。四层各为 `[B,1500,384]`，使用相同的连续10帧窗口平均池化至150个位置，然后每层独立：

```text
Linear(384,384,bias=False) → RMSNorm(384)
```

第2、3遍文本入口共享 FFN/attention/norm 权重，各用一组独立的960维可学习 gate 向量。`H=H13_text`、`S=上一遍L25_text`：

```text
ns = RMSNorm_s(S); nh = RMSNorm_h(H)
w  = sigmoid(Linear(960,4)(ns))        # 每文本token四个独立sigmoid，非softmax
M[n,t] = sum_s w[n,s] * Whisper[s,t]   # 聚合后不归一化
C = CrossAttention(Q=ns, K/V=M)        # 内部384维，6头×64，输出960
F = SwiGLU(concat(ns,nh))              # 1920 →384 →960，输出回注残差
X_text = H + tanh(gs[r])*(RMSMatch(ns,H)-H)
           + tanh(gf[r])*F + tanh(ga[r])*C
```

仅保留这里原版 per-token RMSMatch（additive eps=1e-6）。FFN 的960维输出是在冻结 core 的损失约束下学习的 H13 入口残差，不声称自动保证与 H13 分布相同。没有整段输入/输出 RMSMatch，也没有 Whisper 聚合后的归一化。

实现利用共享、无 bias 的 K/V Linear 的线性性质，避免显式展开 `[B,text,150,384]` K/V；先加权求和 attention logits，**只做一次 softmax**，再用相同权重聚合 value。输出与逐 query 先融合四层记忆再做 attention 数学等价，并有逐参数梯度对照测试。

### 音频回注与 SEP

`Ain` 是原 projector 输出、进入L1之前的50个音频 tokens；`A13` 是 prelude 音频输出。新增独立的 `P_in/P_loop: Linear(960,960,bias=False)`，单位阵初始化；一个跨三遍共享的标量 `alpha=sigmoid(a)`，初值0.9：

```text
第1遍：A = alpha*A13 + (1-alpha)*P_in(Ain)
第2/3遍：A = alpha*P_loop(上一遍L25_audio) + (1-alpha)*P_in(Ain)
```

`P_in(Ain)` 每次完整前向只计算一次，三遍复用；`P_loop` 在第2/3遍共享。两枚 SEP **不进入这两个 projector、不参与 alpha 融合、不使用 mixer**；每次 core 入口恢复 H13 的 SEP 状态。三遍中音频、SEP、文本正常参与同一序列的因果注意力和 core LoRA。最后一遍实际输出的全部 token 进入 coda。

### core 逐层适配与 LoRA

- 第2、3遍每个 core block **之前**加一个 text-only mixer；12个物理层各有独立的 `RMSNorm → Linear(960,128) → Linear(128,960)`，其输入记忆是上一遍**最终L25文本**，不是上一遍同层输出。
- mixer 残差使用每额外遍独立的960维 `tanh(gate)`；无额外 residual-stream scaling，音频/SEP 不进入 mixer。
- 12层全部 `q/k/v/o/gate/up/down` 挂 LoRA，rank16、alpha32、scale2、dropout0。三遍全序列均启用；三遍共享 A/B。原 W 不更新，prelude/coda 不挂 LoRA。
- LoRA A 为 Kaiming 初始化、B 为零；entry/mixer gates 为零，其投影分支保持非零（down/up/output std1e-3）。第一步分支参数零梯度是正常的，gate 打开后开始学习；拒绝缺失或非有限梯度。
- 第一遍已注入 Ain，因此不保证初始化时与原单遍模型逐值相同。

## 新增参数

所有新增 Linear 无 bias，只有 `depth_selector:960→4` 带 bias；新增 RMSNorm 只有可学习 scale。

| 模块 | 参数个数 |
|---|---:|
| Whisper 四个 Linear + RMSNorm | 591,360 |
| 文本逐 token 四层选择 head | 3,844 |
| Cross Attention Q/K/V/O | 1,032,192 |
| 文本 concat SwiGLU | 1,843,200 |
| 文本入口两个 norm + 两遍三个 channel gates | 7,680 |
| 12个 rank128 mixer（含 norm/gates） | 2,983,680 |
| 两个音频 projector + alpha | 1,843,201 |
| 12层七投影 rank16 LoRA | 3,256,320 |
| **总新增/可训练** | **11,561,477（11.561477M）** |
| **原参数可训练** | **0** |

GQA K/V 宽度按320统计。三遍共享参数不乘三。实际模型构造后 `audit()` 检查该库存，并以原 Parameter 对象 ID 和具名白名单双重限制 optimizer；每个共享参数只入组一次。

## 训练配方

- `pdgpu-3090`，8GPU /64CPU /256G /1node；microbatch2 ×GA4 ×8=GBS64；3epochs，seed1234。
- 所有新增参数统一 **max LR1e-4 /min LR5e-6**；ceil5% warmup 从 min 至 max，随后全程 cosine 至最后真实更新使用 min，跨 epoch 不重启。
- AdamW betas(.9,.999)、eps1e-8；新增矩阵 WD.01，gate/norm/bias WD0。两组 LR 相同。
- 参数/前向/梯度/AdamW moments 全 FP32；无AMP/TF32/scaler/cache/gradient checkpointing。
- 每次 GA/DDP 梯度归约后检查有限性，只对新增参数进行全局 norm1.0 clipping，再 optimizer.step；日志记录裁剪前范数。

数据只读复用 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2` 的封存 S2 StrongAC直接答案＋AVQA。拒绝 merged weak/CoT；不重建清单、不补回剔除行。完整360M tokenizer/BPE、34111词表、原始录音映射和 seal/stat 检查保持。训练按需 SoundFile FP32 →各声道16k →mono →首30秒或右补480000 →Whisper。CPU预检不解码全库音频。

原生序列 `[SEP][audio50][SEP][prompt + 精确" answer: "][完整答案][一次EOS]`；仅答案/EOS原生 shifted CE，500上限超长失败。保留母本的 microbatch token均值 →实际GA次数均值 →活跃rank均值。每轮精确shuffle、无补齐或丢尾。后台原字节去重复制、容量余量、完整后切本地、owner/token退出清理沿用母本，并使用独立 tmpfs 前缀。

步数取实际seal。若N仍272824：每轮4263步，总12789，warmup640，尾56每rank按2+2+2+1；半轮保存2132/4263/6395/8526/10658/12789，保留最新4份。

## GitHub 同步及提交命令

本地仓库根审阅后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter/sync_files.txt
git diff --cached --stat
git commit -m "Add frozen Samsone356M recurrent adapters and core LoRA training"
git push
```

远程仓库根，先预览确认参数，然后正式提交（会先CPU完整预检，再单次vc提交）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh
```

只CPU预检、不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh --preflight-only
```

默认 strict 加载完整发布 checkpoint：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，随后安装新增模块。仅使用本地config/tokenizer，不下载或覆盖原权重。沿用 `mellow_c8204d8` 与母本镜像，不安装依赖。

输出根为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1/`，默认每次新建 `formal_<timestamp>/formal/`。日志和 CPU admission 在 `code/RSmol/log/samsone356m_s2_l14_25x3_frozen_adapter/`。原模型数据仍留在远程。

## 完整恢复及输出

schema3 checkpoint 包含全部冻结原模型、全部新增参数、具名AdamW库存和moments、scheduler、epoch/update游标、各rank RNG及代码/数据/初始化/环境合同。只接受本路线相同合同、原outer root的最新完整未完成checkpoint；旧 concat gate 或单遍 checkpoint 不能作为 full-resume。

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

入口自动定位原outer root，恢复参数/optimizer/LR/RNG；metrics有超前内容则先备份后回退。完成后检查三轮精确覆盖、[3,0]游标、冻结值、最终checkpoint重读与复制结束，才发布 `training_report.json: PASS`。`SUBMITTED`/`READY_FOR_GPU` 只表示提交/准入。

输出另含 `config_audit.json`、`trainable_params.txt`、`first_gradient_rank*.json`、`metrics.jsonl`、各轮各rank覆盖报告。旧单遍 evaluator 不支持此新增结构；评测需使用对应 decoder 和 Whisper memory 路径，不能直接套旧 loader。

## 本地验证边界

运行：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_frozen_adapter.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

2026-12-03 完整离线 CPU 验收 **16/16通过、0跳过**，约110秒。两rank连续训练与轮内/轮边界恢复的最终模型、AdamW逐tensor相同，最大差异0；冻结值保持。新增960维GQA真实反向、独立三份core的LoRA共享梯度求和、逐query融合attention输出与全部梯度对照均通过。结果记录在 `audit_reports/samsone356m_s2_frozen_adapter_validation.json`。测试使用真实小四层 Whisper encoder、真实小32层 native Llama、合成 mel 特征和封存S2夹具；生产960维完整库存用meta构造。CPU Gloo 测试使用明确的小批量两rank几何，正式入口固定8卡。Bash 的 vc/conda/CUDA 接口为夹具。本地验证不能证明远程原checkpoint、CUDA/NCCL、3090显存/吞吐或收敛已通过。11.56M减少的是可训练状态，三遍激活仍需要远程实测。
