# Samsone LoopRes：L11～22 ×3，两个六层 block，历史窗口 W=1

本目录从 `samsone_s2_l11_22x3_concat_gate` 复制隔离。原训练代码、启动器和测试保留。仅本地 Windows 修改核心代码，经 GitHub 同步到远程 Linux；权重、数据、训练输出均使用远程现有文件，不下载或重建环境。

## 训练实现

```text
L1～10 → [共享 L11～16 / 共享 L17～22] ×3 → LoopRes readout → L23～30 → 原 final norm/head
```

保留原30层全部参数对象，core各层调用三次，其余一次，共54次 Transformer 层调用。去掉母本整个 concat gate；新增105,984个参数（hidden576，184×hidden）。完整 strict 加载原发布 Samsone 后才安装 LoopRes，不重新初始化预训练参数，保留 embedding/head 绑定。无音频重注入。

按用户提供的官方 `LoopRes-main` 实现适配原生 Llama / Transformers4.54.1。两个 block 均匀切分12层 core。每个 attention 和 MLP 子层读取信息源的可学习 softmax 加权平均；输出加到本 block 的更新和 U，完成后将 U 作为该 block 的输出。每个新 block 从 U=None 开始。

| 轮次 / block | block 开始时的信息源 |
| --- | --- |
| 1 / 1 | P |
| 1 / 2 | P, B1.1 |
| 2 / 1 | P, B1.1, B1.2 |
| 2 / 2 | P, B1.1, B1.2, B2.1 |
| 3 / 1 | P, B2.1, B2.2 |
| 3 / 2 | P, B2.1, B2.2, B3.1 |
| 最终 readout | P, B2.1, B2.2, B3.1, B3.2 |

P 为 L10 输出。block 内一旦产生更新，再加入当前 U，最多5个源。总计72次子层读取加1次 readout。第三轮不直接读取第一轮 block，梯度仍经第二轮传回第一轮；W=1 限制直接读取范围，完整 BPTT 不 detach，不代表总训练激活显存恒定。

每个源在每个 token 的分数是 `q_content · RMSNorm(value) + q_loop · static_key`。对源轴 softmax，混合未经归一化的原始 value。四种 query 每个物理 core 层、每轮独立；两个新增 read norm 在该物理层的三轮间共享。P、各轮 block、各轮 U 有独立静态 key，readout 有独立 query/content query/norm。query 零初始化、key N(0,1)、norm scale1/原生epsilon。初始读取为等权平均，首步 key/read norm 的任务梯度为零符合官方公式；所有可训练参数仍必须有有限 FP32 梯度。

`reference/` 保留用户本地下载版本的 model/kernels/train/config/LICENSE，生产不导入这些文件。来源和 LF 摘要见 `upstream_sources.json`；母本摘要见 `parent_sources.json`。当前采用官方 CPU 公式等价的原生 PyTorch FP32 read，无 Triton 依赖；原生 causal/padding mask、RoPE 和 attention/MLP 保持。CUDA 性能与显存须由远程实际训练确认。

## 优化与数据

所有可训练参数使用**一个 AdamW 参数组**：峰值3e-5、最小3e-6，ceil5% warmup 从最小升到峰值，之后 cosine，最后实际更新使用3e-6。betas(0.9,0.999)、eps1e-8、weight decay0.01保持 Samsone 母本；所有可训练张量含 query/key/norm/bias 均衰减，未采用官方一维向量 WD0 的规则。

参数、前向、梯度、AdamW moments 全 FP32；无 AMP、TF32、GradScaler、梯度裁剪、KV cache 或 gradient checkpointing。冻结 Whisper/pooler 且始终 eval、冻结 SEP 和绑定 embedding/head；训练 projector、全部30层 decoder、final norm 及新增 LoopRes 参数。保留 projector dropout0.5 / seed1234。

2 epochs，8 GPU × micro4 × GA4 = GBS128；pdgpu-3090 / 64 CPU / 256G / 1节点，原镜像及 mellow_c8204d8。保留精确整库 shuffle、尾批及活跃 rank 的原归约方式，不补重复样本。

默认数据 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1`。复用封存 manifest/map/text_audit/stat 验证和原生 AudioLM 路径；完整 S1/S2/直接回答/CoT 原文及 answer+EOS 保留，不抽取字母，不截断。SoundFile FP32→各声道16k→mono/首30秒或补480000→Whisper50音频token；两SEP，动态文本，训练总上限500。answer-only shifted CE 与母本一致。

实际 N 取数据 seal。已报告 N=789456 对应每epoch6168步、两轮12336步、warmup617、每轮尾80条；保存3084/6168/9252/12336。保持 shared-first 后台原始音频 staging、所有 rank 在同一更新边界切换、容量检查、owner 清理；使用独立 tmpfs / index / log / output 命名空间。

## 本地同步

在本地仓库根执行，先审阅再由用户提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x3_loopres/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone LoopRes L11-22 x3 training"
git push
```

`sync_files.txt` 包含本次文件和既有运行/测试依赖，不含权重、数据、测试环境或临时文件。未自动暂存、commit 或 push。

## 远程提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh --check-args
bash code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh
```

最后一条先在 CPU 完整预检，通过后只提交一个8×3090正式作业。只运行预检：

```bash
bash code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh --preflight-only
```

默认输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`。日志/admission 位于 `code/RSmol/log/samsone_s2_l11_22x3_loopres_ac_full_avqa/`；实际 N 如上时最终权重为 `formal/checkpoints/model--step-12336.ckpt`。

支持 `--data-dir`、`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--output-dir`（outer root）、`--index-cache-root`、`--stage-workers`、`--loader-workers`。

## 完整恢复

首次训练从原发布 Samsone 初始化。完整恢复只接受本 LoopRes 路线的相同代码/配方/数据/资产/环境及最新完整未完成 checkpoint，schema3；保留模型、AdamW、scheduler、每rank RNG 和游标。原 concat-gate checkpoint 及其它路线不能恢复到本训练。

```bash
bash code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

入口自动推导原 outer root，不要换新目录。完整新权重包含 LoopRes 参数，后续评测需要加载相同结构；本次交付训练及恢复。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_l11_22x3_loopres.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

结果见 `audit_reports/samsone_s2_l11_22x3_loopres_validation.json`。覆盖独立官方 CPU read / FP64 前向和所有输入梯度、eager/SDPA 非零 query 完整递推、全部信息源/54层调用/73读取、109个中间输出梯度、576维GQA短前向、单组LR/向量WD、真实更新后完整checkpoint与跨路线拒绝、真实两进程 CPU Gloo trainer 连续/中断恢复逐值相同、混合数据与原stage1/原母本回归。训练测试的微型 audio encoder/features、命令接口为明确夹具。CPU结果不登记为远程生产 checkpoint、CUDA/NCCL/3090 显存、吞吐或收敛通过；未访问远程资产或提交作业。

2026-12-01 完整本地 CPU 验收 **73/73通过，0跳过**。首次全量验收发现两处严格LR峰值断言的浮点末位误差，显式返回峰值后全量复验通过，报告保留失败历史。Python3.10语法20份、两个Bash入口及README三段Bash、208项同步清单和母本23份摘要保持检查通过。
