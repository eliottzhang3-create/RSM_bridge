# V2-A L10–28：发布起点214步准备＋重置后的两轮正式训练

从当前V2-A joint4实现复制隔离；本版schema520，32物理层、51逻辑调用。Prelude L1–9、共享Core L10–28两遍、Coda L29–32、一次FinalNorm。五槽六routers和完整V2-A声学结构保持，参数量与L14–28相同。

本次原地修订：仅L10准备LR改为全组恒定1e-6；正式warmup214步和两轮4264步保持。schema/route/入口名保持，完整recipe和code身份更新，旧递增准备LR任务不能fullresume到本次修订。首次重新运行不传resume；输出仍为同route下新时间戳。L5版本不变。

## 初始化与阶段边界

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，严格发布SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。先转FP32加载原生全参数，再安装自身范围的MeSH，避免no_init NaN与BF16目标舍入问题。
Fresh Router weight全0、bias完整同原495；P2从已加载的发布P1完整复制且Parameter/storage独立；Q/K Xavier、QueryNorm全1、gamma_logit=-2，三组四头动态向量全0、初始先验融合/单位window gate。Whisper/pooler、SEP及绑定embedding/head永久冻结，P1/LM/FinalNorm/router/RePool/P2全部从首步训练。

一个任务依次执行：

1. **准备阶段214次真实更新**：原E1、seed1234 shuffle起点，**全部11个参数组固定LR=1e-6，无warmup或衰减**。所有指定主体同时训练，使用本版L10–28范围。
2. 独立保存完整准备快照；只保留全部模型值和Parameter对象，**重建全部Adam/moments/计数/LR调度，清梯度，Python/NumPy/CPU/CUDA RNG按seed+rank重置，数据epoch/cursor和正式step归0**。
3. 发布正式 `model--step-0.ckpt`，包含准备来源SHA/模型摘要和重置回执；正式E1从原数据起点重新开始，E2精确原uniform24含恒等。
4. 正式训练两轮，E1→E2不重置Adam；正式4264结束且所有Adam step4264，不触发旧Joint4 E2→E3清空。**不训练E3/E4**。

214步后的LM/P1/P2/router/QK/Norm/gamma/动态向量均不重置，不再P1→P2复制。准备中途、准备完成、正式step0、正式轮内/轮间均支持自身fullresume；准备最终快照须保留，用于正式恢复的严格来源验证。
边界在内存保持同一模型，前后所有张量摘要和Parameter对象核对；正式step0空Adam、LR起点、RNG新种子可验证。崩溃发生在正式0前可从准备214恢复再重置，正式0落盘后必须选正式最新断点，不会跳过准备或重复做214步。

## 数据与学习率

原S2 `data/Mizar/s2_samsone_paths_filtered_v2` StrongAC＋AVQA，不用ADQA增强版，原manifest/seal/音频只读不重建。只编码两个视图：正式E1原序/E2精确495 uniform24，shuffle seed+0/+1；准备使用同一E1前214更新，故其样本在正式E1会再次出现。
原tokenizer/normalization/BPE/答案正文-EOS/无截断/8192、gold槽逆映射与无放回不补齐丢尾保持。Query正文归属不读取答案或gold。

**准备阶段214步所有参数组始终1e-6。** 参数连续、训练状态重置后，正式从1e-6重新warmup214步（N272824/GBS128），第214次正式更新达到各组峰值，然后余弦衰减；正式两epoch曲线完全保持原V2-A第一周期，实际首/峰/尾如下：

| 参数 | 起始 | 峰值 | 最终 |
| --- | --- | --- | --- |
| 全部LM32/FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 原P1含LayerNorm | 1e-6 | 3e-5 | 3e-6 |
| 六routers | 1e-6 | 1e-4 | 1e-5 |
| Q/K、QueryNorm、gamma和动态向量 | 1e-6 | 2e-4 | 2e-5 |
| 独立P2含LayerNorm | 1e-6 | 6e-5 | 6e-6 |

11具名AdamW组，矩阵WD.01、Norm/bias/router/gate/动态向量0，betas(.9,.999)/eps1e-8/foreach-fusedFalse。FP32参数/激活/梯度/moments、dropout0/globalclip1/noAMP-TF32-Scaler-KV-activationcheckpoint，原答案EOS CE实际micro/活跃rank均值保持。
原N272824、8GPU×micro4×GA4=GBS128：每正式epoch2132、正式4264/warmup214；准备214额外更新，实际总4478更新。正式545648样本曝光，加准备27392，共573040；最终文件仍正式 `model--step-4264.ckpt`。

## V2-A与运维保持

一次冻结Whisper raw1500/native50，Question/Options正文经QueryRMSNorm、QK4×32、local30有效帧Softmax；region内token概率均值、动态region beta与window gate，原raw作为Value，无V/O。P2(Cnew)-P2(Cnative)两项可导，乘sigmoid(gamma)*g仅加第二遍Audio入口；write1/read_final仍以未注入原X2作Query。保留原1500位置/partialbin/padding贡献/多段原序，无额外slot/LoRA/loss/Prelude或相关性向量。RePool1465165＋router28830，累计相对发布1493995。
完整Prompt跨轮反馈，Question/Options在生成前已知；排除答案/后缀Query，改变目标不改变重池化权重。不能声称Prompt内部单遍前缀因果。

完整raw staging/stat-size和全rank barrier在构造/探针/准备/正式训练前，两个阶段复用一次staging；失败不回退共享音频。独立私有 `/dev/shm/samsone356m_repool_v2a_l10_28_<token>`，保留32GiB余量、owner-token、线程回收及cleanup。
每阶段开始实际micro4GA4最长视图两临时更新分配Adam；独立CPU snapshot→校验→atomic-save/fsync→重载逐值比较，结束还原model/optimizer/RNG/epoch，不消耗正式或准备更新。无自动降batch/精度。
保留V2-A所有router/动态fusion/window gate/注入RMS及梯度日志；新增training_stage及physical_updates区分准备step与正式step。

## 提交与恢复

本次L10专用同步见[恒定准备LR修订交付](../samsone356m_repool_range214_delivery/l10_constprep.md)。服务器：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh
```

默认8GPU/64CPU/256G/pdgpu-3090、单节点、原镜像/mellow_c8204d8/Transformers4.54.1。首次不传resume，无需手动分两次提交；发布权重已设。`--check-args`零资产纯预览，`--preflight-only`CPU完整准入零GPU提交。
新输出 `outputs/RSmol/samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1/formal_<时间戳>/`：

- `preparation/checkpoints/model--step-214.ckpt`：准备终点，另保留100、200。
- `formal/checkpoints/model--step-0.ckpt`：参数连续、训练状态清零的边界。
- `formal/checkpoints/model--step-214/1000/2000/2132/3000/4000/4264.ckpt`：正式断点，全部保留。
- 两阶段各自 `metrics.jsonl`、GPU探针和梯度文件；最终报告在`formal/training_report.json`。

中断后只恢复本版两个阶段中最新的完整断点，formal优先于preparation：

```bash
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh \
  --resume-checkpoint /absolute/own_outer/preparation/checkpoints/model--step-214.ckpt
```

```bash
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh \
  --resume-checkpoint /absolute/own_outer/formal/checkpoints/model--step-2132.ckpt
```

以上为不同中断位置的替代示例；已有正式快照时不能回退准备快照。拒其他循环范围/旧505/其他schema、错recipe/阶段/动量/LR/来源。正式恢复复核准备214完整文件SHA、模型摘要与回执，不依赖旧L14–28的214权重。评测新范围需后续隔离适配。

## 验证范围

使用真实微型native32 Transformer、完整原tokenizer、真实WAV与封存S2，BF16发布fixture与mock raw1500用于常规验证；独立真实随机WhisperTiny/vendor/no_init构造及backward另测。独立51层列表槽+V2-A密集公式和全梯度、所有4264正式LR与准备214恒定LR、两视图/样本顺序、首步全训练/冻结、CPU保存重载/边界回执及拒绝错误恢复、双Gloo实际准备2更新＋正式两轮4更新及六恢复点（明确缩小准备长度的夹具）、真实staging每次read断言local、两阶段探针全状态恢复、真实Bash零/一次mock提交及cleanup。
准备长度生产固定214，未声称在本地跑过真实生产214/4264步。未读真实生产权重/全库音频，未运行CUDA/NCCL或测3090吞吐显存/收敛准确率；正式节点探针核GPU。同期外部文件更新单列concurrent_updates.json，本任务不覆盖它们。不自动Git暂存/commit/push或远程vc提交。

上一修订的验收记录保留，当前恒定准备LR修订另见audit_reports/samsone356m_l10_constprep_validation.json；正式GPU尚待节点验证。
