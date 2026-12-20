# Samsone356M MeSH：发布权重直接训练 S2，使用 Stage1 学习率

本包复制隔离原 `samsone356m_mesh_l14_28x2_stage2`，跳过本项目 Stage1，直接训练已有封存 S2。
原 Stage1、Stage2、激进版、baseline 和评测源码保持，保护摘要见 `parent_sources.json`。
本地 Windows 维护代码，用户经 GitHub 同步；生产权重、数据、音频和 GPU 作业在远程 Linux。

## 初始化和结构

默认 `--checkpoint` 直接指向原发布模型：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

固定 SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，加载前后绑定 bytes/SHA。
完整 strict 继承 Whisper/pooler、已训练 Projector、SEP、LM32/FinalNorm 和绑定 embedding/head，BF16 来源转 FP32。
随后安装原版五槽 MeSH；只新增六个独立 Linear(960,5) 的28830参数/12张量，保留原 Parameter 对象和绑定。
全部 router weight=0，bias 与原版 Stage1 完全一致，见 `contract.py` 的 `ROUTER_INIT_BIAS`。
不读取项目 Stage1 checkpoint、训练数据或旧 staging；新 AdamW/scheduler/RNG/数据游标从 step0 开始。

32物理层/47逻辑调用：L1–13 → 共享L14–28两遍 → L29–32 → 一次FinalNorm/head。
hidden960/FF2560/15:5GQA/34111绑定词表。五槽每 forward 重建，m0原多模态嵌入，其余零，全部加性可写。
原 pre/loop query/value 规则、完整反传、因果与原 RoPE 保持；禁 KV cache/activation checkpoint，无额外 gate/LoRA/Norm/loss。

## S2 和训练配方

默认 `data/Mizar/s2_samsone_paths_filtered_v2`，复用完整封存 train.json/selection/TSV/audio_path_map/audio_audit。
原问题、选项顺序、gold、完整直接答案及单 EOS0 不变；按 sample_key 映射原录音，AVQA旧chunk仅溯源。
CPU只核 metadata/text，不做全库音频stat/hash/decode/时长审计；节点按封存stat复制raw bytes，训练按需解码。
原 SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50；原生小写/ASCII/prune及精确 ` answer: `。
SEP/audio50/SEP/prompt/完整答案/EOS0，答案和EOS监督，PAD/EOS按mask区分；动态右pad、8192上下文、max_tokens=None，禁止截断。

2epochs/seed1234，8GPU×micro4×GA4=GBS128；每轮randperm(seed+epoch)，不重复补齐、不丢尾、不跨轮拼尾。
steps/epoch=ceil(N/128)，total=2*ceil(N/128)，warmup=ceil(total*5%)。N从实际S2 seal读取。
历史N272824时2132步/轮、4264总步、214warmup、尾56条（每rank7，micro4+3、实际GA2），总曝光545648。

| 参数 | 首次更新 | 峰值 | 最后更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32/FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 六routers | 1e-6 | 1e-4 | 1e-5 |

Stage1三组数值和调度公式，按S2 horizon重算5%linear warmup+cosine，两轮连续；不搬Stage1的23086/1155步。
五具名AdamW组，betas(.9,.999)/eps1e-8/foreach-fusedFalse；Projector/LM矩阵WD.01，Norm/bias/router WD0。
loss为各rank-local micro有效目标token均值，再平均实际micro与活跃rank；空rank零贡献，不改为整update全局token均值。
GA/DDP后globalclip1，非有限明确失败。全FP32/dropout0/noAMP/noTF32/noScaler。
冻结Whisper/pooler eval、SEP、绑定embed/head；Projector/LM32/FinalNorm/routers从首步训练。

保留shared-first后台raw staging，一份私有 `/dev/shm/samsone356m_mesh_direct_s2_<token>` 供两轮使用，raw+32GiB余量。
复制完整后optimizer边界全rank切换；退出先回收producer/解码线程再owner-token清理。
正式作业内最长S2样本actualmicro4/GA4两次临时更新覆盖Adam moments显存，再精确还原模型/RNG，正式仍从0开始。
OOM不自动改batch/精度或截断。无额外人工smoke放行要求。

## GitHub 同步与提交

本地仓库根审阅清单后执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M direct S2 MeSH with Stage1 learning rates"
git push
```

远程 RSLAM 根提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh
```

`--check-args`纯预览，不导入ML或读生产资产；`--preflight-only`仅CPU，不提交。
正常入口CPU完整准入成功后只一次vc：pdgpu-3090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8/Transformers4.54.1。
首次不传resume，发布权重/S2/学习率已默认，不需运行Stage1或重新准备S2。
支持路径、workers、memory和queue覆盖，固定batch和精度。

## 输出和完整恢复

独立route `samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1`，schema457，stage=`MESH_STAGE2_FROM_RELEASED`。
默认outer为 `outputs/RSmol/<route>/formal_<timestamp>/`，正式文件在其`formal/`；准入/日志在 `code/RSmol/log/samsone356m_mesh_l14_28x2_stage2_from_released/`。
初始化合同的 `initialization` 直接记录发布bytes/SHA，无Stage1 transfer或旧Stage2 base_initialization语义。
每1000和warmup/轮边界/最终步保存，保留三关键点与最近2普通；历史N时214/1000/2000/2132/3000/4000/4264。
最终历史N产物 `formal/checkpoints/model--step-4264.ckpt`，实际以seal几何为准。

完整checkpoint含全模型/学得routers、五组具名Adam/moments、nextLR、epoch/update游标、每rank Python/NumPy/CPU/CUDA RNG和代码/数据/发布/环境合同。
只接受本schema/route/recipe、原outer最新未完成快照，拒451/454/456及其他路线；不重置学得router。
恢复CPU绑定bytes/SHA、节点加载前后复核，metrics先备份回退。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

最终精确两轮覆盖/2N曝光、总步、冻结保持、完整checkpoint重读逐值一致与training_report PASS/TRAINING_PASS才算训练完成。
SUBMITTED/READY_FOR_GPU不表示GPU训练通过。旧Stage2 evaluator锁454/455且要求Stage1来源，新457需要后续隔离适配，不能只换评测路径。
与现有两阶段方案比较同时改变初始化和S2学习率，结果按该实际实验定义解释。

## 本地验证

使用现有离线依赖：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mesh_direct_s2.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖实际小型32层原生模型的BF16完整序列化/strict发布加载、fresh routers、原Stage1初始前向和梯度一致、错误来源和tensor拒绝；
完整BPE/真实WAV/封存S2原录音与>500/8192、独立五槽公式/梯度/因果/labels/生产960 meta库存；
全部4264更新LR、两轮采样/原reader一致、真实双Gloo/空rank尾批、轮内和轮边界模型/Adam/RNG恢复；
最长探针还原、staging-owner及Bash CPU失败零提交/成功一次8卡接口夹具。
发布构造的生产规模、音频encoder/features和vc为明确夹具；不代表生产checkpoint/CUDA/NCCL/显存吞吐或收敛已验证。
实际验收状态以 `audit_reports/samsone356m_mesh_direct_s2_validation.json` 的latest为准。

最终完整本地离线CPU验收 **19/19通过，0跳过**，主体231.703秒，含交付检查238.275秒。
测试期生产源码身份稳定，289份受保护原文件原字节保持；两进程Gloo实际训练、轮内/轮边界模型和具名Adam状态重载及各rank RNG恢复通过。
本机现有Torch2.15.0+cpu/Transformers4.54.1。沙箱拒读现有torchaudio后，获准仅本地沙箱外离线验证；原生扩展排除仅在测试启动器，未安装升级或替换Linux生产后端。
完整19项通过后只更正验证器的scope说明文字，生产源码和测试算法未变，原执行driver摘要与交付摘要均保存在报告中。
