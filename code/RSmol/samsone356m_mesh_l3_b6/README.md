> 入口变更（2026-12-21）：四槽两循环、六槽两循环、六槽三循环的原 Stage1 公共入口现均为“发布权重直接训练 S2、Stage1 学习率”。当前工作流见 [direct-S2说明](../samsone356m_mesh_direct_s2_variants/README.md)。
> 本文其余内容保留为切换前两阶段实现的历史记录；原入口不再用于本文 Stage1 提交及旧 run 恢复，旧 Stage2 合同仍仅接受其匹配的历史 Stage1 来源。

# Samsone356M MeSH L3/B6：三循环六槽两阶段训练

本实现从既有两循环六槽 Stage 1/2 复制隔离。本地 Windows 维护代码，经用户 GitHub 同步；生产权重、manifest、原始音频和 GPU 训练在远程 Linux。原两循环、四槽 SAFER、五槽、baseline、aggressive 与评测实现保持原样。

| 阶段 | 实现目录（code/RSmol 下） | schema / stage | 初始化 |
| --- | --- | --- | --- |
| Stage 1 | samsone356m_mesh_l14_28x3_6slot | 462 / MESH_L3_B6_STAGE1 | 原发布 Samsone356M |
| Stage 2 | samsone356m_mesh_l14_28x3_6slot_stage2 | 463 / MESH_L3_B6_STAGE2 | 显式传入本版 Stage 1 最终23086 |

route 为对应目录名加 `_fp32_2epochs_gbs128_v1`。两阶段输出、log、index_cache、checkpoint 与私有 tmpfs 独立，不复用两循环 run。

## 精确架构与初始化

原生32层、hidden960、FF2560、15:5 GQA、34111裁剪词表、原绑定 embedding/head 保持。已确认 Core 为 **0-based layers[13:28]，即 1-based 第14–28层**。

```text
Prelude layers[0:13] → 共享 Core layers[13:28] ×3 → Coda layers[28:32]
                                                        → final norm/head 一次
```

共32物理层、62次逻辑执行。三轮使用相同15个 Core 层对象和原 RoPE/token位置，完整反传，无detach、循环缩放、额外norm/LoRA或辅助loss。无KV cache/activation checkpointing。

每次forward重建6槽，m0为Prelude前完整多模态嵌入（音频投影/SEP/文本），m1..m5全零，padding位置置零。所有槽均加性可写，m5没有专属阶段主写入目标，但参与所有Softmax读写，之后可以非零。

| 阶段 | 写入 / 随后读取 | 路由query | write value | 主要写入槽 |
| --- | --- | --- | --- | --- |
| Prelude后 | write_pre / read_pre | Prelude输出 | Prelude输出 | m1 |
| Core第1遍后 | write_0 / read_0 | 该轮Core输入 | 该轮Core输出 | m2 |
| Core第2遍后 | write_1 / read_1 | 该轮Core输入 | 该轮Core输出 | m3 |
| Core第3遍后 | write_2 / read_final | 该轮Core输入 | 该轮Core输出 | m4 |

read_final只在第三次写入后执行，结果进入Coda。8个独立Linear(960,6,bias=True)，单个5766、合计**46128**新增参数。Stage1全部router weight置零，以下用户指定bias逐字保留：

```python
ROUTER_INIT_BIAS_L3_B6 = {
    'write_pre':  [0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
    'read_pre':   [0.0, 4.8, -2.5, -2.5, -2.5, -2.5],
    'write_0':    [0.0, 0.0, 5.0, 0.0, 0.0, 0.0],
    'read_0':     [0.0, 4.8, 1.85, -2.0, -2.0, -2.0],
    'write_1':    [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
    'read_1':     [0.0, 4.8, 1.2, 1.85, -2.0, -2.0],
    'write_2':    [0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
    'read_final': [-0.5, -0.5, 4.0, 1.4, 1.1, -0.5],
}
```

read_1初始主读m1约91.733%、m2约2.506%、m3约4.801%；read_final主读m2约86.012%、m3约6.388%、m4约4.733%。以bias字面值为准。路由统计为8行×8列（6概率和熵、计数），空rank占位不计。优化器仍是五个具名组，与router数量无关。

## 两阶段配方

两阶段各2epochs、seed1234、严格8GPU×micro4×GA4=GBS128。原FP32参数/激活/梯度/Adam moments、dropout0、无AMP/TF32/Scaler；冻结Whisper/pooler且eval、SEP、绑定embedding/head，Projector/LM32及final norm/全部8router从首步训练。

| 阶段 | 数据目录（远程data/Mizar下） | Projector首/峰/末 | LM32及final norm | routers |
| --- | --- | --- | --- | --- |
| Stage1 | samsone134m_spri_stage1_full_single_reasonaqa_v4 | 1e-6 / 3e-5 / 3e-6 | 1e-6 / 5e-5 / 5e-6 | 1e-6 / 1e-4 / 1e-5 |
| Stage2 | s2_samsone_paths_filtered_v2 | 1e-6 / 1e-5 / 1e-6 | 1e-6 / 2e-5 / 2e-6 | 1e-6 / 4e-5 / 4e-6 |

Stage1保持完整目标含CoT、1477384行及六view，11543更新/轮、总23086、warmup1155、尾8条。Stage2保持封存直接答案/原录音映射；按实际seal行数N算ceil(N/128)更新/轮、两倍总数和ceil5%warmup。历史N272824时为2132/轮、4264总、warmup214、尾56条。每轮randperm(seed+epoch)，无放回、补齐、丢尾或跨轮拼尾。

native shifted答案及EOS CE：每rank-local micro有效目标token均值，再平均实际micro次数及活跃rank，保持较早356M microbatch均值协议。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，Projector/LM矩阵WD.01、norm/bias/router WD0，GA/DDP后global clip1。5%linear warmup后cosine，两轮连续不重启。非有限值在optimizer更新前失败，不跳样本或自动调整精度、批次、架构。

原SoundFileFP32→逐声道16k→mono→首30秒/右补480000→Whisper50、SEP/prompt/native lowercase/ASCII/prune/精确answer cue保持。动态右padding、8192context、max_tokens=None，完整答案/EOS监督，无500限制或截断。CPU准入只做封存metadata/text，不扫描解码全库音频。节点raw staging、私有owner-token、最长actualmicro4/GA4两临时更新后精确恢复模型/RNG及正式新optimizer保持。

## 来源与恢复

Stage1默认原发布 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256锁定`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。Stage2仍需要该文件作为构造/冻结值参照，可用`--base-checkpoint`显式指定挂载别名。

Stage2必须`--checkpoint`传本版Stage1完整最终23086，不查latest，无两循环来源默认值；缺参或空值在conda/CPU/GPU前退出，--check-args也必须传入。严格核schema462/route/MESH_L3_B6_STAGE1、三循环六槽八router完整recipe、23086/cursor[2,0]/两轮、1477384行geometry/context8192、发布SHA/contract checksum/完成scheduler元数据。逐项核完整state键shape/FP32有限值、冻结checksum及逐值参照、绑定head别名、五组具名库存后strict覆盖并逐tensor复核。继承Projector、LM32/final norm和**八组已学router weight/bias**，不重置，不恢复旧optimizer/moments/scheduler/RNG/游标，不访问Stage1数据；新S2从step0/新AdamW/新日程/seed开始。两循环六槽即使槽数相同也拒绝。

full-state resume仍核本路线schema/route/stage/代码数据环境来源合同、原outer output、最新完整未完成快照，恢复全模型/五组Adam/nextLR/游标和每rank Python/NumPy/CPU/CUDA RNG。每1000及warmup/轮边界/末步保存，保留三关键点和最近两普通；冻结保持、两轮精确覆盖/2N曝光及最终快照重读通过才TRAINING_PASS。Stage2恢复仍需同一份Stage1来源，另传本Stage2断点。

## 同步与提交

本地PowerShell审阅后自行提交（本任务不自动Git暂存/commit/push）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l3_b6/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M three loop six slot MeSH training"
git push
```

远程RSLAM仓库根目录：

```bash
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh
```

Stage1正式完成后，将以下路径替换为**本版三循环六槽**Stage1最终checkpoint，再提交Stage2：

```bash
L3_B6_STAGE1_CKPT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x3_6slot_fp32_2epochs_gbs128_v1/formal_REPLACE_WITH_L3_B6_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_stage2_3090.sh --checkpoint "$L3_B6_STAGE1_CKPT" --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_stage2_3090.sh --checkpoint "$L3_B6_STAGE1_CKPT"
```

两入口均可追加--preflight-only仅CPU准入，成功后不提交GPU；--check-args不读资产，预览不代表生产资产验证成功。正式默认pdgpu-3090/8GPU64CPU256G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、mellow_c8204d8、Transformers4.54.1。CPU成功后才一次vc submit。默认输出`outputs/RSmol/<对应route>/formal_<timestamp>/formal`，launcher打印精确output/config/log。私有tmpfs为`/dev/shm/samsone356m_mesh_l3_b6_s1_<token>`和`s2_<token>`，两轮共一份，optimizer边界切换，退出先回收线程后owner-token清理。

恢复示例，使用各自原outer下最新完整未完成快照：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh \
  --resume-checkpoint "/ABSOLUTE/L3_B6_STAGE1_OUTER/formal/checkpoints/model--step-STEP.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_stage2_3090.sh \
  --checkpoint "$L3_B6_STAGE1_CKPT" \
  --resume-checkpoint "/ABSOLUTE/L3_B6_STAGE2_OUTER/formal/checkpoints/model--step-STEP.ckpt"
```

## 本地验证边界

`tests/validate_samsone356m_mesh_l3_b6.py --stage 1/2`验证两阶段；`--test test_samsone356m_mesh_l3_b6_isolation`验证三轮query/value与m5可写、八router统计、所有LR步与母本一致、两循环来源及跨阶段恢复拒绝、必填来源和独立路径。各阶段测试包含独立三轮列表公式/全梯度、native标签/因果性、生产960 meta、真实WAV/封存数据、双进程Gloo不等目标/空rank、33行两轮micro4GA4及轮内/轮边界模型/Adam/RNG恢复、最长探针/staging/启动失败清理。

tiny encoder/features、合成最终23086完成元数据、conda/vc是明确测试夹具；未读取远程生产checkpoint/全库真实音频或运行CUDA/NCCL，不声称真实356M显存/吞吐/收敛稳定。三循环decoder层执行数相对两循环47→62；正式节点仍按原最长样本micro4/GA4探针确认可运行。既有离线Windows TorchAudio扩展兼容处理仅在测试启动器，生产Linux音频后端未改。受保护母本见parent_sources.json，完整同步清单见sync_files.txt，证据见audit_reports/samsone356m_mesh_l3_b6_*。

最终当前版本完整离线检查：Stage1 **15/15**、Stage2 **17/17**、交叉隔离 **6/6**，共 **38项通过、0 skip**。预览复核发现母本遗留的L14-28x2文字，修正为x3并加入入口断言后，两阶段完整重跑及交叉检查均通过。519份旧来源原字节保持。完整报告为`audit_reports/samsone356m_mesh_l3_b6_stage{1,2}_validation.json`及`samsone356m_mesh_l3_b6_delivery.json`。
