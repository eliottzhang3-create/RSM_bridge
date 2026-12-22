# L14–24 S2-only：第二轮信息、SEP 与 Coda 机制实验

本包只做最终 checkpoint 的 MMAR 选项字母位置推理。Windows 本地开发，经用户 GitHub 同步到远程 Linux；权重、完整音频、GPU 推理在远程，统计分析与 HTML 留在当前本地分析工作区。现有训练、官方生成评测与 L14–28 分析代码保持原样。

## 1. 固定模型与五个独立任务

| 任务名 | 模型 | 每题条件 | MMAR 总决策数 | 目的 |
|---|---|---:|---:|---|
| `joint_mesh` | L14–24 S2-only | 6K | 21,918 | 音频 × 全部循环置换 × Full/Early；排名与修正信息 |
| `joint_baseline` | native32 S2-only | 3K | 10,959 | 相同音频与置换输入的跨模型参照 |
| `sep` | L14–24 S2-only | 25 | 25,000 | 分区域增量、SEP₁/SEP₂、方向/尺度与三种注意力敲除 |
| `path` | L14–24 S2-only | 20 | 20,000 | 第二轮内部正常→受损→恢复与后半段通路阻断 |
| `coda` | L14–24 S2-only | 39 | 39,000 | Coda 分层恢复与 L25–28/L29–32 的依赖定位 |

合计 **5 个独立单卡任务，116,877 个决策**。K 为原题选项数；空槽、重复槽与原编号保留。置换使用全部 K 次循环平移，包括原顺序，1000 题共 3653 个视图，每个内容恰好处于各字母位置一次。并非穷举 K! 种排列。

所有任务均为 `pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node`，使用原镜像和 `mellow_c8204d8`。默认五任务可由集群独立排队；若只想逐项排队，使用后文单项命令。程序不在登录节点执行 GPU 推理。

**MeSH**：schema483 / `MESH_L14_24_DIRECT_S2`：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010910036951267/formal/checkpoints/model--step-4264.ckpt
```

**Baseline**：schema467 / `NONLOOP_STAGE2_FROM_RELEASED`：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012053510351756/formal/checkpoints/model--step-4264.ckpt
```

按精确模型 key 分发到已验收的 strict model-only loader。核完整训练合同、schema/route/run/Core 范围、发布初始化 SHA、冻结参数、已学 Projector/32 层/FinalNorm/六 router、embed-head 绑定和状态库存；不按文件名相同或 tensor shape 相同混用模型，不读 optimizer 或训练数据恢复状态。

MeSH 为 L1–13 → L14–24 两遍 → L25–32，Full 共43次 block，Early32次；Baseline 原生32层单遍，无伪造 Early。MeSH Early 用第一轮写入后的 memory 与**正常第二轮入口 query**计算原 `read_final`，直接进入完整八层 Coda。所有干预均使用同一份483权重。跨模型 Early 与 Baseline 的差异仍包含训练方法和最终权重差异，不能单凭这一比较断言只来自循环训练。

## 2. 输入、音频和区域的精确定义

原始 MMAR metadata 顺序、native lowercase/pruned BPE、` answer: ` cue、裸小写选项字母概率保持。GT、转写与 donor 选择信息不进入模型 prompt。FP32/batch1/eval/inference_mode/noAMP/noTF32/noKV，不截题选。只测下一个选项字母位置，**不是官方自由生成准确率**。

| 区域 | 位置或内容 |
|---|---|
| `sep1` | 多模态 prefix 的第0位置，音频之前的特殊 SEP |
| `audio` | 第1–50位置，Whisper pooler/本模型 Projector 输出 |
| `sep2` | 第51位置，音频之后、题目文字之前的特殊 SEP |
| `question` | 实际 BPE 归属题干的 token |
| `options` | 选项标签与选项正文 token |
| `answer` | `answer:` cue，**包含最后一个预测字母的 readout 空格** |
| `format` | 其余独立的文本格式/分隔 token，不含以上区域；可能为空 |

七区域互斥且覆盖完整 prefix，旧五区域中的 `sep = sep1 + sep2 + format`。不按字符间隔猜 BPE 所属；混合且归属不明的边界会失败。位置使用0-based，层号在文档使用1-based。因因果顺序，SEP₁ 不能读取音频；SEP₂ 不能读取后面的题干和选项。这约束了后续机制解释。

音频均为 SoundFile FP32 → 各声道16k重采样 → mono → 前30秒/右补480000 → 真正的 Whisper/pooler/Projector，得到50个音频 token。

- `correct`：本题原音频。
- `silence`：处理后波形全零，保留本题原有效长度与 padding mask，经过真实编码器和 Projector。不是把 audio embedding 清零。
- `donor`：其他题音频。源视频/音频内容不同、同 source fold，优先匹配有效时长。它是**错配音频**，不保证在语义上一定否定正确选项。

Donor 在任何模型结果出现前生成：canonical URL source group（YouTube 视频 ID、Bilibili BV/av 等）分为5折；每折内确定性二分图匹配，排除同题、同 source、相同 encoded SHA。每个音频恰作一次 donor。候选按有效时长对数差排序，通过增广路径取得可行双射；**不声称全局最优时长匹配**。未用 GT、类别或模型 logits。记录实际时长误差与 ≤5%/10%/20%/更大四档，后续必须做时长匹配质量和严格时长子集敏感性分析。全部置换共用同一 donor。5折同时为后续按 source 划分校准/估计提供固定分组。

CPU 准入会流读音频 bytes/SoundFile header 生成 SHA 与 donor plan；五任务使用同一 sealed plan。worker 使用前/运行中/结束时检查音频身份。跨模型打包时核对实际 processed waveform、mask、features 与 encoder 身份相同。

## 3. 实验条件清单

### A. 联合行为 panel

`correct|silence|donor / r00..r(K-1) / full|early`；Baseline 最后一段为 `native`。每个视图重新构造并分词 prompt；保持选项内容身份与空重复槽，不把 GT 重排后泄漏给输入。

逐条件保存候选 raw logits、受限 softmax 概率、内容对齐 logits/概率、letter mass、全词表/受限 NLL、entropy、Brier、gold margin、正确项排名、预测原内容身份。后续不需要新推理即可计算：

- Full−Early 的净准确率、错→对/对→错、早期正确项排名分层、信息改善与过度自信。
- 同题 correct 相对 silence/donor 的正确内容 log-probability 优势，以及第二轮使该优势改变多少。
- 上述修正向量在不同顺序的内容对齐余弦/相关性、正确项方向一致性、全顺序稳定率。
- Baseline 的同输入表现、字母/位置偏好与音频敏感性。

准确率保留全部1000题；唯一正确槽可映射的995题计算 GT 概率指标。5题无唯一映射时概率指标记 unavailable，准确率计错；不删题。后续校准应在 source 隔离的训练折拟合温度、在留出折评价，并给配对/source 聚类不确定性；本远程包不拟合 lens 或校准器。

### B. SEP / 区域与注意力 panel（25条件）

1. `full, early`。
2. `drop_audio/question/options/answer/sep/sep1/sep2/format`：在同次正常第二 Core 状态上只将指定区域从 H_F 换回 H_E，其余位置保持 H_F。
3. `attn_options_audio, attn_answer_audio, attn_answer_options`：只在第二轮 L14–24 全部头，屏蔽对应 Query→K/V 边为负无穷并重新 softmax，因果 mask 保持。**Options→Audio 表示 Options 查询 Audio，信息方向为 Audio→Options**。不修改第一轮或 Coda。
4. `sep2_silence_raw/matched, sep2_other_raw/matched`：固定正确音频 recipient 的 H_E，只替换 SEP₂ 的 ΔH；donor 是同题静音或预配对其他音频。`matched` 按每 token 将 donor **增量**范数匹配 recipient 增量范数，不匹配总残差状态范数。SEP₂ 在文字之前，donor 题目文字不能影响该状态，所以“本题 prompt + donor 音频”的 SEP₂ 等价于该音频在 donor 题目中的对应 SEP₂。
5. `sep1_scale_0.25/0.5/2, sep2_scale_0.25/0.5/2`：方向固定，缩放 ΔH。λ0复用 drop，λ1复用 Full，不重复计算。
6. `self_sep2` 自恢复与 `cross_sep1` 跨音频 SEP₁ 阴性对照。

区域移除直接在 HF/HE 间选择，避免不必要的差分舍入；需替换/缩放时用实际 FP32 `Δ = H_F−H_E`。加性恒等式、端点、native Full 与显式因果 mask 对照只记录差异，不因微小 FP32 残差设置严格容差失败。

`sep_vectors/row_*.npz` 只保留 SEP₁/SEP₂/format：位置、区域、三种音频的 H_E/H_F/Δ/单位Δ，以及实际 **L25 input RMSNorm** 后 H_E/H_F。逐条件还存范数和 raw/postNorm 余弦。大范数本身不是贡献证明：RMSNorm 与残差路径都存在，应结合方向、范数匹配 donor、尺度曲线和行为变化判断。

### C. 第二轮通路恢复 panel（20条件）

正常 N；受损 K 为第二轮全部 L14–24 阻断 Options→Audio。共用正常第一轮后的 memory、第二轮入口和 router query。

- `restore_end_{options,answer,options_answer,other,audio,question,sep1,sep2,format,all}`：在第二 Core 最后一层输出、**write_1 前**，只恢复正常轨迹对应区域，再按正常已学 write/read 进入 Coda。`other` 是 Options/Answer 之外的区域。
- `self_end`：受损状态恢复自身，应复现 K；`restore_end_all` 应复现 N。
- 中间恢复：受损轨迹执行至物理 L18 完整 block 后，将 Options 换成正常轨迹同层 Options，继续 L19–24，Options→Audio 仍被阻断。
- 2×2：中间 Options 恢复/不恢复 × 后半段 L19–24 Answer→Options 阻断/不阻断；额外给 norm-matched Options 恢复版本。
- `normal_late_AO`：正常轨迹仅阻断后半段 Answer→Options，量化该边的一般破坏效应。

后半段两种 mask 取**禁边并集**，不会因添加 AO 屏蔽而重新开放 OA。中间恢复的 `normmatched` 匹配受损轨迹 Options **总状态**的逐 token 范数，与 SEP donor 增量范数匹配含义不同。

Full/Early/damaged + 10末端恢复 + self + 4中间恢复 + damaged_late_AO + normal_late_AO =20。若中间恢复有效且被后半段 AO 阻断削弱，在相应控制下支持 Audio→Options→Answer→Decision 的中介解释；全区域恢复是实现阳性对照，不能证明唯一通路，注意力阻断/patch 也可能产生分布外状态。

### D. Coda 分层恢复 panel（39条件）

同模型正常 Full、Early 和 OA 受损三条轨迹。在 Coda 输入边界 L24，以及 L25..32 每个**完整 block 后、FinalNorm 前**保存临时残差。

- 在 Early/受损上分别恢复正常 readout 于 L24..32，各9条件；恢复后运行真实剩余 suffix，再一次 FinalNorm/head。
- 在 L24、L28 分别恢复正常 Options、Answer、SEP₂，两个 base 共12条件。
- 在 Full/Early 两种 base 上，分别于 L25–28 或 L29–32 屏蔽 Answer→(Audio,Options,SEP₂)，共4条件。
- `self_coda` 受损 L28 自恢复；`all_coda_L28` 在受损 L28 恢复全正常状态。

L32 readout 恢复必然复现 Full，是边界/Norm 对照；L28 全序列恢复也是实现对照。局部 patch 的效果与 Full−Early 在早/晚 Coda 屏蔽后的交互，才帮助定位 L25–28 是否利用新信息；不把直接中间态接 head 当作任务结果，不把累积 readout 差异误称某层新增的全部因果贡献。

## 4. 复用范围与续跑

- L14–28 已回传结果继续用于后续跨实验分析，**不重跑旧 checkpoint**；现有粗区域结果无法事后拆分 SEP₁/SEP₂，旧 trace 不足以构造483新权重的干预。
- 不跨 checkpoint 复用旧 Projector prefix、Core 或 memory。新五任务共享 `_frontend_cache` 中冻结 encoder 的 pooled50 输出；只有 encoder 参数、encoded bytes/静音长度、环境与源码身份完全相同才复用。本模型 Projector 独立应用；Projector cache 额外绑定其参数 SHA。
- 每题内复用正常第一轮、正常第二轮、逐层正常/受损状态；区域/SEP 条件只重算 Coda；路径中间恢复只重算 L19–24 + Coda；Coda恢复只续跑对应 suffix。
- 缓存、逐行记录与 compact NPZ 有 SHA/锁/原子替换；同身份续跑只补未完成题。末尾半行先备份再恢复，完整坏行拒绝；已经 PASS 的任务再次提交只校验并复用，不再次推理。
- 数值控制不设武断 atol/rtol gate；shape、finite、实际层/router/Norm 次数、无 cache、身份与文件完整性仍严格检查。`numerical_review_required` 标记 native/控制 argmax 差异，PASS 代表完整执行和结构校验，后续仍需检查数值诊断。

## 5. 同步与远程提交

本地查看 `sync_files.txt`。其中含原有只读依赖，保证远程具有相同实现。用户自行 Git add/commit/push，本包不自动操作 Git。

远程 repo 根目录：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh all
```

`--check-args` 仅标准库预览，无权重/音频读取或 vc。正式 `all` 最多两个 CPU 模型准入 subprocess，依次完整加载并释放后才提交五个独立 vc；GPU 节点再次核 sealed bindings。模型CPU准入失败只阻断相关任务；某一提交失败仍继续其他任务，整体返回非零。

如果希望先提交联合行为、其余后续排队，使用以下命令代替 `all`（不要同时重复提交两套）：

```bash
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh joint_mesh
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh joint_baseline
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh sep
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh path
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh coda
```

组入口 `mesh` 只提交四个 MeSH 任务，`baseline` 只提交一个 Baseline 任务。只做完整 CPU 准入而不提交：

```bash
bash code/RSmol/run_samsone356m_mesh_l1424_mechanisms_3090.sh all --preflight-only
```

支持 `--output-root /path/new_root`、`--dataset-dir`、`--metadata-json`、`--audio-root`、`--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`。单模型组/单任务可显式 `--checkpoint`，多模型 all 不允许用同一覆盖路径。覆盖路径仍须匹配精确合同，不支持用本入口随意替换另一架构。重提同一任务使用相同参数与输出根，勿在运行中更改 checkout。

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l1424_mechanisms_step4264_fp32_v1/
  joint_mesh/<483的formal_run>/step-4264/
  joint_baseline/<467的formal_run>/step-4264/
  sep/<483的formal_run>/step-4264/
  path/<483的formal_run>/step-4264/
  coda/<483的formal_run>/step-4264/
  _frontend_cache/                 # 远程复用，无需回传
```

每任务有 `analysis_report.json`、`questions.jsonl`、`progress.jsonl`、`run_config.json`、`input_catalog.json`、`prompts.json`、`audio_plan.json`、`model_audit.json`；sep另有紧凑向量文件。提交日志在 `code/RSmol/log/samsone356m_mesh_l1424_mechanisms/`。

## 6. 完成检查与回传

五任务各1000题，`analysis_report.json.status=PASS`；只完成部分可先按单任务打包分析。

```bash
# 纯CPU/标准库：核文件、条件覆盖、指标重算、跨任务身份与锚点
bash code/RSmol/samsone356m_mesh_l1424_mechanisms/run.sh pack all --verify-only
# 校验后生成紧凑tar.gz
bash code/RSmol/samsone356m_mesh_l1424_mechanisms/run.sh pack all
# 可选：单任务包
bash code/RSmol/samsone356m_mesh_l1424_mechanisms/run.sh pack joint_mesh
```

自定义 output-root 时 pack 也传相同 `--output-root`。all 包位于输出根：

```text
samsone356m_mesh_l1424_mechanisms_all_results.tar.gz
```

回传到 `C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis`。包含足够进行本计划统计与机制解释的 logits、输入/执行/数值审计和 SEP 小向量；不含权重、音频、frontend cache、完整 prefix、全层 trace 或注意力矩阵。新 panel Full/Early 与 joint correct/r00 的锚点逐题比较，仅记录最大差异/翻转供复核；不因极小 FP32 波动中断打包。

## 7. 本地验收与科学限制

测试文件：`tests/test_samsone356m_mesh_l1424_mechanisms.py`，验证启动器 `tests/validate_samsone356m_mesh_l1424_mechanisms.py`；报告 `audit_reports/samsone356m_mesh_l1424_mechanisms_validation.json`。测试使用现有 `.hrm_test_runtime`，不安装下载；启动器仅适配现有 TorchAudio 可选原生扩展的本地 ABI 不兼容，生产音频后端不改。

覆盖真实小型32层/43次执行、两后端独立 Full/Early、三种注意力屏蔽与禁边并集、中间状态恢复、真实 Coda suffix/单次Norm、完整 BPE 与 WAV、缓存身份/损坏拒绝、实际五任务夹具中断续跑/完成复用/紧凑打包、两个 exact loader 的真实训练producer模型恢复与错误状态拒绝。夹具只检验功能正确性；**生产权重、完整真实音频、3090显存/吞吐、真实 vc 和准确率未在本地运行**。

历史457与新483的粗区域/联合条件可以配对比较；本轮只在483新增的精细 SEP/恢复条件，没有457同条件时不能声称架构间因果差异。静音、错配音频、attention KO 和 patch 都有分布变化限制；用阴性/阳性、范数匹配、时长敏感性与内容对齐结果共同判断，避免仅凭大范数、平均 NLL 或一条恢复曲线断言完整推理链。
