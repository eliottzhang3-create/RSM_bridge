# L14–28 MeSH循环深度与信息演化：MMAR内部分析

本包独立实现已确认的A/B/C/D计划。只读取完整step4264模型进行推理，保留已有训练、评测及历史实验文件。代码在Windows本地维护，经GitHub同步；权重、MMAR音频和真实GPU执行只在远程Linux。所有GPU任务由wrapper提交计算节点，禁止在登录节点直接启动CUDA worker。

## 模型与研究范围

| 标识 / target | schema | 模型 | 精确run |
|---|---:|---|---|
| A / CPU导入 | 457 | R2M5，原序训练 | formal_20261220_183725605510456 |
| B / r2_permute | 495 | R2M5，第二epoch重排 | formal_20261223_002652361309614 |
| C / r3_permute | 497 | R3M6，第二epoch重排 | formal_20261223_011442273728086 |
| D / r3_original | 466 | R3M6，原序训练 | formal_20261221_012143721659172 |

默认checkpoint均为`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/<route>/<run>/formal/checkpoints/model--step-4264.ckpt`。完整route写在config.MODELS及`--check-args`预览中。B/C使用当前严格495/497加载器，D显式使用旧466合同；不加载optimizer、scheduler或训练RNG，不重置已学Router。统一FP32、eval、batch1、无AMP/TF32/KV cache、不截断。

主比较C.E3−C.E2，同权重研究第三轮；跨模型C.E2−B.E2同时包含五/六槽、训练权重和路由差异，不能声称纯循环数效应。未训练/纳入重排版R2M6。此处只预测裸选项字母，不替代正式自由生成评测。

## 出口和干预

Mt是第t轮写入后的Memory，Xt是第t轮Core入口；w_t与当轮读Router的Query均为Xt，写入value为当轮Core输出Ut。所有出口执行本模型真实L29–32、一次FinalNorm、真实Head。

| 模型 | E1 / 32次 | E2 / 47次 | E3 / 62次 |
|---|---|---|---|
| R2 | Read(M1,Rf(X2)) | Read(M2,Rf(X2))原生Full | 无 |
| R3 | Read(M1,Rf(X2)) | Read(M2,Rf(X3)) | Read(M3,Rf(X3))原生Full |

E1不读取X3；E2不需要第三轮Core输出。采集时共享一次最长正常主干，每个出口分支执行完整Coda。一次无干预输入实际为R2 43+2×4=51、R3 58+3×4=70次Block调用；32/47/62是各出口逻辑成本，不是采集多个出口的总耗时。验证分支和P1计算另记。

R3末轮精确身份：`H3−H2=<w3,Rf(X3)>U3`。

R3第二出口变化：`H2−H1=<w2,Rf(X3)>U2 + Read(M1,Rf(X3)−Rf(X2))`。保存新增写入项、旧记忆重新加权项的范数、夹角、对总增量的投影；不把范数解释成行为贡献比例。

P0：每题全部K个循环排列（含原序，共3653视图，不是K!），分别用正确音频、同题静音、匹配时长错配音频。复用原1000题、995唯一GT、913来源组/五折、canonical donor双射，不重新配对。新B/C/D共87,672条正常出口决策。

P1：只在B/C正确音频原序1000题执行，正常状态与P0共用：

- 第二轮Options Query→Audio K/V阻断（OA2）、第二轮Answer Query→Options K/V阻断（AO2）。C保存受损E2和E3。
- C另做第三轮OA3、第二/三轮共同OA23、第三轮AO3。只屏蔽对应轮次L14–28，保留因果约束；后续Core和Router自然重算。
- 移除最后一轮Options、Answer、Audio、SEP1、SEP2区域增量，其他位置保持最终状态，只重新执行Coda。局部移除不是完整Early。
- C移除U2直接进入Final Read项；移除U2进入X3的项并保留M2后重算Core3/write2/Final Read；联合移除。联合项使用受损入口重新计算的Final Read权重。

P1共新增22,000条决策。新推理合计109,672条，加CPU导入A的21,918条，共131,590条可分析决策。D先只做P0。

## Router与几何字段

互斥主区域为SEP1/Audio/SEP2/Question/Options/Answer/format，附加Options正文与标签、每个候选正文、最后readout子集；子集不重复计总量。Answer只含答案提示及readout，不含GT。精确完整BPE offsets构建候选归属，不从正确答案或转录定位，不按正文搜索匹配重复选项。

每个Router保存区域均值、token内方差、熵分布、argmax槽计数；跨题分析可据此区分阶段固定性和内容变化。每次读取保存Embedding、Prelude、各Core来源的直接系数及加权向量范数的均值/方差，均先逐token计算；未发生来源为null。`alpha_mean_variance`、`weighted_norm_mean_variance`、`raw_norm_mean_variance`各为`[mean, population_variance]`。系数不归一化成贡献百分比。

保存相邻出口真实增量、相对范数、方向、实际L29输入RMSNorm后的距离、X2/X3距离，以及候选正文末、readout、SEP位置的完整Router向量。近零分母统计缺失数，不用0冒充有效比值；空正文保留空集合。

## 复用与输入要求

必须保留旧区域强度实验的六任务输出；本包从其中`l1428_correct/silence/donor`导入A的Early/Full，CPU核完整PASS、逐题checksum、候选概率/NLL/内容映射和旧来源，再生成紧凑reference文件，不重推A。默认旧根目录：

`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_region_strength_step4264_fp32_v1`

旧结果若在别处，提交时传`--reference-root /实际旧根目录`。新输出/reference内不可变保存catalog、原BPE描述、canonical audio_plan、三音频A决策和来源摘要，并绑定九任务。B/C/D CPU准入逐题核原生prompt/BPE与A一致，再附加候选归属。

只读尝试复用旧`--prior24-root`下的`_frontend_cache`；冻结Whisper/预处理/environment身份相同才命中。Projector以自身已学权重摘要隔离，不跨checkpoint复用投影或完整prefix。新缓存放本实验输出根目录，各音频/模型任务可共享，使用锁防止并发重复写。旧目录不修改。

## 远程提交

在远程RSLAM仓库根目录执行。先通过GitHub同步本包及sync_files列出的依赖。无需安装包或准备新训练manifest。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 零资产、零提交预览：应为9任务，每任务1张3090。
bash code/RSmol/run_samsone356m_mesh_loop_depth_3090.sh all --check-args

# 正式：CPU导入A，依次完成B/C/D的CPU准入并释放，随后提交9个独立GPU任务。
bash code/RSmol/run_samsone356m_mesh_loop_depth_3090.sh all
```

也可按模型分批提交，以下三条与上面的all二选一，不重复提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/run_samsone356m_mesh_loop_depth_3090.sh r3_permute
bash code/RSmol/run_samsone356m_mesh_loop_depth_3090.sh r2_permute
bash code/RSmol/run_samsone356m_mesh_loop_depth_3090.sh r3_original
```

单项target：`r2_permute_correct/silence/donor`、`r3_permute_correct/silence/donor`、`r3_original_correct/silence/donor`。可用`--preflight-only`执行完整CPU准入但零vc提交；不能与`--check-args`同时使用。

每任务资源：pdgpu-3090、1 GPU、8 CPU、32G、单节点；镜像`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，环境`mellow_c8204d8`、Transformers4.54.1。CPU音频前端单线程，LM在cuda:0；保留容器CUDA隔离并要求真实可见卡数=1。源码/训练seal/输入身份不一致时停止，不静默换数据或checkpoint。一个模型准入失败只阻止其任务，某次vc失败继续尝试其余并整体返回非零。

## 输出、续跑与回传

默认根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_loop_depth_step4264_fp32_v1`。九任务各位于`<task>/<精确formal>/step-4264`，包含run_config、catalog、prompts、audio_plan、model_audit、analysis_report、questions.jsonl、progress.jsonl。提交记录/准入/日志在`code/RSmol/log/samsone356m_mesh_loop_depth`。

每题提交完整全部视图及P1后fsync/checksum。中断后重提相同命令，保留相同参数与输出根，即可补未完成题；断尾先备份，完整坏行/混身份拒绝。完成重提核验后不再执行模型前向。缓存、前缀和完整hidden/attention不进入结果包。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
# 全部任务完成后，CPU核验并打包，不提交GPU。
bash code/RSmol/samsone356m_mesh_loop_depth/run.sh pack all
```

生成根目录下`samsone356m_mesh_loop_depth_all_results.tar.gz`，包含72任务文件、7份A参照文件和transfer_manifest，共80文件。只完成某个模型时可`pack r3_permute`等单独打包；all需要九任务全部PASS。将最终包回传至`C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis`即可本地分析。

pack逐任务流式核验，再核各模型同题真实waveform/mask/features/encoder身份；不要求不同已学Projector输出相同。A原始来源与导入文件都有完整摘要，归档不依赖再传历史大包。

## 数值核验与统计解释

每任务首3题、末题及续跑首题原序对照真实生产Full，保存完整词表logits误差及候选/词表argmax；另核显式因果空操作、全状态恢复、末轮增量、第二出口重加权和各来源重构。浮点差分只记录max_abs/relativeL2，不以任意atol/rtol使正常FP32大状态差分失败；shape、finite、模型身份、层/Router/Norm轨迹仍严格。行为差异标记`numerical_review_required`，分析时不得忽略。

回传后本地统一分析：每题1/K顺序平衡与原序分报；五折来源留出温度仅在正确音频训练折拟合并转移至静音/donor；同一KO因果交互用正常出口共同温度，各条件独立温度和Full固定温度作敏感性。5000次913来源组配对bootstrap，donor按122连通分量，关键微小效应做温度重拟合；八轨迹、候选回退、排名、尺度与内容变化、阶段来源矩阵和详细HTML。未检出差异不等于等价；本次范围不含动态门控训练、额外CA训练或完整λ选型。

## 本地验证

```powershell
python -B tests/validate_samsone356m_mesh_loop_depth.py
python -B tests/check_samsone356m_mesh_loop_depth_delivery.py
```

验证使用已有离线依赖、真实tiny32模型及当前BPE/小型WAV，额外复核本地真实A回传结果；生产checkpoint、完整音频、CUDA显存/吞吐及真实vc均未本地执行。验证启动器对现有TorchAudio可选原生扩展的适配仅用于CPU测试，不修改生产音频后端。

所有新Shell使用LF。不同模型、槽数、合同及训练重排策略显式绑定，不修改旧训练或评测源码；parent_sources保护当前既有依赖，历史快照原样保留。
