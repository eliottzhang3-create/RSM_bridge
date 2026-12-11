# MMAR：静音轨迹中的正常音频潜状态恢复

一个 **pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node** 作业，固定原Loop concat-gate step12789，FP32。全部MMAR995有效题先跑正常和逐题匹配静音基线；仅对正常T3正确、静音T3错误的全部题运行R1/R2/R3与尾部恢复对照。原生` answer: `，只比较之后首个有效选项字母，不生成完整答案、不加额外字母回复指令。

本地Windows仅核心源代码，经用户GitHub同步到远程Linux，权重/数据/音频/GPU使用远程原文件。本实现隔离新增当前包及`run_samsone356m_mmar_silence_restore_3090.sh`，复用原strict恢复和真实coda/原生MMAR995/BPE。未替用户stage/commit/push、安装联网、访问远程或提交GPU。

## 模型与筛选

固定模型：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

原发布`models/Samsone/samsone_356m_model_bf16.ckpt`初始化后，用现有schema2完整strict恢复全部LM/projector/学得gate、冻结原值/checksum、embedding/head绑定、step12789/3epochs/cursor[3,0]/recipe。不恢复optimizer/scheduler/RNG、不扫描训练库，不重新初始化gate。FP32/eval/inference_mode/seed1234，关闭AMP/TF32/cache，无训练/自由生成/teacher forcing。

MMAR原1000题按此前敲除实验同一规则保留995题，5个排除、原ID/顺序/类别/scorer完全对齐：Signal43、Perception404、Semantic411、Cultural137。对全995题保存正常和静音的T1/T2/T3，主集合固定为：

```text
S = {normal_T3 correct AND silent_T3 wrong}
```

合格题全保留、原序，不限题数、不按置信度排名，**不加normal gold probability > silent gold probability过滤**。旧tracing代码中的正概率差条件本轮不采用。GT只评分和筛题，不输入模型。

worker逐题完成两条基线后即可决定该题是否入选，并立即计算其全部恢复条件；因此不用把全题隐藏状态存到磁盘或再解码第二遍。最终selection.json由全部995题基线重建并封存；入选序号以原题序固定。若无合格题，保留完整筛选证据，明确NO_ELIGIBLE_QUESTIONS，指标记null，不补样或伪造恢复率。

## 逐题匹配静音

逐题原SoundFile FP32读取、各声道重采样16k、mono、首30秒裁剪或右补480000后，在feature extractor入口将波形清零，保持**原题完整逐样本mask**，经过同一Whisper和projector。正常/静音都保留50音频tokens、两个SEP、原文本token和位置。

逐值核对两路前端mask、有效样本数、完整非音频输入embedding和LM attention mask；静音是零波形经前端得到的表征，**不是零embedding/隐藏状态**。不使用跨题静音编码缓存；正常和静音各编码一次。仅路径存在/非空/根边界检查，不hash源音频内容或预解码全库；audit中的mask SHA只针对内存mask，不是音频文件内容。

## 状态和干预

H0是原前段L1～13结束状态；Ht是第t遍共享L14～25及对应原gate融合后的完整状态。三次gate在逻辑25/37/49后。音频区域A只含零起始位置1～50，排除0/51两个SEP和全部文本。

| 条件 | 静音接收入口 | 正常供体 | 后续保存出口 | 正式block |
|---|---|---|---|---|
| R1 | H0，第一遍开始/逻辑14前 | 正常H0的A | T1、T2、T3 | 57 |
| R2 | H1，第二遍开始/逻辑26前 | 正常H1的A | T2、T3 | 38 |
| R3 | H2，第三遍开始/逻辑38前 | 正常H2的A | T3 | 19 |
| R_tail | H3，尾部开始/逻辑50前 | 正常H3的A | T3 | 7 |

例如R2从未干预静音H1独立分支，只执行`X[A] = normal_H1[A]`。替换瞬间其余位置逐值等于静音原值，供体同题同深度，不从其他条件接力。此后全部位置正常计算，所有原gate自然重算，不冻结Options/Answer、不改gate，不复用正常轨迹候选Ct或gate值。

替换发生在保存该遍gate的`previous`之前，**残差入口也是替换后的X**。只做一次替换，不在后续每层或每遍强制写入。根据原因果结构，音频位置在后续应与正常轨迹一致，逐出口记录exact和max error诊断；不设任意数值容差。Question/Options/Answer及后SEP可随后因新的音频而变化。

每个出口均从gate后完整序列运行真实L26～32、final RMSNorm和head，只保存最后提示位置34111维logits。T1/T2沿用最终训练权重，不是另外训练的浅模型、gate前候选或逐层lens。

两条基线各70block/3gate/3norm/3head，共140block/6出口。每个入选题四条件额外121block/6gate/7norm/7head，共261block/13出口。全任务正式block为139300+121×Nselected，出口5970+7×Nselected。数值对照额外调用单独计，不混入正式量。

原序前12题两基线对原训练no-cache T3；前12个入选题四条件对原训练带临时边界hook的T3，并作同状态自替换（应复现静音）及全序列正常状态替换（应复现正常）各相应出口。Parameter只读共享，不复制GPU模型；异常清理hook。shape/finite/身份/状态/覆盖错误失败；数值误差只记录、top1不同标REVIEW_REQUIRED，不加新allclose阈值。

## 恢复率和统计

选项评分仍是有效原槽裸字母token的argmax和候选softmax，空槽原编号保留但不入候选。所有完整logits用FP64稳定重算gold概率、条件/全词表NLL、label mass/log mass、归一化选项熵、margin_top1/margin_set、最大候选概率；保留NLLfull=NLLcond-logM诊断。label mass先看均值/分位数和低于99%/95%的比例。

最终T3：入选集合正常全对、静音全错，所以恢复率就是patched_T3答对数/Nselected。

提前出口T1/T2不保证静音全错，同时报告：

1. 固定入选集合答对率=patched正确/Nselected；
2. 真正修复率=该出口静音错且patched对/该出口静音错题数；
3. 损害率=该出口静音对且patched错/该出口静音对题数。

分母为0记null，不把原本就正确算成修复。保存C→C、C→W、W→C、W→W与预测变化。R2单独看T2→T3正确保持、第三遍损害、延迟答对、均错；同时保留对应静音出口正误以判断真实修复。

比较包括：统一最终出口R1/T3、R2/T3、R3/T3及R_tail/T3；恢复后只算一遍R1/T1、R2/T2、R3/T3；恢复后算两遍R1/T2、R2/T3。保存按题配对的条件差、对静音/正常差、对尾部对照差以及四类MMAR描述统计。默认10000/seed1234共同按题bootstrap，点态95%CI，非同时区间；入选子集区间以已筛集合为条件，不声称代表全MMAR或筛选不确定性。

不使用逐题概率差除法作为主恢复指标：正常对静音错不保证gold概率差为正，不加epsilon或clip。保存入选题中非正gold概率差数，避免筛选偷加条件。

逐出口记录Audio/Options/最后answer读出位置相对静音/正常的范数、RMS、余弦、差值及距正常/静音正常差的比；零范数/零基线差记null，不用全序列平均掩盖区域变化。不落完整全序列隐藏张量；状态距离是描述，不能证明路径中介。

## 如何解释

R2/R3有效且优于R_tail，支持尾部前的循环更新帮助利用新音频。与R_tail接近则恢复可能主要来自尾部直接读取正常音频。R2/T2对而T3错支持第三遍损害；T2错而T3对可能需要额外计算，需结合静音对应出口。

R1仍在前13层之后，文本/后SEP已有静音历史，不能要求R1必100%恢复。后期恢复失败也可能来自早期文本、后SEP、混合状态兼容性或剩余计算，不足以断言丧失重听能力。恢复改善和Options变化不能单独证明Audio→Options→Answer唯一中介，后续需要额外路径干预。

## 同步与提交

本地审阅后经GitHub同步，下面命令未替用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mmar_silence_restore/sync_files.txt
git diff --cached --stat
git commit -m "Add MMAR matched-silence audio state recovery"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mmar_silence_restore_3090.sh mmar
```

纯参数预览（不导Torch、无模型/数据读取、无提交）：

```bash
bash code/RSmol/run_samsone356m_mmar_silence_restore_3090.sh mmar --check-args
```

只CPU准入：

```bash
bash code/RSmol/run_samsone356m_mmar_silence_restore_3090.sh mmar --preflight-only
```

原镜像/mellow_c8204d8，一个单卡3090/8CPU/32G/1node。CPU环境/完整输入及BPE/strict模型检查并释放后才vc，节点CPU复核，fresh worker在Torch导入前绑定唯一调度器卡；无torchrun/DDP/自动安装。

默认输出：

```text
outputs/RSmol/samsone356m_mmar_silence_audio_state_restore_fp32_step12789_native_v1/loop/mmar
```

manifest位于`data/samsone356m_mmar_silence_audio_state_restore_fp32_step12789_native_v1/mmar/manifest.json`；提交日志`code/RSmol/log/samsone356m_mmar_silence_restore/`，进度在输出根`worker.log`。

同一命令断点续跑。每题是完整事务：两基线+入选时四条件一起落原子NPZ，再raw/progress fsync。中断仅重做未完成题（最多当前一题）；完整题零新编码/前向。partial备份修复，progress从raw重建；孤儿NPZ核实验/题目/入选/出口身份后重算记录差异再替换。完整坏文件/坏行/错身份明确拒绝，不混入旧实验输出。最终复核模型完整值/Parameter/tie、源码和输入，config身份JSON往返稳定。

完成应有`experiment_report.json`：PASS、rows995、selected真实题数、exits5970+7×selected；另查scientific_status，READY不是机制假设已成立。若没有合格题明确NO_ELIGIBLE_QUESTIONS并保留筛选图和完整基线。

## 输出、重算和回传

每题一个完整FP32 NPZ：未入选6×34111，入选13×34111，包含固定出口名及完整身份；共995个文件。未压缩体积约0.76GiB加每入选题0.91MiB，最大约1.65GiB，不保存完整隐藏张量。

必须回传整个输出目录，尤其`worker/logits/`全部995个NPZ、`questions.jsonl`、`progress.jsonl`、`selection.json`、`worker_report.json`及根`run_config.json/input_manifest.json`。不要只传图表。

仅CPU重算/重画，无Torch/权重/音频依赖，也不要求保存的远程输入路径在本地存在：

```bash
bash code/RSmol/samsone356m_mmar_silence_restore/run.sh analyze mmar
```

不同NumPy的FP64归约差异只记录，FP32完整artifact为权威；实际预测不同标REVIEW_REQUIRED。缺Matplotlib保留数值退出2，不自动安装。

`analysis_b10000_seed1234/`的7组PNG/SVG：

| 图 | 内容 |
|---|---|
| screening_baselines | 全995题正常/静音三出口，筛选数量 |
| recovery_by_entry | R1/R2/R3/尾部对照的最终恢复与概率/NLL变化 |
| exit_recovery | 各可用出口的固定集合答对率及真实修复率，显示分子分母 |
| equal_post_restore_compute | 恢复后同算一遍/两遍的比较 |
| recovery_retention | R1和R2的出口间正确保持、损害、延迟答对、均错 |
| state_changes | Options和answer读出位置相对静音/正常状态的变化 |
| category_recovery | 四类MMAR描述性恢复情况，显示题数 |

另含`exit_metrics.csv`全出口、`paired_vs_silent.csv`、`recovery.csv`、`exit_transitions.csv`（含静音对应出口正误）、`state_comparisons.csv`、`gate_observations.csv`、`summary_metrics.csv`及完整`summary.json`。CSV概率和准确率是0～1，图中百分比/百分点已×100，NLL为nats。

## 离线验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mmar_silence_restore.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

真实小Loop/学得gate/完整BPE34111头/WAV：两基线和四条件全部出口对独立原训练+原生七层Llama coda，Audio50精确替换/其余入口保持、gate残差入口负对照、后续Audio与正常一致、Options传播、GT盲性、261正式block/13head、异常hook恢复、schema2完整恢复；短立体声及长WAV核零波形和原逐样本mask。完整995编排使用明确合成logits/GPU，但实际FP32 NPZ/生产fsync/fresh worker/selection/断点恢复/CPU分析；不当作生产效果。

真实MMAR1000→995元数据/冻结ID原序类别/全BPE核对，不声称本地音频tar已解包或真实checkpoint/CUDA/3090显存吞吐已验证。证据在`audit_reports/samsone356m_mmar_silence_restore_*`，来源文件原字节保护，RM仅前插。

最终完整离线CPU **13/13通过，0 skip**，主体119.470秒/验证126.641秒；548份来源文件原字节保持，生产和测试源码稳定。完整995编排夹具选中498题、9456出口，覆盖负概率差入选、提前出口不同分母、R2先对后错/先错后对、13题中断续982、完整零新编码前向、无合格题、孤儿/progress修复、坏行/坏身份/坏artifact拒绝。**498不是生产入选题数**。真实MMAR全BPE提示宽65～245，源metadata和此前冻结cohort相同。7组PNG/SVG完成夹具视觉检查，状态图纵轴从0开始避免恒定值浮点差异放大。实际Bash入口`--check-args`另用明确conda激活夹具验证，未调用vc。
