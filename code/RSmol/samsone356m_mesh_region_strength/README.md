# MeSH 区域第二轮增量强度：L14–24 / L14–28 S2-only

研究问题：当前第二轮已经传入 Coda 的增量方向，是否因贡献强度不合适而没有发挥作用？本包按用户批准计划实现 Options、Answer、Options+Answer 的强度曲线，并与正确音频、同题静音、时长匹配其他音频、全部循环选项置换交叉。

Windows 本地核心代码 → 用户自行 GitHub 同步 → 远程 Linux 权重/音频/计算节点单3090推理 → 结果回传本地统计/HTML。已有训练、官方评测、L14–28及L14–24分析代码保持原样。无自动 Git 提交、远程登录或真实 vc 提交。

## 1. 固定的两份模型

两者都是发布权重初始化、直接S2训练、最终4264步、五槽六router，无额外U的MeSH。

| key | 精确模型 | Core（1-based含端点） | Coda | Full / Early block调用 |
|---|---|---|---|---|
| `l1424` | schema483 / MESH_L14_24_DIRECT_S2 | L14–24两遍 | L25–32八层 | 43 / 32 |
| `l1428` | schema457 / MESH_STAGE2_FROM_RELEASED | L14–28两遍 | L29–32四层 | 47 / 32 |

默认 checkpoint：

```text
# l1424
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010910036951267/formal/checkpoints/model--step-4264.ckpt

# l1428
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261220_183725605510456/formal/checkpoints/model--step-4264.ckpt
```

分别调用已验收的483六模型eval loader和457发布直训S2 loader，完整strict model-only继承已学Projector、32物理层、FinalNorm与六router。核schema/route/stage/完整recipe、发布初始化SHA、4264/[2,0]/实际训练geometry、冻结/tied参数/状态库存与FP32，不恢复optimizer/RNG/训练游标。新Engine额外要求精确的对应训练MeshDecoder类，拒绝相同shape的其他循环范围。

Baseline/S1→S2旧454不新增推理。本轮不训练模型或校准器，不重新筛选MMAR。

## 2. 区域强度干预的精确定义

每个输入只正常运行至Coda入口一次，保留真实 `HE`、`HF`、`delta=HF-HE`。第一轮memory、第二轮入口、write_1与read_final权重及第二Core输出都来自正常轨迹。

```text
selected region: HE + lambda * (HF - HE)
all other positions: actual HF
```

| 区域 | L14–24 λ | L14–28 λ |
|---|---|---|
| Options | 0, 0.5, 1, 2, 4 | 0, 0.5, 1, 1.5, 2 |
| Answer | 0, 0.5, 1, 2, 4, 8 | 0, 0.5, 1, 1.5, 2 |
| Options+Answer 同步 | 0, 0.5, 1, 2, 4, 8 | 0, 0.5, 1, 1.5, 2 |

- 所有区域的λ1都是同一个 `full`，只保留一次。
- λ0直接逐位置选择真实HE，其余HF；λ1直接真实HF，避免不必要的差分舍入。
- **区域λ0不等于真正Early**：即便Options+Answer为0，Audio/Question/SEP等其他位置仍为Full。
- 真正 `early` 是所有位置使用第一轮memory、正常第二入口query的final read，执行本模型完整Coda。
- Options包括选项标签与正文；Answer包括native `answer:` cue和最终readout空格，三个token，不输入真实答案。实际BPE位置沿用已有七区域描述，最后位置归Answer。
- Coda始终处理完整序列，再单次FinalNorm/head；不是只前向被选位置，不用中间head代替任务输出。
- 不做额外范数匹配或修改router概率；λ8标记为强压力测试，可能脱离训练状态分布。

在实数代数中 `delta_i = alpha_i * second_Core_output_i`，`alpha_i=sum_b(write_b*read_b)`。因此本实验放大已传出的方向，不能单独区分writer与Final Read责任，也不能证明没有其他可被不同解码方式利用的信息。若改善，支持当前有效贡献强度不足；若无益，只能否定当前范围/方向的放大收益，不等于第二Core完全没算出信息。λ不是一个直接可实现的softmax读取概率，也不代表两个架构上的相等绝对扰动。

## 3. 六个独立单卡任务与数据覆盖

| task | 每输入条件 | 原/置换视图 | 决策数 | 已有完整旧结果可复用 | 新科学条件输出 |
|---|---:|---:|---:|---:|---:|
| `l1424_correct` | 16 | 3653 | 58,448 | 9,306 | 49,142 |
| `l1424_silence` | 16 | 3653 | 58,448 | 7,306 | 51,142 |
| `l1424_donor` | 16 | 3653 | 58,448 | 7,306 | 51,142 |
| `l1428_correct` | 14 | 3653 | 51,142 | 9,306 | 41,836 |
| `l1428_silence` | 14 | 3653 | 51,142 | 2,000 | 49,142 |
| `l1428_donor` | 14 | 3653 | 51,142 | 0 | 51,142 |
| 总计 | | | **328,770** | **35,224** | **293,546** |

“新输出”列不含少量重算的数值锚点；任务报告分别列出 `decisions_reused` 与 `decisions_new`。旧结果缺失时仍保留完整条件面板，相应条件转为实际计算，并记录事实；坏文件或身份冲突会失败，不静默跳过。任务按题提交，所有顺序与λ共用同一次该输入的主干状态，不按区域拆任务重复Core。

MMAR1000原metadata序；每题全部K次循环平移包含原顺序，保留空槽与重复内容原身份，共3653视图，非K!穷举。三种音频：

- correct：本题音频。
- silence：处理后波形置零，原有效时长与padding mask保留，经过真正Whisper/Projector。
- donor：另一题真实音频，canonical source group不同、encoded SHA不同、同来源fold、优先时长匹配的双射。

**配对精确沿用上一轮计划**：默认先读取旧483 `joint_mesh/.../audio_plan.json`，或 `--audio-plan-json` 指定；文件缺失时才按原算法重建，结果仍必须等于既定SHA `ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788`。不允许按GT/模型结果重新配对。同题所有λ、顺序和两模型用同一donor。旧计划968题时长误差≤5%，5来源折也保持，后续继续检查严格时长子集和donor连接依赖。

原native lowercase/pruned BPE/裸小写候选字母位置；GT/转写不进入模型输入。FP32、batch1、eval/inference_mode、noAMP/noTF32/noKV、CPU单线程音频前端、单3090 LM，不截题选。SoundFile FP32→逐声道16k→mono→前30秒/右补480000→Whisper pooled50→各自Projector。准确率保留1000题，GT可唯一映射995题做概率指标，其余unavailable，不删题。

## 4. 历史结果与缓存复用

默认旧根：

```text
--prior24-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l1424_mechanisms_step4264_fp32_v1
--prior28-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_second_loop_mmar_step4264_fp32_v1
```

读取范围：

- 483旧joint_mesh：全部音频/顺序Full与Early；旧sep：正确音频原顺序 `drop_options/drop_answer` 对应单区域λ0。
- 457旧s2only：正确音频所有顺序Full/Early，静音原顺序Full/Early，正确音频原顺序两单区域λ0。旧457没有donor或静音全部置换，必须新算。

导入前独立核旧PASS完整1000/条件/逐行checksum及文件SHA、原source/protocol/spec/checkpoint/assets、native prompt与catalog；483额外核完全相同donor plan。逐题核实际wave/mask/features/encoded SHA，所有存在旧结果的视图核**实际完整projected prefix SHA**。新结果每个复用决策带源run_config/questions/row/source/checkpoint摘要，打包后可独立审计，不需要将整个旧包再次回传。

CPU前端原实现不改。新包从旧483 `_frontend_cache` **只读**读取身份相同的encoder/projector receipt+NPZ；键保留原处理代码source、torch/Python/线程、音频SHA/静音长度及参数SHA。新实验source另行绑定并保护旧实现，因此不是跳过源码身份检查。encoder完全相同可跨模型用pooled50，Projector输出必须模型参数SHA相同；457自己的Projector不同就实际计算并写入**新输出根缓存**。旧缓存/结果不写入；同key新缓存使用原并发等待锁，六任务可独立排队。

此前没有持久化Options/Answer完整HE/HF，SEP小向量与trace摘要不能复原。因此每个模型×音频×顺序仍需重建正常Prelude/Core一次；复用prefix只能省前端。之后区域/λ只跑Coda。此次不保存或回传巨大全序列state cache，回传紧凑行为与几何摘要。

若不想导入任何历史决策，可加 `--no-result-reuse`；仍复用匹配前端cache与canonical donor plan，完整328770都实际计算。续跑时必须保持这一选项和旧来源身份相同，否则使用新output-root。

数值锚点每任务首3题/末题及续跑首题原顺序会重算复用结果，并做native完整词表/λ1重构对照，保存最大abs、relativeL2和argmax差异。仅数值诊断，不因任意atol/rtol失败；`numerical_review_required`提示复核。shape/finite/层-router-Norm轨迹/输入与checkpoint身份仍严格。

## 5. 保存内容与回传后分析

每题 `questions.jsonl` 包含完整原内容对齐的候选raw logits/概率、NLL_choice/NLL_vocab、entropy/confidence/Brier、letter mass、correct rank、flip身份、choice_order与执行/复用来源。条件名如 `r00/options/lambda_2`、`r03/answer/lambda_0.5`，λ1统一 `rXX/full`，真正Early为 `rXX/early`。

每个输入的Options、Answer、联合区域、单独最后readout保存：alpha分布、raw第二Core输出范数、实际delta范数、delta/HE相对尺度、delta与HE方向、逐slot写读均值与实际位置。每个干预保存残差/有效增量范数、相对HE、raw及**真正首层Coda输入RMSNorm**后的余弦和距离、scaled alpha、实际Norm epsilon。摘要含mean/min/p05/median/p95/max；不把大范数解释为大贡献。

后续在本地做：

1. 逐区域λ曲线：Accuracy、错→对/对→错、正确项排名、原始/留出校准NLL、Brier/置信度/letter mass。
2. 内容对齐修正与顺序一致性；每题先对K个视图等权平均，再跨题统计。
3. correct相对silence/donor的正确内容log概率优势，以λ1为参照做差分中差分；同时要求correct自身改善，排除仅donor更差造成假收益。
4. 条件分别在其他4个来源折拟合温度，在留出折评价；另用Full拟合温度原样应用所有λ/音频做尺度敏感性检查。主结论给来源组配对区间，关键差异重拟合温度；donor/source连接与严格时长子集作稳健性。
5. 曲线属于预定敏感度/探索；不得在同1000题挑最高λ后称已验证提升。若报告选λ策略，必须训练来源折选λ、外层留出来源折评价，并将温度拟合也限制在训练数据内。

本远程包保存足够数据，不远程拟合温度或挑λ。校准并不改变Top-1。本分析是字母位置诊断，不是官方自由生成或完整文本PPL。

## 6. 同步与六任务提交

本地代码路径为 `C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\code\RSmol\samsone356m_mesh_region_strength`，wrapper在上一级。按 `sync_files.txt` 审阅代码/依赖/测试/说明，由用户自行GitHub同步。本包不自动add/commit/push。

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 标准库预览：零权重/音频读取，零vc
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh all --check-args

# 正式：6个独立计算节点任务，每个1张3090
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh all
```

资源：`pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，沿原镜像和 `mellow_c8204d8`。CPU最多两模型依次完整准入、子进程全部退出后才vc；GPU节点再核sealed bindings，要求实际只见1卡。模型准入失败只阻其3任务，某个vc失败仍继续其余并整体非零。登录节点只CPU准入与提交，不做GPU推理。

分批可用下面两组**代替all**：

```bash
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1424
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1428
```

或六个单项**代替all/模型组**：

```bash
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1424_correct
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1424_silence
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1424_donor
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1428_correct
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1428_silence
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh l1428_donor
```

只完整CPU准入：

```bash
bash code/RSmol/run_samsone356m_mesh_region_strength_3090.sh all --preflight-only
```

可覆盖 `--prior24-root`、`--prior28-root`、`--audio-plan-json`、`--output-root`、dataset/audio/metadata及离线模型配置路径。覆盖prior根指向相应结果的总根，不是task或step子目录。多模型all不允许一个`--checkpoint`覆盖两份；单模型覆盖仍须对应精确训练合同。`--no-result-reuse`不改变科学条件，只改变旧结果来源。

重提同一task和相同参数自动只补未完成题；同身份已PASS再次提交只校验复用，不再次推理。逐题fsync/checksum、partial尾先备份、完整坏行拒绝，身份变化不混写。任务运行时勿更改checkout。并发同一task会因独占锁拒绝，不重复写。

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_region_strength_step4264_fp32_v1/
  l1424_correct/formal_20261222_010910036951267/step-4264/
  l1424_silence/formal_20261222_010910036951267/step-4264/
  l1424_donor/formal_20261222_010910036951267/step-4264/
  l1428_correct/formal_20261220_183725605510456/step-4264/
  l1428_silence/formal_20261220_183725605510456/step-4264/
  l1428_donor/formal_20261220_183725605510456/step-4264/
  _frontend_cache/  # 仅远程续跑复用
```

每任务8文件：run_config、input_catalog、prompts、audio_plan、model_audit、analysis_report、questions.jsonl、progress.jsonl。提交/节点日志位于 `code/RSmol/log/samsone356m_mesh_region_strength/`。

## 7. 完成核验、打包与回传

六任务各1000题，analysis_report.status=PASS。纯CPU标准库执行：

```bash
bash code/RSmol/samsone356m_mesh_region_strength/run.sh pack all --verify-only
bash code/RSmol/samsone356m_mesh_region_strength/run.sh pack all
```

可 `pack l1424` / `pack l1428` / `pack l1424_correct` 等单项先回传；自定义output-root时也传同一 `--output-root`。核条件覆盖、指标重算、来源证明、实际wave/mask/features/encoder跨模型一致、同模型三音频同checkpoint、canonical输入一致。

回传输出总根下：

```text
samsone356m_mesh_region_strength_all_results.tar.gz
```

放到 `C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis`，随后本地生成完整λ曲线与HTML。包含48个任务文件和transfer_manifest，不含权重/音频/前端缓存/prefix/full traces或旧全结果包。结果自身带全部必要复用决策与proof，不要求打包机器或本地重新读取旧远程目录。

## 8. 验收范围

`tests/test_samsone356m_mesh_region_strength.py` 与 `tests/validate_samsone356m_mesh_region_strength.py`，报告在 `audit_reports/samsone356m_mesh_region_strength_validation.json`；另有CLI/Bash验证报告。现有.hrm CPU环境，不安装或下载；TorchAudio可选ABI扩展只在测试启动器适配，生产不改。

验证真实tiny32层/43与47调用、eager/SDPA、独立Early参考、全部λ/区域张量构造、exact训练类、一次主干/完整suffix/单Norm、原1000题3653真实BPE/GT盲/canonical donor、真实返回旧结果35224条复用映射/指标/错来源拒绝、实际多声道WAV/native前端/只读旧cache/跨Projector隔离/坏cache拒绝、六任务三题夹具中断/断尾/续跑/完成不推理/紧凑打包、两exact训练producer恢复与坏合同/state拒绝、9入口标准库禁ML预览及真实Bash链。未读取生产权重或全真实音频，未实测3090显存/吞吐/准确率，vc和conda是显式夹具；本地CPU PASS不称为生产GPU PASS。
