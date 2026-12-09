# Samsone356M concat-gate Loop 与 Full：ADQA / MMAR 配对和内部轨迹准备方案

日期：2026-12-09。范围按用户最新确认收敛：仅循环边界状态与gate；margin、熵等仅从真实尾部的最终输出计算。实现与运行说明见README.md；生产权重/GPU验证仍在远程执行。

本地 Windows 只准备代码，经 GitHub 同步；生产权重、完整数据和 GPU 执行位于远程 Linux。本文不改变原训练、原评测注册、已有结果和其他聊天的修改。

## 1. 固定研究对象与问题

仅使用两个最终 checkpoint：

```text
Loop:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt

Full:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt
```

不使用近期 step8526 的 LoRA、Suffix、delta-reentry 或层内双 attention 模型。加载分别沿用 concat-gate schema2 与 full schema1 的 strict 恢复合同。

本轮只回答：

1. 相近总分是两模型几乎做对同一批题，还是 Loop 的获益与损失相互抵消？
2. Loop 的第2、3遍是否产生有效状态更新，更新在哪里发生？
3. 相同 Loop 权重下，增加循环遍数是否改变经过真实尾部后的答案倾向？
4. gate 的幅度、候选更新和有效更新，如何与上述变化对应？

四组属于结果分组，组内相关性不能作为机制的独立因果证明。两模型的 projector、前13层、core、尾7层和 final norm 均分别微调过；两个最终 checkpoint 的差异不能归因于单独的循环结构。

## 2. 冻结数据与两套观测口径

### 2.1 全量清单

ADQA 使用远程 `data/ADQA/eval.jsonl`，按现有副本为3000题；MMAR 使用 `data/MMAR/MMAR-meta.json`，1000题。路径都相对于远程 home。每题主键为 `(dataset, original_id)`，同时保存原始行号、原记录、相对音频路径、问题、原序选项、GT、类别、槽数、非空槽数、同文选项组及 gold slots。

清单须在读取模型预测前冻结。不得按模型对错、选项数、答案长度、音频长度或 label mass 筛题。两模型及两套题面使用同一题清单。

ADQA 必须覆盖已发现的真实边界：

- 2/3/4/5槽分别44/5/2944/7题，不简化成四选一。
- `eval_0371` 的a槽为空，保留原槽，正确位置仍为b。
- 75题重复候选，4题重复GT位置；gold保存为集合，不取第一个位置。
- 音名D/G正文与标签的歧义，沿用 v3 的原文正文优先规则。
- 原生 ASCII 规范化涉及的 Unicode 候选只使用现有唯一别名规则；不改原文。
- 已审计20段超过30秒，继续原首30秒处理并记录裁剪标志。

MMAR 的 GT 未必能映射到候选。所有1000题仍进入原生生成、官方评分、四组及不依赖GT的状态/gate/熵分析。对于无法确定正确候选语义组的行，仅将依赖 gold slot 的 margin、正确概率、标签准确率记为不适用，保存原因与原记录；不得借此改变官方1000题分母。多个位置属于同一正确正文组时可作为 gold set，不要求位置唯一。实际有效题数由 metadata 审计确定，不预填995等数字。

复用已有 ADQA 审计及元数据摘要，不新增全库音频内容 hash 或预解码。canonical 相对路径与已知远程挂载别名规则保持一致。新计划不额外保证同路径音频内容未被修改；该限制需进入运行身份说明。

### 2.2 NATIVE：解释既有行为的主口径

完全保留原题面、原序选项、原生规范化和精确 ` answer: `。FP32、batch1、seed1234、eval/inference_mode、无AMP、TF32关闭，原生音频前端及34111裁剪词表不变。原生 greedy / beam1 / max_new_tokens100 / EOS0，保存原始回复和生成 token IDs。

在这个题面下：

- 用完整生成与既有评分器确定主四组。
- 全题采集循环边界状态、gate，以及 T0～T3 的下一 token 真实尾部读出；不做直接lens。
- 保存完整词表熵、top-k、相邻分布 JSD。
- a～f 的概率可保存为格式倾向诊断，不能默认解释为正确答案概率；模型可能输出多 token 选项正文。

ADQA 使用 `adqa_choice_exact_text_or_explicit_label_v3`，明确是本项目本地Top1。MMAR 使用当前封存的原官方 `evaluation.py`，回复原样进入 scorer；逐题正确性调用同一 `string_match(answer, prediction, choices)`，逐题求和必须复现其总体及分类结果。不能另写一个“近似官方”的解析器。

### 2.3 LETTER：可比选项读出的诊断口径

固定在原题后增加 `Reply only with the correct option letter.`，再走相同原生规范化和 answer cue。该协议独立命名、保存完整 token IDs；不是原官方自由生成评测。

全题、两模型均做一次 prefill 分析，不需要再生成100个token。沿用原始槽位标签，不因空槽重编号。通过实际 tokenizer / pruned mapping 验证原槽标签的普通单token ID、大小写与空格形式；固定读出同一套小写裸标签，不混合不同 token ID 的概率。

该题面也采集完整同类轨迹与 T0～T3。选项argmax是强制在原槽标签中选择的诊断Top1；它不等于完整词表 greedy，也不证明模型遵循了字母指令。同步报告原槽标签总概率质量，以及完整词表top1是否为标签，不按这些数值筛题。

LETTER用 Loop-T3 与 Full 标签Top1另外生成四组，保留与NATIVE主四组的4×4对应表及不适用行。原生组内的LETTER曲线需显式标为跨题面关联；直接解释原生模型运行过程时用NATIVE轨迹。

采用两套题面的理由：原生回复可能是正文，直接把下一token的a/b概率称为选项信念会混淆输出格式与答案判断；只改成字母题面又无法直接复现原生行为。本轮不额外加入候选全文teacher-forcing评分或题面排列实验。

## 3. 准备逐题配对与四组

NATIVE每题保存：两模型原回复/IDs、scorer结果、有效/无效解析状态（如评分器提供）、输出形式诊断及长度。配对按ID连接，核对两边原记录及题面token身份，不能按完成顺序直接zip。

四组为：

| 分组 | Loop | Full | 用途 |
|---|---|---|---|
| both_correct | 对 | 对 | 额外循环是否只提高置信度或维持原判断 |
| loop_only | 对 | 错 | Loop新增做对的题 |
| full_only | 错 | 对 | Loop相对损失的题 |
| both_wrong | 错 | 错 | 无效更新、稳定错误或后续候选案例 |

每个数据集分别满足：四组总和=N，Loop正确数=both_correct+loop_only，Full正确数=both_correct+full_only；准确率差=(loop_only-full_only)/N。另报不一致率=(loop_only+full_only)/N，区分低变化与大幅互相抵消。

同时报告MMAR四category及modality、ADQA真实存在的来源字段、原槽数、重复候选及输出解析状态；ADQA没有的类别不自行编造。类别/小组样本量随表保存。

优先只读复用已有完整原生输出。需核对精确checkpoint、全部ID、题面token、FP32/前端/生成协议及scorer版本，重新在CPU评分；不能只信文件名或PASS字样。缺失或身份不符的单元独立补跑，旧结果保留。

已确认可检查的输出命名空间：

```text
Loop MMAR: outputs/RSmol/samsone356m_s2_concat_gate_eval_fp32_step12789_v1/l14_25x3_concat_gate/formal_20261204_162009193873395/step-12789/mmar/
Full MMAR: outputs/RSmol/samsone356m_s2_eval_fp32_step12789_v1/full/formal_20261203_171653358432114/step-12789/mmar/
Full ADQA: outputs/RSmol/samsone356m_adqa_eval_fp32_v1/full/formal_20261203_171653358432114/step-12789/adqa/
```

这些是待远程检查的路径，不代表结果已经完成。现有ADQA注册只有delta/full/original，没有本研究的concat-gate Loop，因此不能运行该包的all作为本实验。未来使用独立分析包注册精确Loop loader并复用ADQA数据语义与v3 scorer。

## 4. 状态、位置与 gate 观测

以下层号使用1-based：

```text
X -> L1:13 -> H0
H0 -> L14:25 -> C1 -> gate(C1,H0) -> H1
H1 -> L14:25 -> C2 -> gate(C2,H1) -> H2
H2 -> L14:25 -> C3 -> gate(C3,H2) -> H3
H3 -> L26:32 -> final RMSNorm -> actual lm_head
```

共享gate实际为 `G_t=sigmoid(W concat(C_t,H_(t-1))+b)`，实际融合实现为 `H_t=G_t*C_t+(1-G_t)*H_(t-1)`。观测不替换该计算，不重新初始化gate。

全题固定采集 H0/C1/H1/C2/H2/C3/H3，不采集逐层状态或逐层logits。Full仅保存L13、L25、L32三个pre-final-norm参考边界；Full没有C/H/gate的同构含义。56/32次逻辑block仅用于执行计数验证，不作为逐层分析横轴。

主读出位置r是最后一个有效prompt token，其logits预测第一个答案token。GT不进入prompt。不能用区域平均向量代替r，也不能把选项正文token的局部next-token预测称为答案判断。

区域按实际原生拼接位置：首SEP、音频50个token、次SEP、question、各option标签/正文、格式分隔、LETTER指令（如有）、answer cue。总位置为SEP0/audio1..50/SEP51/text52起。通过规范化字符来源及BPE offset生成互斥span，跨区域token标为mixed，验证全部有效位置恰覆盖一次。r另作单点观测，不重复计入全序列区域权重。

每题、每遍、每区域及r计算：

- raw RMS / 范数，H_t与H_(t-1)的余弦，累计与H0的距离。
- 候选更新 D_t=C_t-H_(t-1)，有效更新 U_t=H_t-H_(t-1)；同时记录G_t*D_t与U_t的浮点差异供实现诊断。
- 相对候选幅度 ||D_t||/||H_(t-1)||、相对有效幅度 ||U_t||/||H_(t-1)||。
- 实际保留比例 ||G_t*D_t||/||D_t||；零分母标不适用并计数。
- gate均值、标准差、q05/q25/q50/q75/q95与逐通道汇总；分位是观测，不是中止门槛。
- 连续有效更新方向余弦 cos(U_t,U_(t-1))，检查同向推进或反向摆动。

先在每题区域内汇总，再按题等权聚合，避免长选项题在总体gate均值中获得更高权重。保留末位置与音频/文本区域分别的结果，不用一个全序列均值代表行为位置。

## 5. 真实尾部读出

H0/Ct/Ht仅分析状态几何及gate，不直接接输出头。本轮所有logits均经过对应模型的真实尾部、一次final norm和实际34111输出头；不逐层扫描margin或熵。

Loop的真实尾部读出定义：

```text
T0 = head(norm(L26:32(H0)))[r]  # 0遍core，20次block
T1 = head(norm(L26:32(H1)))[r]  # 1遍core+1次gate，32次block
T2 = head(norm(L26:32(H2)))[r]  # 2遍core+2次gate，44次block
T3 = head(norm(L26:32(H3)))[r]  # 3遍core+3次gate，56次block
```

实现要求：

1. 尾部输入是对应H_t的完整有效序列，不能只送r向量；尾部attention仍依赖前序token。
2. 所有分支保持原attention mask、position_ids、RoPE及序列位置，不重编号、不复用其他深度旧KV。本轮状态分析默认no-cache。
3. T0～T2是独立只读分支，不能修改H0～H3主轨迹；T3复用正常三遍前向的原尾部，不重复运行。
4. 正常Loop应有56次block/3次gate/1次正式final norm；额外三个尾部分支单独计数，总计77次block、4次出口final norm。不增加中间状态探针norm。
5. Full只使用自己的前向、norm和尾部；不把Loop状态接Full尾部，或反过来。Loop-T1不等于Full：其权重不同且含一次gate。

T0～T3改变的是固定Loop最终权重的推理计算深度。T0跳过整个core，T1/T2不是分别重新训练的一遍/两遍模型；训练主要监督最终H3，其余出口也可能存在接口分布差异。重点比较T1→T2→T3，T0用作参考。

本轮“真实尾部读出”指prompt最后位置的真实next-token logits，不默认包含T0～T2的完整greedy答案生成。因此只有LETTER可报告原槽内强制选择准确率。NATIVE T0～T2的完整答案准确率若后续需要，必须另写对应固定深度的完整解码，不能用first-token标签命中冒充。

C_t只保存状态及更新量，不计算候选答案logits；本轮不对C_t运行尾部分支，不做gate干预，不能据此声称被gate压制的候选更新本来有益。

## 6. 指标、统计与报告

### 6.1 LETTER标签指标

令A为全部原始槽标签，含空槽；G为全部正确等价位置。z_j是对应真实token ID的logit。

```text
q_j = exp(z_j) / sum_{k in A} exp(z_k)
P_gold_cond = sum_{j in G} q_j
margin = max_{j in G} z_j - max_{j in A\G} z_j
label_top1 = argmax_{j in A} z_j
correct_label = label_top1 in G
entropy_slot = -sum(q_j log(q_j)) / log(|A|)
label_mass = sum_{j in A} softmax(z_full_vocab)_j
```

argmax平局沿固定槽顺序处理并记录；margin=0不强制当正确。空槽仍是可预测但错误的结果，不能删除后再把其概率重新分配以提高准确率。另存空槽概率、非空标签质量及完整词表正确标签概率。不同槽数分别报告，并保留每题随机标签基准 |G|/|A|。

重复正文组的概率按组内q求和，另报语义组熵（空槽作为独立invalid组）；不将其group-mass argmax偷换成原slot argmax。上述set-aware max margin与sum gold probability故意分别保存，以兼顾Top1边界和所有合法正确输出质量。

NATIVE及LETTER都保存全34111词表熵与相邻读出JSD，前者描述next-token分布，不直接等价于语义推理不确定性。LETTER主图为正确条件概率、margin、标签熵，同时展示label mass；不能仅凭熵下降认定改进。

### 6.2 主要比较

每个数据集独立输出：

- NATIVE四组规模与准确率差、不一致率、输出格式/解析失败诊断。
- LETTER Full与Loop-T0/T1/T2/T3的标签准确率、正确概率、margin、熵及label mass。
- T1→T2、T2→T3、T1→T3逐题变化；wrong→right、right→wrong、持续正确/错误、wrong→right→wrong及相反翻转。
- 分NATIVE四组的原生状态/gate/词表轨迹；分LETTER自身四组的选项读出轨迹；两协议对应表。
- 原生组内的诊断题面结果可以展示，但明确两套prompt不同。

主不确定性：同一批题ID同时重采样的paired bootstrap，10000次、seed1234、95%CI。先报全体无条件效应，组内CI作为按最终结果选择后的描述统计，不把它当独立验证。不同循环步的CI是点态区间，不宣称整条曲线均显著。小组保留n及宽区间，不拼成稳定机制结论。

音频复用的敏感性分析按canonical路径聚类；ADQA另可利用既有本地审计的字节摘要映射，不重新扫描全部音频。只用路径时明确无法识别不同路径同内容。ADQA来源包含MMAR，不把两数据集当完全独立重复证据，也不默认合成4000题总准确率。

默认主图：四组计数；T0～T3选项读出曲线；两个新增循环的成败转移表；候选/有效更新×区域热图及gate分位；原生出口词表熵与native/letter对应表。所有图标注数据集、协议、实际n和分母。案例按预先固定的轨迹类型与ID顺序选取，各类型最多5题；案例不代替全集统计。

### 6.3 解释边界

| 观察组合 | 可支持的下一步判断 |
|---|---|
| 候选更新大，有效更新小，T1～T3读出近似 | gate抑制更新是候选解释，尚未证明被压制的更新有益 |
| 有效更新明显，真实尾部读出变化小 | 更新在观测下对该读出影响有限，需后续因果方法区分冗余与抵消 |
| 正确概率增加但Top1不变 | 有连续证据变化，但未跨决策边界 |
| wrong→right与right→wrong数量接近 | 总分小可能来自获益/损失抵消 |
| T2好于T3并有逐题回退 | 与后续循环造成部分答案退化一致，不能推广到所有题 |
| 原生与字母题面结果差异明显 | 回答格式/题面干预是重要混杂，分别报告 |

本轮不做静音、attention knockout、activation patching、neuron tracing、gate alpha扫参、候选C_t尾部干预或训练新probe。

## 7. 运行、缓存与交付准备

未来新增独立分析包，复用模型恢复、原生前端及评分语义，避免直接运行现有评测all或照搬其全音频hash扫描。原始评测输出只读，新输出建议为 `outputs/RSmol/samsone356m_loop_adqa_mmar_analysis_fp32_step12789_v1/`。

四个逻辑单元：Loop/Full × ADQA/MMAR。初始按现有单卡3090评测方式设计，每单元一张卡完整模型，两个prompt在同一模型加载内处理；根据远程pilot测得显存/耗时再决定是否多卡按题分片。多卡时每卡完整模型、不训练DDP，同题所有状态和出口由同一worker完成，worker数进入身份。作业始终经项目vc包装提交，登录节点不运行CUDA。

每模型每题音频前端/encoder/projector一次后，NATIVE与LETTER复用该模型自己的音频表示；不能跨模型共享已训练projector输出。Loop每协议一条56-block主轨迹加21-block尾部；Full每协议32-block。77/32的计数只描述状态采集，不包括原生完整生成、音频encoder或输出头开销，不能用来承诺GPU耗时。

不保存全题所有token×所有层×34111 logits。持久化：

- 末位置r的FP32状态向量：仅七个Loop边界或三个Full参考边界，以及gate逐通道均值/r值。
- 每题每区域状态/gate/更新统计，分位、标签logits、概率、熵、top-k及各出口摘要。
- 少量预先约定案例的完整序列状态；其余完整序列仅在当前题GPU内用于真实尾部，完成后释放。

仅七个anchor全序列状态在L=300时约8.1MB/题/协议，4000题单协议已约32GB（未计其他内容）。所以不全量落盘。七个边界r向量约26.9KB/题/协议，另加gate通道统计，使用FP32压缩NPZ；不保存逐层向量或整词表logits。

计划产物：

```text
protocol.json / model_identity.json          # 精确checkpoint、源码、tokenizer、两套题面及前端
inputs/{dataset}.jsonl                     # 全题原记录、slots/groups/GT及span
input_audit.json / gold_unavailable.jsonl   # 不改变行为分母的内部分析适用性
native_raw/{dataset}/{model}/              # 复用引用或独立补跑原始生成
pairing/{dataset}.csv                      # 原生逐题配对与四组
letter_pairing/{dataset}.csv               # 独立标签四组及适用性
traces/{dataset}/{model}/{protocol}/       # r状态与逐题统计，分片journal
exits/{dataset}/{model}/{protocol}.jsonl   # T0～T3或Full真实读出
reports/{dataset}/                        # 全量及分组统计、CI、PNG/SVG
validation_report.json / run_report.json
```

采集journal按题立即flush，部分尾行备份后可恢复；完成行不可覆盖。断点只补相同身份缺失题，聚合核对精确ID覆盖/唯一性/协议，不接受“成功行数差不多”。已有输出、RM历史与并发代码修改保持。

## 8. 建议实施顺序与验收

1. 本地冻结协议、metadata adapter、两模型注册和输出schema；先完成真实全集metadata/原生及LETTER分词/GT集合/span审计，不加载远程权重。
2. 独立实现no-cache只读采集与T0～T3尾部分支。关键本地验证覆盖：共享层多遍hook、gate前后边界、位置/因果mask、完整序列尾部与只取r的区别、final norm一次、state不被probe改写、ADQA空槽/多gold/音名/Unicode、MMAR坏GT分母以及中断续跑。
3. 经GitHub同步后，远程检查生产权重身份和可复用原生raw。先在正式作业内处理固定ID的小批真实题（建议每集12题，覆盖选项槽数和ADQA特殊边界）；样本在看预测前确定，与正式相同路径，不形成新数据筛选。
4. 对有/无探针、T3与原正式前向保存logit最大绝对差、top1/生成IDs差异与轨迹计数。结构、shape、finite、身份和覆盖错误应停止；数值对照保存诊断，不新添任意浮点阈值自动中止。若输出行为不一致，标明未解决，不将该实现的科学比较标为有效。
5. 取得真实单题显存/各部分耗时及落盘量，决定worker配置；固定后跑完整四单元、两题面。可复用的原生生成不重跑，状态统一新采集。
6. 先完成原生全题配对和四组，再聚合内部轨迹；CPU分析可单独重跑，不重复GPU。最后逐数据集交付表、曲线、分母/缺失审计和条件性解释。

准备完成的最低标准：精确两checkpoint身份；ADQA3000/MMAR1000的行为cohort冻结；gold不可用行明确；两题面完全可重建；观测边界/真实尾部定义/统计分母固定；资源与成本由真实pilot报告；原生分数与诊断标签准确率有独立字段和标题。

实际实现、验证范围、输出结构和提交方式以README及validation报告为准。本地验证不等于远程生产checkpoint/CUDA已通过。

## 参考与实现依据

- 本仓库 `RM.md`；`samsone356m_s2_l14_25x3_concat_gate/recurrent.py`。
- strict loaders：`samsone356m_s2_concat_gate_eval/runtime.py`、`samsone356m_s2_eval/runtime.py`。
- ADQA数据/评分：`samsone356m_adqa_eval/{data,scoring,registry}.py`；`audit_reports/adqa_local_20261208/`。
- MMAR原文评分：https://raw.githubusercontent.com/ddlBoJack/MMAR/3bce090a967db576c8ad433b290a8da582d6d2a0/code/evaluation.py 。该脚本逐题string_match与总分循环应保持一致。
- ADQA数据卡：https://huggingface.co/datasets/Harland/ADQA-Bench/blob/main/README.md 。来源包括MMAR，两数据集不能默认视为独立。
- Tuned Lens：https://arxiv.org/html/2303.08112v6 。其关于直接logit lens表征漂移的讨论支持本计划将真实尾部读出与直接lens区分；本轮不训练tuned lens。
