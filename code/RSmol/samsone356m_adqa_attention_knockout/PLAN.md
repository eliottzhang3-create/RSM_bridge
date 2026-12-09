# Samsone356M：ADQA 四条注意力路径敲除计划

日期：2026-12-09。状态：**按用户确认已实现并完成本地CPU验证；未提交远程GPU。** 最新资源要求为单卡3090，见第7节。 用户已确认本轮写的AVQA实际指 **ADQA，沿用已有3000题eval集**。本地Windows维护代码，通过GitHub同步到远程Linux；权重、正式数据/音频与运行结果留在服务器。

## 1. 目标与固定模型

分别使用原发布 `original` 和此前单程全量微调 `full_s2`，观察四种连接在32层上的作用。不会切换到循环、LoRA、Suffix或近期step8526模型。

| 名称 | 固定checkpoint |
| --- | --- |
| original | `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` |
| full_s2 | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt` |

复用原 `samsone356m_eval.runtime` 和 `samsone356m_s2_eval.runtime` 的对应模型加载。full_s2调用后端model=full，按原schema1/route/step12789/完成游标[3,0]恢复完整projector+LM，只加载模型；不恢复optimizer/scheduler/RNG或读取训练全库。保持初始化SHA、全state键/shape/FP32/finite、冻结原值及embedding/head绑定等既有验证。

两者均native32、hidden960、15 query heads/5 KV heads、34111裁剪词表；FP32参数和前向、eval/inference_mode、seed1234、batch1、无AMP/TF32，不修改权重。

## 2. 已核对的方法及代码依据

方法沿用[论文§2.3](https://arxiv.org/html/2609.04637v1#S2.SS3)：在指定层屏蔽目标query对来源key的pre-softmax分数，所有头统一负无穷；比较有效答案标签内归一化的正确概率变化；主k9为居中窗口、两端裁剪。本轮四条路径是该操作在本项目的扩展，不能声称是论文原有两条主路径的原样复现。论文使用ADQA2998，本轮按用户确认使用本项目3000原题，不能照抄论文题数。

ADQA数据及字段见[官方数据卡](https://huggingface.co/datasets/Harland/ADQA-Bench/blob/main/README.md)。其Top-1 Accuracy规范与本项目敲除的标签概率指标分开，后者不是既有自由生成评测的官方分数。[DCASE任务说明](https://dcase.community/challenge2026/task-audio-dependent-question-answering)用于确认指标背景。

已核对本地实现：

- `samsone356m_attention_knockout/`：现有v6的FP32/显式4D SDPA/no-cache、字母题面、样本分片、journal和统计、无音频hash与仅诊断数值对照。
- `samsone356m_adqa_eval/data.py`：完整3000原序JSONL、原字段/安全相对音频路径、2～5槽、空槽/重复项的规则；只复用元数据入口与规则，**不调用会扫描音频内容hash的prepare/iterate/_sample**。
- `samsone356m_adqa_eval/scoring.py` 和 `samsone356m_loop_adqa_mmar_analysis/data.py`：ADQA重复正文、gold_slots集合、Question/Options字符来源与完整题面BPE的处理经验。只复用相关概念和必要的纯函数，不引入后者的循环模型/尾部出口/原生raw复用流程。

独立新增 `samsone356m_adqa_attention_knockout/` 及单卡3090入口。旧MMAR/ReasonAQA敲除、ADQA自由生成、Loop分析及已有结果全部保持，不直接扩旧包PATHS或修改共享评分器。

## 3. ADQA数据、空槽和重复正确答案

远程默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA/eval.jsonl
/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA/eval_audios/
```

按eval.jsonl原物理顺序、原ID、原question_text/multi_choice/answer及额外字段建立两模型共用的不可变清单。audio_path相对于ADQA根，保存完整相对路径；当题才与当前节点根目录拼接。沿用已有hpc/cloudstorfs同home别名规范，不将resolve后的节点绝对路径文字作为共同音频身份。

已对用户提供的本地副本 `C:/Xlance/assets/ADQA/eval.jsonl` 完成只读metadata及全题分词审计：

| 项目 | 本地实际结果 |
| --- | --- |
| 题数 / 唯一ID / 唯一音频相对路径 | 3000 / 3000 / 3000 |
| 原选项数量 | 2槽44题、3槽5题、4槽2944题、5槽7题 |
| 含重复候选正文 | 75题 |
| 空槽 | eval_0371的第a槽为空，b/c保留原编号 |
| GT可匹配 | 3000题全部可匹配；4题有多个同文正确槽 |
| 字母题面总prefix宽度 | 75～319，含52个音频/SEP位置 |
| Question / 非空Options token数 | 5～71 / 6～237 |
| 裸a～e token | original81～85，对应pruned55～59，均单普通token |

本地metadata SHA256为 `ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3`。该值用于溯源，远程正式输入仍需读取实际文件并保存其身份；不假称已访问服务器。完整审计记录在 `audit_reports/samsone356m_adqa_attention_knockout_plan_audit.json`，没有读取音频内容、解码音频、加载模型参数或运行CUDA。

全部原槽含重复项/空槽保持；空槽不进入有效标签softmax，也不作为Options目标token组，不重排剩余字母。重复候选不去重，Options包含全部有效槽。

不能直接调用旧敲除的单值gold_slot：它会把同文重复GT视作歧义。ADQA已有评测把同文正确槽都视为正确，本轮采用非空gold_slots集合：

- eval_0413：a/d；eval_1599：a/d；eval_1605：c/d；eval_2681：a/c。
- 正确答案概率为这组标签的概率之和，不能取第一个槽、平均或重标GT。
- argmax标签属于gold_slots即正确；保留各槽概率以便复核。

因此本地这3000题无需过滤或补样。若远程版本存在真正无法对应任何合法选项的GT，沿用用户此前批准的坏GT过滤并完整记录排除ID/原答案/选项/原因与实际N；必须明确版本差异、两模型同清单，不假称仍为完整3000。缺字段/重复ID/不安全路径/token跨组歧义等实现或输入错误汇总报告，不能用过滤掩盖。没有按选项数量或两模型答对情况筛题。

## 4. 题面、位置及四种干预

保持此前敲除的字母题面：原问题+原序 `a) ... b) ...` 选项，追加 `Reply only with the correct option letter.`，执行原生lowercase/ASCII/重复空白和符号规范化，再追加精确 ` answer: `。不使用聊天模板，不输入GT或已生成答案，不添加题后EOS、固定256padding或截断。与原ADQA自由生成题面有指令差异，必须重新计算这里的baseline，不能把旧自由生成accuracy/raw或旧MMAR/ReasonAQA baseline拿来替代。

序列位置：SEP0、audio1～50、SEP51、文本52起。分组为：

- Ta：50个投影后的audio token，不含SEP。
- Tq：问题正文和原问题标点的token；不含选项、字母指令、answer cue及SEP。
- To：所有非空选项的原字母、分隔符和正文token并集；空槽标签保留在题面但不在To。
- Ty：最后一个有效prompt query位置，预测下一个首答案字母；不是把答案token放进输入后的下一位置。

Question/Options通过完整题面字符来源→原生规范化来源→fast tokenizer offsets定位，不能用第一次正文搜索、单独重分词或正则猜BPE边界。新增保存question_positions，并核对与options/readout不相交、因果先后和所有原生token完全相同。本地3000已通过这些位置条件。

“X对Y的注意力”在本计划始终表示 **X是query、Y是key**：

| 用户的四项 | query目标 | key来源 | 信息流名称 | 内部path |
| --- | --- | --- | --- | --- |
| 1. options对question | To | Tq | Question→Options | question_to_options |
| 2. answer对question | {Ty} | Tq | Question→Answer | question_to_answer |
| 3. answer对audio | {Ty} | Ta | Audio→Answer | audio_to_answer |
| 4. question对audio | Tq | Ta | Audio→Question | audio_to_question |

每个窗口只把对应 `mask[target_query, source_key]` 设为负无穷，32层内被选层的15个query heads全部一致，5组KV保持原生GQA，其余因果连接和位置/RoPE不动。softmax重新归一化；不是把softmax后权重清零、不置零audio embedding或V、不删除token、不改参数。干预不读取gold_slots，改GT只改变统计。

上述四条在原序列中都是真实可达的因果边，不会误写成早期query看未来key。它们分别测试问题到选项的上下文化、预测读出对问题的直接依赖、对音频的直接依赖，以及问题表示对音频的读取；不是四个互斥的完整信息通路。

## 5. 窗口、数值和音频政策

沿用k9、中心层L1～L32，窗口 `[max(1,L-4), min(32,L+4)]`，共32个窗口/路径，边界裁剪。例如L1为L1～5，L16为L12～20，L32为L28～32。k1仅作为可选独立补充，不默认扩3/5/13或沿用参数回退的4/8宽度。

baseline与四条KO均走相同显式4D additive causal SDPA/no-cache/FP32和最后位置输出头；不把原生隐式mask快路径当作正式baseline，不自动换attention kernel。每题每模型只编码音频/投影一次、构造自身clean prefix，同一路径全部33条件复用；每个条件仍独立完整执行32层，不累积干预或共享KO hidden/KV。FT有已学习projector，不跨模型共享其输出。

继续执行用户的两项明确偏好：

1. **无音频内容hash**：不在CPU准入、每题prefix或结束时扫描音频SHA，不预解码全库。保留安全相对路径与必要存在性定位，实际读取/解码只发生在对应题推理；模型/源码/metadata/清单/tokenizer身份检查保留。
2. **无数值一致性硬阈值**：原生/显式前向误差、top1差异、repeat/null/L32等只保存诊断，不因超过atol/rtol或逐值不等停止，也不提高阈值来伪通过。正式输出NaN/Inf、无效shape/mask/token、参数被改、错checkpoint/清单或覆盖缺失等实际错误仍报告失败。

边界理论诊断：仅k1的L32，Question→Options与Audio→Question的readout应不变，因为同层其他query读不到该层刚更新后的目标表示。Question→Answer和Audio→Answer直接作用最后query，L32可有影响。此性质用于本地数学验证和运行诊断，不设生产数值拦截；k9末端窗口包括L28～31，不能强制为零。

## 6. 指标和配对统计

主指标沿用前轮，按有效非空原标签集合V和正确槽集合G计算：

```text
p_i(G) = sum(g in G) exp(z_i[g]) / sum(v in V) exp(z_i[v])
DeltaP(model,path,L) = 100 * mean_i[p_KO_i(G) - p_baseline_i(G)]
```

负值表示本次敲除降低正确答案支持，单位百分点。4个多gold行的G有两个槽；其余题G单槽，与前轮定义相同。不对原候选正文再softmax或先去重再归一化。

次要保存baseline/KO标签Top-1 accuracy及变化、correct→wrong/wrong→correct、各槽raw logits/归一化概率、full-vocab正确标签集合概率/总label mass、margin（合法wrong槽为空时null）。标签accuracy按预测槽是否属于G，不冒称已有自由生成官方评分。

每个模型/路径32点采用seed1234、10000次逐题paired bootstrap、点态95%CI。两模型使用同题配对，另在数值报告保存 `DeltaP_full_s2 - DeltaP_original` 及其paired CI。支持相同音频相对路径的cluster敏感性；本地3000路径全部唯一，该副本下不需要重复生成等价cluster统计，不通过音频hash寻找内容重复。

默认全题等权，不做clean正确/静音错误筛选；不混合此前MMAR/ReasonAQA结果。ADQA原记录只有5个核心字段，没有可靠modality/category/source时不编造分类，附表仅按原槽数/有效槽数、重复选项及多gold状态分组。数据卡说明其含已有benchmark来源，不能将跨数据集结果视作完全独立证据。

不预设符号或峰位置；敲除只证明该条件下的功能依赖。残差/其他token/其他层仍可绕行，四条效应不相加，不把FT差异单独归因于projector或某一层的训练收益。

## 7. 作业规模与独立存储

用户在实现前最新指定使用单卡3090作业，因此按模型×干预拆分，共八个独立作业。四条用户提交命令各提交original/full_s2两个单卡作业，每个作业1GPU/8CPU/32G/1node，pdgpu-3090、原镜像/mellow_c8204d8。每题在自己的路径作业内共享一次音频prefix和baseline，1baseline+32KO=33条件；不同路径作业分别重算baseline。

3000题时每作业99000次正式decoder prefill，八作业792000次，首题诊断另计。这是前向计数，不承诺GPU秒或运行时间。不使用torchrun或训练DDP，只启动一个GPU worker，必须恰有一个scheduler可见GPU。

独立命名空间`samsone356m_adqa_attention_knockout_fp32_k9_v1_1gpu`。输入位于data对应目录/adqa/manifest.json，两模型/四路径共享同一冻结清单；输出位于outputs/RSmol对应目录/{model}/{path}，各自独立锁、journal和report。保存单rank/单GPU UUID、完整题/条件覆盖、JSON规范身份；相对音频路径避免hpc/cloudstorfs挂载误报。partial尾先备份，同身份补缺，已完成后零新推理，CPU重画不需要Torch/音频/权重。

阶段日志包括环境、token/span每250题、CPU/GPU模型加载开始/结束、首题诊断和每题33条件完成，详细日志为worker.log。旧实验实现/原结果保持。当前任一路径两模型完成即生成对应对比图；八作业全部完成自动统一纵轴重画四图。可单独CPU finalize重画。

## 8. 四张独立主图

最终固定输出下列 **4张独立PNG，并各附SVG**。每张只包含对应干预的original/full_s2两条线及各自CI，绝不把四条路径的8条线叠在一图：

| 主图文件 | 图内比较 |
| --- | --- |
| adqa_question_to_options_k9.png/.svg | options对question：original vs full_s2 |
| adqa_question_to_answer_k9.png/.svg | answer对question：original vs full_s2 |
| adqa_audio_to_answer_k9.png/.svg | answer对audio：original vs full_s2 |
| adqa_audio_to_question_k9.png/.svg | question对audio：original vs full_s2 |

横轴为中心层1～32，纵轴为KO−baseline正确概率百分点，零线、实际N、k9/边界裁剪/FP32明确标注，模型颜色一致。四图采用相同横轴；默认共享可覆盖全部曲线/CI的纵轴范围以便比较，不裁掉数据。每模型/路径单独完成时先保存单线图；该路径第二个模型完成后配对，全部八作业完成后汇总四张主图。baseline准确率、标签质量和训练前后效应另存表格，不把其它指标曲线继续叠进主图。

数字产物包括输入/排除/GT集合/span审计、model/control报告、每路径逐题33条件journal、window_metrics.csv、summary.json、paired_probabilities.jsonl、delta数组、bootstrap与comparison报告。数组列顺序明确绑定path/center/start/end，不能沿用旧65条件索引导致错配。

## 9. 实施与验证顺序

1. 固定ADQA adapter和多gold集合：全3000元数据、原序/空槽/重复项、原记录/路径身份，两模型共用清单，不调用旧全音频hash流程。
2. 新prompt/span合同：保存Tq/To/Ty，复用原normalize及完整BPE，全部3000实题验证，GT变化不能改变输入/mask。
3. 四path mask及每路径33条件：独立显式Q/K/V→RoPE→GQA→softmax参考；各路径只改指定query/key/head/layer；有效行至少有合法key。
4. 原original/full_s2 strict恢复复用、原prefix/no-cache/最后位置读出，不改变模型计算和音频政策；数值只诊断，故意注入0.04差异/top1变化后仍继续。
5. 八个模型/路径的实际CPU子进程测试生产worker控制流、每路径全部33条件、条件中断续跑、旧条件/错误分片/源码/身份拒绝与具体诊断；哈希函数对音频路径设禁止夹具，确认无新增音频hash。
6. 多gold hand-computed概率/accuracy/CI、空槽不入softmax、changed GT不改mask；两个模型按ID配对与四张独立PNG/SVG检查，图例每图最多两模型。
7. 新包来源保护、Python3.10/Bash及参数完整往返、无ML纯预览/CPU分析、完整报告/sync清单/RM和四条正式提交命令（各提交两个单卡模型任务）交付。实现和本地验收见README及audit_reports，远程实验待用户同步后运行。

调研、独立代码实现、真实本地metadata/tokenizer与CPU验证已完成。远程checkpoint、完整服务器清单/音频、CUDA/3090显存吞吐、模型分数和新敲除实验均未运行；不能以本地审计或计划替代生产PASS。
