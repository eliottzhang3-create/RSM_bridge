# Samsone356M：Audio→Options / Options→Answer 注意力敲除研究计划

日期：2026-12-07。状态：**用户回传v4 full_s2/MMAR原生参考logits差异0.041691导致1e-4检查失败，ReasonAQA也有类似问题；按最新明确要求四组取消数值一致性硬门槛，仅保留诊断，25项离线CPU验证通过。正式forward/mask/backend/指标保持，仍8×3090且不核音频hash，使用独立v6_8gpu_no_audio_hash，真实集群效果待验证**。旧original分析保留，不改写旧输出身份。执行与提交命令见 [README.md](README.md)。下文为当前设计约定及解释边界。

本地 Windows 仅保存核心代码；经 GitHub 同步远程 Linux。生产 checkpoint、数据和 GPU 运行均在服务器。本实现独立于已有参数回退、tracing、angular 及训练路线，原有运行代码和输出身份保持。

## 1. 范围与已确认选择

比较同一个原生 32 层单程 Samsone356M 的两个 checkpoint：

| 标记 | 固定来源 |
| --- | --- |
| FT | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt` |
| Original | `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` |

两个数据集分别分析，不先混合：

1. **从完整 MMAR 1000 题中保留GT匹配合法选项的题**，记为M；原 metadata 顺序、ID、选项次序和空槽保持，不按选项数量过滤。
2. **此前固定 ReasonAQA5000 题池中的 MCQ 子集**。只做 `audiocaps_mcq` / `clotho_mcq`，排除yes/no和不能匹配有效选项的GT；不重新抽样、不从池外补题。保留数量R在服务器读取原采样manifest后确定并封存。

每个模型、每个数据集均使用相同题号和题序。没有“clean 答对”“静音答错”“正确答案概率升高”等筛选，也不使用原 tracing 选出的 500/1000 合格子集。

## 2. 论文方法与本项目适配的边界

主参考：[Tracing Audio Grounding and Answer Selection in Audio LLMs，arXiv:2609.04637v1，§2.1/§2.3](https://arxiv.org/pdf/2609.04637)。作者的[项目页](https://hyebin-c.github.io/projects/tracing/)提供方法和结果概述；本次在该页未发现对应实验代码入口。

论文在选定层、所有注意力头上，将目标 query 对来源 key 的 pre-softmax 分数设为负无穷；主指标是有效选项标签间归一化后的正确答案概率变化，主窗口宽度为 9，居中并在两端裁剪。此次采用该方法，在 Samsone 和本项目数据上建立独立实验。

实现参考还核对了论文引用的 [Map the Flow 官方注意力干预源码](https://github.com/byminji/map-the-flow/blob/main/analysis/causal_intervention_tools.py)：query 行 / key 列的因果 mask 干预以及最后 prompt 位置的读出。该源码属于另一项研究，不能称作本论文的完整官方实现；其全词表概率处理也不替代主参考论文的有效标签归一化指标。

以下明确属于我们的适配或新增约定：Samsone 的具体 token 分组、首答案预测位置映射、精确提示句、FP32、逐数据集报告、置信区间、原始标签概率质量诊断及工程验收。论文未提供的边界细节会写入合同，不假称已从作者代码确认。

## 3. 冻结数据与 GT

### MMAR

以 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR/MMAR-meta.json` 和 `mmar-audio` 为权威来源，复用已有完整MMAR的官方metadata/scorer审计与encoded音频路径定位，不再计算音频文件fingerprint。

核对全部 1000 唯一 ID、原顺序和四类计数：Signal 43 / Perception 404 / Semantic 412 / Cultural 141。原空选项保留字母槽，空槽不进入有效答案标签 softmax，不能压缩后重新编号。题面、有效性与 GT 映射保留原始及规范化审计。

GT 必须唯一映射到合法原选项槽；精确正文或明确标签及其正文核对，不做模糊语义匹配或用模型猜GT。按用户最新授权，对未映射/歧义GT排除并完整记录原ID/行号/问题/答案/选项/原记录和原因，实际M用于统计和图；不补样、不改原metadata、不自动纠正标签。已知ID `BV1NtQuYTELJ_00-00-00_00-00-26` 的American换行Colombian同样排除，没有题号特例。合法两选项等照常保留。全部被排除才停止；来源/音频/scorer/token/span/权重/环境错误仍停止，scorer字段格式异常仅在已排除GT/选项行且其余artifact审计通过时允许，保存原FAIL审计。

### ReasonAQA

权威题池为此前选出的：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/test_close_ended_sample5000_seed1234_v1/manifest.json
```

可复用同源 `data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json` 或完整 Samsone native5000 manifest 内的音频引用，但必须核对其来源 SHA 和全部原题 ID/记录与上面的 5000 一致，不能只因路径名称含 5000 就认可。

冻结时保存：原 5000 IDs、源 manifest/hash、原记录 hash、保留 MCQ ID/原始行号、全部排除 yes/no ID/原因、两 MCQ 来源计数、最终 `R` 和 retained inventory SHA。保留原题序；允许另加紧凑实验索引，但原题号不变。

MCQ GT使用原 `answer` 明确的A–D字母并核对其正文，重复选项正文有明确标签时不会更改正确槽；不合法GT排除并记录。解析题目和选项必须校验唯一合法A/B/C/D边界，边界歧义仍停止并报告。若记录含不同第二音频，先报准入失败，不能擅自忽略。

本项目旧 Mizar/native tracing manifest 的 token IDs、EOT、PAD17、固定256、筛选分数和 hidden states 不进入本实验。只复用原始题目、选项、GT 槽与音频引用；统一重新分词。

## 4. 模型、精度与输入

- Original：完整发布 checkpoint strict 加载，BF16 保存值精确转换为 FP32。
- FT：先构造发布模型，再按现有 `samsone356m_s2_eval` 的 full/schema1 合同严格恢复 FT；校验 route/recipe/geometry/step12789/cursor[3,0]、合同自身 SHA、初始化 SHA、完整 state 键/shape/dtype/finite、冻结原值/checksum 和 embedding/head tie。只恢复模型；不恢复 optimizer、scheduler、RNG，不扫描训练集。
- 两者都是原生 L1→L32，hidden960、MLP2560、15 query heads / 5 KV heads、34111 裁剪词表。没有循环、concat gate、LoRA 开关、删层或权重回退。
- 参数/前向 FP32、eval、inference_mode、batch1、seed1234、AMP off、TF32 off，dropout 关闭。两者采用同一注意力 backend 与 mask 形状。
- 音频沿用 SoundFile FP32 解码、各声道16k重采样后mono、首30秒/右补480000、原 Whisper50 audio tokens / projector / 两学习 SEP。每个模型每题只构造一次 clean prefix，所有干预复用该 prefix。
- **不能跨 Original/FT 直接共享 projected prefix**：FT 的 projector 已学习；两模型的 prefix 必须各由自己的完整参数构造。可共享的只读音频/编码器缓存必须另有严格相同值证明，首版不依赖此优化。

本次为首答案标签概率分析，在原问题和原序选项后追加固定句：

```text
Reply only with the correct option letter.
```

然后执行原生 Samsone 规范化，并精确追加 ` answer: `。没有 system/chat 模板、题末 EOT、固定256补齐或提前插入答案。新增句属于本实验协议，不修改已有自由生成评测题面。本实验的 label accuracy 不冒称原官方 MMAR 自由生成分数，也不拿旧 free-generation 结果充当这里的 baseline。

候选统一是裸小写 `a/b/c/d/...`，空槽无候选。已用仓库实际完整 tokenizer 与裁剪映射进行本地静态核对：a/b/c/d 的原 ID 为81/82/83/84，对应 pruned ID55/56/57/58；带前导空格的 ` a` 是不同 token，不混入求和。正式预检仍对全部有效标签核对单 ordinary token、ID唯一、非特殊且在裁剪表内；不把完整 prompt+答案重新分词得到的边界混作 next-token 标签。

## 5. token 分组和因果方向

原生 prefix，采用从0开始的位置：

```text
[SEP at 0] [audio at 1..50] [SEP at 51] [text starts at 52]
```

| 分组 | 明确定义 |
| --- | --- |
| `Ta` | 50 个投影后 audio tokens，索引1..50；不包含两 SEP |
| `Tq` | 问题正文 tokens |
| `To` | 所有非空候选的标签、分隔符与候选正文 tokens 的并集；保留原选项槽关系 |
| `Tinst` | 新增输出指令 tokens，独立于问题和选项 |
| `Tcue` | 最后的 ` answer: ` tokens |
| `Ty` | **最后一个有效 prompt query 位置 `L-1`**，该位置的 logits 预测首个答案标签 |

`Ty` 是 decoder next-token 的预测读出位置，不是把 GT 或模型选出的答案 token 输入后得到的位置。用 GT 做 teacher forcing 会造成错位/泄漏，本实验不这样做。

To 不靠搜索候选正文第一次出现或粗略字符长度定位。由构造题面时保存的结构化字符区间，经原生规范化保留来源映射，再由完整题面的 fast-tokenizer offsets 映射到 token indices，最后加52。必须逐题核对全 prompt IDs 与原生 `_tokenize` 相同；跨边界 token 按明确非空白字符来源归属，真正跨两个语义组的歧义在准入阶段报错，不能静默扩大 mask。保存每个选项的字符/原token/pruned token/绝对位置清单供审阅。

两种路径：

| 实验名 | mask query 行 | mask key 列 | 保持的其他连接 |
| --- | --- | --- | --- |
| `audio_to_options` | `To` | `Ta` | question、SEP、instruction、readout 的直接音频读取不额外屏蔽 |
| `options_to_answer` | 仅 `{Ty}` | `To` | readout 仍可看 audio/question/SEP/instruction/cue；其他 query 不变 |

信息流名字写作 source→target，但 attention 矩阵实际是 `[target_query, source_key]`。To→Ta 的反向坐标在因果模型里大多本来不可见，不能误写成需要的敲除。

All-options 干预构造不得读取 gold_index；更换 GT 只能改变统计，不能改变 prompt、token groups、mask 或模型输入。

## 6. layer 窗口

主实验采用 `k=9`，中心层 `ell=1..32`：

```text
W(ell,9) = [max(1,ell-4), min(32,ell+4)]
```

共32个窗口/路径；例如中心L1覆盖L1–5、中心L5覆盖L1–9、中心L16覆盖L12–20、中心L32覆盖L28–32。两端窗口少于9层，输出和图中必须标记实际 start/end/width，不把它们画成等宽9层证据。

推荐将 `k=1` 作为单独补充分析，用于精确定位与验证窗口平滑影响；不默认增加所有3/5/13宽度，也不沿用上一项参数回退的4/8滑窗。本轮主工作量按 k9 规划，k1 是明确可追加的独立条件集。

每次从同一 clean prefix 独立完整跑32层，只有本窗口的指定边被屏蔽；不累积之前窗口的干预结果，不复用干预后的 hidden/KV。

## 7. 注意力实现与数值控制

首版采用原生 Llama attention + **显式4D additive causal mask**。在注意力模块入口给各层分别提供 mask；选中层把指定 query×key 元素设为 `-inf`，全部15 query heads一致屏蔽。5组KV按原生GQA处理，不把“5个KV头”误当作只干预5个query头。

baseline 与 KO 均走相同 SDPA backend、相同4D mask形状、dtype、连续性和 causal 设置；不让 baseline 用 `None/is_causal` 快路径、KO 用另一实现而把 kernel 差异算作效果。因果性/有效位置先固定，再仅删除允许连接；每层独立选择只读base/KO mask，不原地污染共享基底，也不预先保存32份同形大mask。用 masked_fill/where，避免 `0*(-inf)` 产生 NaN。遮挡在softmax之前执行，剩余允许key照常重新归一化；不能用softmax后直接清零且不重归一化、整组V向量归零或将音频embedding置零替代。

正式采集 `use_cache=False`，只需一次 prefix 前向的最后 logits，无需生成100 token或保留全量attention图。首版不启用 FlashAttention2、不自动切backend、不新增依赖；固定SDPA是否满足精确mask要求由本地测试和作业内 controls 验证。eager 是小模型独立参考，不是正式曲线中动态替换的fallback。

实施前和每rank作业内至少完成：

1. 原公开 API 捕获的 prefix 与新分析 prefix、文本IDs、SEP/audio位置一致；未提前输入答案。
2. 无敲除显式mask与原生未干预参考的完整34111 logits差异和top1仅记录，不设atol/rtol或top1一致性门槛；原生参考RuntimeError记录，不当作正式baseline。主指标始终使用本实验显式4D baseline。
3. 同路径观察开关、空敲除、重复、null/L32/restored逐值相等性仅作诊断，不据此中止。异常退出后无残留hook/forward覆盖；参数值、对象身份和embedding/head tie仍保持并验证。
4. 小32层Llama的独立 q/k/v→RoPE→GQA→softmax 参考，逐层验证mask只作用指定query/key/窗口，所有禁止attention权重精确为0，非目标行不额外删除连接，行仍有合法key。
5. 无因果可达边的反向干预是null control；只在最后L32做 Audio→Options 时，readout logits应保持baseline，因为该层更新后的选项输出来不及被同层readout再读取。此项对k1精确成立，不要求k9末端窗口为零。
6. mask之后无NaN/Inf输出，RoPE/position IDs不移动，32层轨迹及末尾norm一次保持。最终报告各项控制误差、mask边计数和首次失败项。

## 8. 指标、配对统计与解释

令 `z_i` 为同一题最后prompt位置的完整词表FP32 logits，`V_i` 为该题有效标签pruned IDs：

```text
p_i(c) = exp(z_i[c]) / sum_{v in V_i} exp(z_i[v])
DeltaP_m,path,ell = 100 * mean_i(p_KO_i(gold) - p_full_i(gold))
```

实际采用稳定logsumexp/softmax；统计和bootstrap在CPU FP64计算。`DeltaP<0` 表示敲除降低正确答案支持；单位是概率百分点。这里的符号与此前“baseline−condition”的参数回退drop相反，图例与CSV列名固定为 `ko_minus_baseline_probability_pp`。

每题保存全部有效候选的raw logits、归一化概率、正确标签概率、argmax、baseline/KO差值；次要指标为标签accuracy及其变化、正确→错误/错误→正确、候选margin。另存完整词表下的正确标签概率和有效标签总概率质量，识别只在极少标签质量内归一化所带来的解释限制。

Original/FT用同题配对，并报告：

```text
training_effect_path,ell = DeltaP_FT,path,ell - DeltaP_Original,path,ell
```

更负表示FT对该路径敲除更敏感；不直接等同于模型更“理解”音频。两checkpoint同时包含projector及LM更新，跨模型差异不能专门归因于某一模块的训练。

主分析是全纳入题目等题权平均，不按两模型分别答对再过滤。次要按MMAR四类、ReasonAQA两MCQ来源分组；可另报两模型共同clean正确的交集，但它是有条件描述，不能取代主曲线。

seed1234、10000次逐题paired bootstrap、点态95%CI。每次保持同题baseline/KO及跨模型配对；两数据集各自bootstrap。辅助敏感性统计按相同canonical音频路径聚类，明确unit=audio_path_clusters；不计算音频内容SHA，不检测不同路径下的内容重复。主paired统计不变；CI是点态而非32层同时置信区间。

论文有跨benchmark汇总，此处主图分开MMAR与ReasonAQA-MCQ；如追加汇总，同时明确等题权pool与等benchmark权重的区别，不能只用较大ReasonAQA样本主导一张合并图。

不能将两路径敲除结果解释为唯一且完整的音频→选项→答案中介链：残差流及其他token/层可绕行，效果可能非加性。也不据另一模型论文的层段预设Samsone的峰位置。

## 9. 四组作业与开销

独立包 `samsone356m_attention_knockout/` 按模型/数据/干预/统计分模块；原参数回退与tracing源码保持。入口按 `model=original|full_s2`、`task=mmar|reasonaqa_mcq` 显式选择，每条提交一组8卡任务。

| 作业 | 模型 | 数据 | 题数 | 每题主前向 |
| --- | --- | --- | --- | --- |
| 1 | Original | MMAR有效GT题 | M | baseline1 + 两路径×32窗口 =65 |
| 2 | FT | 同一MMAR子集 | M | 65 |
| 3 | Original | 原ReasonAQA5000内MCQ | R | 65 |
| 4 | FT | 同一MCQ子集 | R | 65 |

每作业8×pdgpu-3090 / 64CPU / 256G / 单节点，沿用原镜像与 `mellow_c8204d8`。每卡完整模型、按index%8分题，同题完成全部窗口；不训练、不包装DDP。模型/题池固定后每题音频只处理一次，baseline在两路径间共享；不同checkpoint的baseline不混用。GPU绑定在本包核验8卡，旧参数回退的4卡绑定函数保持。

k9主实验正式decoder前向数为 `130*(M+R)`，另有少量controls；这是单次prefix前向数，**不是生成轮数或GPU小时**。追加全部k1后为 `258*(M+R)`。实际M/R、序列长度、3090 SDPA显存和吞吐本地无法确认，不报虚假时长。每正式作业内先对固定少量代表性长短题做controls、计时/显存后继续全量。

## 10. 结果与恢复

独立输出根 `outputs/RSmol/samsone356m_attention_knockout_fp32_k9_v6_8gpu_no_audio_hash/`，按original/full_s2和mmar/reasonaqa_mcq分目录。输入冻结清单在独立data命名空间，两模型绑定同一筛后清单及排除审计，旧v1～v5只读。运行身份记录workers=8，结果核验八rank/八不同UUID；不跨版本/卡数复用旧rank日志。协议声明numeric_control_policy=diagnostic_only_no_thresholds；controls状态PASS只指正式采集所需结构/参数检查有效，不代表全部诊断数值相等。

路径合同remote_home_aliases_v1仅统一已观察的本用户home `/hpc_stor03/sjtu_home/jinwei.zhang` 与 `/mnt/cloudstorfs/sjtu_home/jinwei.zhang`，规范CLI资产/数据路径和解析后的音频路径，原记录/GT/URL不改。v5按用户新要求移除输入逐音频hash和额外stat、每题prefix hash、worker结束全题音频复核，音频只在推理时正常解码；原路径解析定位保留。模型/源码/metadata/固定5000/tokenizer/全部span验证保持，schema为knockout_inputs_v4，协议明示audio_hash_verification=disabled_user_requested。输入元数据真变化仍输出字段诊断，旧文件不覆盖。旧v3日志未保留重建内容，远程具体真实差异未确定。

为定位静默阶段，CPU准入打印environment/inputs/model_load/ready；token/span每250题进度；worker打印模型加载开始/结束和每题开始/完成。无音频SHA不等于跳过模型严格恢复，不承诺固定初始化时长。

交付至少两张主图：

- `mmar_attention_knockout_k9.png/.svg`：Original/FT颜色区分，Audio→Options / Options→Answer线型区分，四条曲线、零线和点态CI。
- `reasonaqa_mcq_attention_knockout_k9.png/.svg`：同一布局，标题给出来自原5000的实际R及排除yes/no数量。

另有FT−Original路径差异图、分类图、baseline/label-mass表；每张主图标记边界裁剪窗口与层号1–32。若做k1，单独文件和子目录，不与k9混平均。

数值产物包括 `run_config.json`、全题输入/分组/GT映射/offsets审计、模型恢复报告、controls、逐题baseline/KO sealed journal、`window_metrics.csv`、`paired_probabilities.jsonl`、每题×路径×中心层DeltaP数组、bootstrap报告和总summary。保存最后logits的必要候选量及诊断，不存全题全层注意力矩阵。

逐题/条件fsync与原子元数据写入；按(model,task,source_id,path,width,center)唯一标识，允许同题中断后补缺条件。partial尾先备份，完整坏行、重复、进度超前、错分片、错mask/prompt/checkpoint/source身份拒绝，不静默修复有效行。

吸取上一实验启动问题：CPU准入、落盘JSON和GPUworker统一JSON canonical identity；真实HF配置的id2label整数键序列化回归必须覆盖。每rank在Torch导入前绑定GPU，保存八不同UUID/完整覆盖；身份不等保存实际字段路径/expected/actual。CUDA可见性是执行审计，不当作CPU/GPU身份必须相同的模型字段。

CPU analyze/plot只读冻结数值，不加载权重/音频，不再申请GPU；统计参数变化用独立analysis目录。缺绘图库保存数字并明确状态，不能假报图已完成。不自动安装依赖、stage/commit/push或提交作业。

## 11. 实现顺序和验收门槛

1. **输入冻结**：验证MMAR1000与原5000来源；用户指定MCQ过滤；保存所有排除项；GT/选项span/单token标签全量CPU准入。
2. **模型恢复**：独立Original/FT完整加载；状态/初始化/FP32/tie审计；没有参数敲除逻辑。
3. **mask原语**：真实小32层/15:5 GQA形状、独立参考、两路径/边界窗口/无效槽/GT不影响输入、null/末层数学控制。
4. **首答案读出**：实际完整tokenizer和原生prefix捕获，对照一次原生首步，不喂标签；注意力控制路径一致。
5. **八进程与恢复**：真实CPU子进程穿过生产worker.main的JSON身份gate；完整条件覆盖、partial/坏行/恢复、真实差异拒绝与诊断、旧四卡身份拒绝、CPU失败零vc、空格路径与资源参数测试。
6. **数值统计**：可手算合成logits验证标签归一化/空槽/符号/配对/FT−Original/分组及CI；模型夹具得分明确标记，不能当生产分数。
7. **完整离线回归和文档**：原共享来源hash保持，Python3.10/Bash检查，图渲染检查、sync清单和RM记录。完成后才交付可执行的本地Git与远程四组提交命令。
8. **远程正式运行**：服务器GPU作业内controls通过才进行采集；以筛后全部MMAR-M和ReasonAQA-R、两模型、两路径、32窗口覆盖及analysis报告验收。CPU测试不宣称生产CUDA已PASS。

当前未访问服务器manifest/checkpoint，故R、真实分数、GPU耗时和显存均未测量。独立实现、离线验证与提交入口已交付；本地CPU证据不代表远程生产CUDA已通过。
