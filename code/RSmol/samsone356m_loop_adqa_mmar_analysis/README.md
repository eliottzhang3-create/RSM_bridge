# Samsone356M Loop / Full：ADQA与MMAR边界轨迹和真实尾部出口

此包只比较用户指定的两个最终step12789 checkpoint。Windows本地修改核心代码，经GitHub同步到远程Linux；数据、权重、CUDA与vc作业均在远程。本地不下载权重、不安装依赖，不自动Git提交或提交远程任务。

## 固定范围

| key | 精确训练run | 恢复后端 |
|---|---|---|
| loop | `samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395` | 原schema2 concat-gate strict loader |
| full | `samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114` | 原schema1 full strict loader |

两者均取 `formal/checkpoints/model--step-12789.ckpt`，基于 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/`。初始化仍为原发布 `models/Samsone/samsone_356m_model_bf16.ckpt`。不扫描latest，不注册或调用近期step8526 LoRA/delta/Suffix模型。

只记录Loop的 `H0,C1,H1,C2,H2,C3,H3`，及每遍gate、候选更新 `C_t-H_(t-1)` 和有效更新 `H_t-H_(t-1)`。Full仅存H13/H25/H32参考边界。**不采集逐层向量，不做逐层margin/熵，不做直接logit lens。**

每个T出口都将完整H_t序列送本模型真实L26～32，再一次final RMSNorm和实际34111输出头，在最后prompt位置预测下一token。T0/1/2/3分别有0/1/2/3遍core；正常T3复用原尾部，其余额外运行三次尾部，共77次block。Full正常32次。所有位置、因果mask和RoPE保持，分析无cache。T1不是Full，T1/T2也不是重新训练的一遍/两遍模型。

margin、概率和熵均由这些**最终层输出**计算；状态anchor本身不投影到词表。T0～T2没有运行完整答案解码，不能将其标签准确率称为官方自由生成准确率。

## 数据与两套口径

- ADQA：`data/ADQA/eval.jsonl` 完整3000行，音频相对ADQA根。原序2～5槽，空槽及重复候选保留；重复GT是正确位置集合。原生评分直接复用 `adqa_choice_exact_text_or_explicit_label_v3`，是项目本地Top1。
- MMAR：`data/MMAR/MMAR-meta.json` 完整1000行，音频根 `data/MMAR/mmar-audio`，官方 `data/MMAR/code/evaluation.py`。原官方artifact审计和实际string_match保留，逐题之和核对原CLI。GT不在候选中的题仍保留在官方分母及状态分析中，依赖GT标签的指标为null。
- NATIVE：原题面/原序选项/原生规范化/精确 ` answer: `。完整原生HF greedy/cache/beam1/max100/EOS0，原回复原样评分；主四组由此确定。
- LETTER：原题后固定增加 `Reply only with the correct option letter.` 再原生规范化与answer cue，只prefill不生成长答案；用原槽小写裸字母token，强制在全部原槽中选Top1。另有诊断四组及两协议对应表。

LETTER的正确概率是全部gold位置的概率和；margin是最大正确位置logit减最大错误位置logit，空槽属于错误位置。槽熵按log槽数归一化，重复正文另有语义组熵。同步保存完整词表标签质量、空槽概率、完整词表熵、top-k及相邻出口JSD。标签内Top1不是完整词表greedy，NATIVE下标签倾向也不是选项正文的概率。

FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off，原SoundFile各声道16k→mono→首30秒/补480000→Whisper50及两SEP保持。无固定256padding、题末EOS或评测截断，GT不用于构造输入。每题通过原公开API捕获真实prefix及生成参数，音频编码一次；两题面复用本模型自己的音频/SEP段。

输入清单只存完整相对音频路径；已知hpc/cloudstorfs同home别名规范化。只做必要存在/非空检查，**不进行全库音频内容hash或预解码**；不保证同路径音频内容未改。元数据、源代码、tokenizer、checkpoint及保存的状态artifact仍绑定摘要。

## 同步与提交

本地按本目录 `sync_files.txt` 审阅需要同步的文件，提交并push。清单含原loader/vendor/配置资产等依赖，不包含权重或音频。此包不自动stage/commit/push。

远程在仓库根执行，`all`一次提交四个独立任务，各 **1×pdgpu-3090、8CPU、32G、1node**，原镜像和 `mellow_c8204d8` 环境：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh all
```

提交器先完整CPU数据/两题面审计，每模型只CPU加载一次并服务两个数据集，然后释放，才调用vc。单个数据集或模型不通过时，相关任务不提交，其余独立项可继续；报告记录vc_attempted及失败阶段。没有新增需要手动通过的smoke审批步骤。每个正式作业前12题保存数值参考诊断，随后继续全量。

若只运行单项，使用明确的dataset与model，避免重复提交all：

```bash
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh adqa --model loop
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh adqa --model full
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh mmar --model loop
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh mmar --model full
```

参数预览不加载ML库、权重或数据；CPU准入不会调用vc：

```bash
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh all --check-args
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh all --preflight-only
```

已有完整NATIVE raw默认优先只读复用：Loop MMAR、Full MMAR及Full ADQA使用原评测注册路径。Loop ADQA没有旧注册，默认补生成。缺目录或未完成raw则新生成；完整raw需通过checkpoint/metadata/tokenizer/前端/题面/逐题checksum/音频路径核对，否则明确拒绝。若保留原结果并重新生成，可加 `--no-native-reuse`；显式单项路径用 `--native-source-dir /path/to/completed/native/output`。复用后仍用当前原评分器重新评分。

输出身份不可混用。重新生成或改变协议时使用新的 `--output-root`，不要删除原输出或为续跑擅自改变参数。正式运行期间避免修改代码，否则结束时源身份校验会失败。

## 输出、续跑与CPU分析

默认根目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_loop_adqa_mmar_analysis_fp32_step12789_v1/
  adqa/loop/  adqa/full/  adqa/analysis/
  mmar/loop/  mmar/full/  mmar/analysis/
```

每模型目录有 `run_config.json`、全量 `input_catalog.json`、两题面 `prompt_catalog.json`、`gold_unavailable.json`、`questions.jsonl`、`progress.jsonl`、`states/row_*.npz`、`experiment_report.json` 及原生评分产物。每题JSON包含原始生成、两协议的边界/更新/gate统计及真实出口指标；NPZ仅FP32边界r向量与gate通道均值/r值，不保存全序列或整词表logits。

逐题原子写NPZ、checksum和fsync后追加journal。完整行与artifact均校验；partial尾行备份后恢复；只补未完成题。相同命令可续跑，完成后不会重复前向。换checkpoint、metadata、source、题面或配置要使用新目录。

每个单元完成应为 `experiment_report.json: EXTRACTION_PASS`，rows_completed分别3000或1000。数值差异无新增浮点硬阈值；shape/finite/身份/覆盖错误停止。若T3参考Top1或生成复现不一致，scientific_status为REVIEW_REQUIRED，不能据此声称机制结论已经有效。

同一数据集两模型都完成后，后完成的任务自动配对。第一项返回PENDING_PEER正常；遇分析锁竞争可CPU重跑：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone356m_loop_adqa_mmar_analysis/run.sh analyze --dataset all
```

分析不读取权重或音频，不导入Torch。`analysis/analysis_report.json` 应为ANALYSIS_COMPLETE；提供逐题CSV/JSON、四组数量、准确率差和不一致率、T1→T2/T2→T3转移、10000次seed1234配对bootstrap点态95%CI、分别按原生/字母四组的描述统计、原类别/来源/槽数等分组、路径cluster敏感性、boundary_statistics及案例ID。边界RMS/范数、gate和更新量均按题等权汇总。导出5套PNG/SVG：四组、LETTER六指标出口曲线、循环转移、gate/更新区域热图、原生词表熵与协议对应表。

两数据集分别分析，不合并成独立4000题证据；ADQA包含MMAR来源。按最终成败分组后的统计是描述性的，不能据此证明神经因果机制。小组样本量与GT不适用分母随表保存。

每个出口指标的有效n和CI都在analysis_report同名字段中；例如MMAR原生分母始终1000，而正确标签相关指标只使用可映射GT的实际题数。跨模型raw margin和熵还会受到各自final norm及输出尺度影响，优先结合模型内T1～T3变化、实际Top1和label mass解释。

## 本地验证范围

本地使用项目已有离线CPU环境，测试入口为 `tests/validate_samsone356m_loop_adqa_mmar_analysis.py`，证据写入 `audit_reports/samsone356m_loop_adqa_mmar_analysis_validation.json`。包含真实小native32、完整BPE/34111词表、学习后的共享gate、独立原生Llama尾部参考、真实WAV前端和原HF生成；完整3000/1000流程测试的生产模型/GPU准入及vc是明确夹具。具体通过项以最终报告为准。

初版完整CPU **17/17通过、0skip**，约558.5秒，运行期间源码未变。额外真实输入审计约22.3秒：ADQA原生prompt摘要与既有审计一致，3000题空槽/重复GT/音乐音名/Unicode候选规则通过；两题面宽度67～311/75～319。MMAR真实1000题元数据/原ID/类别及两题面分词通过，宽度65～245/73～253，995题可映射GT，另外5题保留原生完整分母。本地MMAR音频仅有tar，未验收其解包后的路径或音频；远程提交前会检查实际文件。复用修复后的新增回归结果见下节和最新validation报告。

本地验证不能证明远程生产checkpoint加载、CUDA/3090显存吞吐或真实研究结果已通过；这些由远程experiment_report和analysis_report确认。

## 2026-12-09：修复完整原生结果复用时的配置误拒绝

用户三个任务均在native_reuse阶段、claim_output之前报 `assets differ: text_config`；ADQA Loop没有旧生成可复用，所以未进入该比较而继续运行。原校验直接比较旧JSON配置与当前内存配置，Transformers的id2label等整数键在JSON保存后成为字符串键，导致同一配置不等。

修复对text/Whisper/特征配置采用一致JSON表示，保留全部字段与数值，拒绝JSON键冲突；仅统一已登记的hpc/cloudstorfs同home路径元数据别名。真实层数、隐藏维度、词表、RMS epsilon或音频前端差异仍拒绝，并打印具体字段和值。原生raw只读复用，checkpoint、tokenizer、数据和每题生成校验保持。

为保留已运行的旧ADQA Loop，分析器额外接受**一个已封存的原版源码身份**：原425份文件中，423份执行/配置来源必须原字节一致，reuse.py/analyze.py必须匹配本次审阅修复，统计函数还须一致。新报告保留两模型各自原始源码摘要，不改写旧Loop目录；未知旧版本或推理/指标/评分变化仍拒绝。

原425份摘要已核对发布Git提交93140d92fcb46d39fde7f63fe1551a7ffef48d24的实际blob。统计函数指纹采用Python3.10可用字段，避开3.12新增空type_params造成的差异；实际3.12/3.13离线检查均通过，不要求服务器升级Python。

修复后最终完整CPU **25/25通过、0skip，约391.2秒**，源码稳定。新增8项覆盖真实Transformers配置往返、三个失败入口的只读复用、真实字段差异拒绝、旧Loop/新Full配对与旧目录原字节不变、未知/被改动源码拒绝及Python3.10字段布局。真实ADQA/MMAR输入再审计通过。这里没有重跑远程GPU或读取服务器结果。

**先等当前ADQA Loop的experiment_report为EXTRACTION_PASS，再在远程git pull。** 运行中更新会触发它的源码变化检查。用户所报三项均尚未认领输出或生成新实验行，无需删除目录。同步本修复后只重提三项，不执行all，也不重提ADQA Loop：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh adqa --model full
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh mmar --model loop
bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh mmar --model full
```

已完成旧Loop与修复后Full的组合会自动配对。必要时仍可用前述run.sh analyze --dataset all在CPU重算；不需要为配置序列化问题使用no-native-reuse或重生成已有原生评测。
