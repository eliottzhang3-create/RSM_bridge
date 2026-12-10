# Hybrid/MMAR：43逻辑block、两次attention联合敲除，k5/k9四组

本地Windows维护核心代码，经用户GitHub同步至远程Linux；模型、数据、音频与GPU执行在远程。本包复制隔离既有Loop/MMAR敲除的数据、journal、单卡提交和统计基础，复用hybrid评测strict恢复及原训练forward。旧Loop/Full/Eureka实验、训练及评测不修改，修改前LF摘要见parent_sources.json。

## 固定checkpoint与执行结构

只使用：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x2_hybrid_attn2_fp32_2epochs_gbs64_v1/formal_20261210_013403660379866/formal/checkpoints/model--step-8526.ckpt
```

这是schema10的hybrid_attn2：32物理层、43逻辑block、69次attention、43次FFN。原始发布初始化后完整strict恢复训练state，检查route/schema10/step8526/cursor[2,0]/2epochs/实际geometry/FP32 recipe/contract checksum、初始化SHA、全部参数键/shape/dtype/finite、冻结原值及checksum、embedding/head绑定和逐值恢复。恢复全部primary/outer_g2/inner_g1/inner_g2 LoRA、26份内部gate、projector以及学得W/RMSNorm/beta/e。只加载模型，不恢复optimizer/scheduler/RNG或扫描训练S2库。

正式采用FP32/eval/inference_mode/batch1/seed1234/noAMP/TF32off/原SDPA/Transformers4.54.1。strict恢复后以共享原Parameter的只读视图调用原训练no-cache RecurrentDecoder，不复制完整GPU模型。每个条件43FFN、69attention、一次delta重入、一次final norm；原独立LoRA选择、gate和delta公式全部保持，不覆盖门控。

| 阶段 | 逻辑block（1-based） | 物理层 | 两次attention的逻辑block |
|---|---|---|---|
| front | 1–17 | L1–17 | 10、13–15、17 |
| core_pass1 | 18–28 | L18–28 | 18–19、22–28 |
| core_pass2 | 29–39 | L18–28 | 29–30、33–39 |
| tail | 40–43 | L29–32 | 40–42 |

逻辑block按一次完整block访问编号，内部第二attention不额外占逻辑编号。26个逻辑block有两次attention；窗口选中时两次一起施加该路径干预。物理L18的逻辑18/29是不同轮次，可分别命中，不能按共享模块把两轮一起敲掉。28→29为唯一delta重入边界；39→40为首轮音频和第二轮文本重组边界；17→18仅阶段边界。无旧三遍concat gate。

## 两路径与真实Suffix

| path | Query | Key |
|---|---|---|
| audio_to_options | 所有非空原槽选项标签/分隔符/正文 | audio位置1–50，不含SEP0/51 |
| options_to_answer | 原生answer冒号后已有空格读出位置 | 上述全部有效选项tokens |

对所有15个Query heads softmax前目标边加负无穷，其余允许连接正常重新归一化，不置零V/embedding。全部位置/RoPE/标准因果、5组KV及模型参数保持，GT只评分不入输入。原生prompt末尾空格预测首个答案字母；没有输入GT或自由生成。

正式baseline和KO均同形全局4D additive causal mask，再按每次实际Query start切片：main首轮start0、core第二轮start52、早期inner start52、晚期inner start=原生冒号后空格边界。原训练forward依然接收有效2D mask，内部Prefix KV来源与新建容器保持。每条件独立重算自己的Prefix KV，不跨条件复用baseline KV，内部只读固定KV不等于跨题生成cache。

物理L25–31的inner只计算Answer段，缺少Options queries，所以audio_to_options在这些inner分支实际屏蔽边数为0，main仍正常屏蔽；options_to_answer在main与inner两次都有效。审计明确记录selected_attention_calls、effective_attention_calls、zero_target_calls以及各分支logical/physical/outer/repeat/bank/query_start/query_length和removed_edges_per_head。保留原计算范围，不为制造第二次敲除而扩展Query。

## 四组条件与范围

四个组合为k5/k9各audio_to_options和options_to_answer。每组中心1–43，只在整网两端裁剪；不在阶段、重入或重组边界截断。k表示逻辑block数量，不是attention调用数。

- k5中心28：逻辑26–30，包含5个双attention block，共10次attention，其中跨首轮物理L28→第二轮物理L18。
- k9中心28：逻辑24–32，实际16次attention。
- k5中心1/43分别选1–3/41–43；k9分别选1–5/39–43。

每组baseline1+43窗口=44条件，995题时43780次正式完整前向；四组175120次，首题诊断另计。没有额外整遍组合条件。每题本模型公开前端编码一次，所有条件复用该题输入embeddings，条件之间不累积干预或KV。

## MMAR、指标与数值诊断

读取完整MMAR1000/原official scorer artifact，保留同此前Full995的原ID/顺序/类别和5个排除项。题池不按模型表现筛选、不补样或修GT；保留至少两个非空原槽，空槽不进入候选softmax或选项敲除。沿用原SoundFile FP32/各声道16k后mono/首30秒或补480000/Whisper50/两SEP，不做全库音频内容hash或预解码。

仅原问题和原序选项，经原生lowercase/ASCII/空白规范化后加精确 ` answer: `；不加额外字母回复指令。完整BPE offsets定位Options，原生最后冒号空格边界由完整token流核验，不重分词片段、不截断；使用原训练forward宽度上限1000，当前本地MMAR最大245。无Eureka模板或Samsone旧tracing的EOT。

主指标100×(accuracy_KO−accuracy_baseline)，次指标100×mean(pKO(gold)−pbaseline(gold))，负为削弱表现。只比较下一token有效裸小写字母，非完整选项序列似然或官方自由生成分数。保存各槽logits/probabilities/完整34111词表label mass、gold概率、正确↔错误、稳定NLL、gold margin=正确logit−最高错误logit、top_two_gap和归一化熵。

10000次seed1234按题paired bootstrap，两指标点态95%CI；相同canonical音频路径的重复题另出cluster版本，不按内容SHA聚类。分类和baseline正确/错误分组作描述，不将联合窗口效应相加解释为单层因果贡献。

原生训练2D/no-hook参考、重复/无观察、反向因果null、单末层逻辑43 audio_to_options及干预后恢复记录finite、maxabs、full/label top1及逐值相等性，沿用diagnostic_only_no_thresholds，不以allclose/top1硬门槛中断采集。mask/shape/轨迹/参数/正式NaNInf/缓存或身份错误仍失败。任一数值对照top1不一致，analysis.scientific_status=REVIEW_REQUIRED；PASS表示流程完成，不宣称所有诊断相等。

## Git同步与四条正式提交

本地仓库根目录审阅提交：

```bash
git add --pathspec-from-file=code/RSmol/samsone356m_hybrid_mmar_attention_knockout/sync_files.txt
git diff --cached --stat
git commit -m "Add grouped logical attention knockout for Samsone hybrid step8526"
git push
```

服务器RSLAM根目录同步后，四条各提交一个1×3090/8CPU/32G/1node作业；可依次执行或同时排队四张卡：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 5 --path audio_to_options
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 5 --path options_to_answer
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 9 --path audio_to_options
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 9 --path options_to_answer
```

已有mellow_c8204d8环境、原容器docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1；先CPU完整输入/环境/模型准入后释放CPU模型，再一次vc。计算节点复核CPU身份后，worker在Torch导入前绑定唯一scheduler可见GPU；不用torchrun/DDP。登录节点不跑CUDA，不安装依赖或联网。已有作业正在使用共享checkout时，请先等其完成或使用隔离checkout同步，避免源码身份中途变化。

```bash
# 仅预览，不读资产/不导入模型库/不提交
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 5 --path audio_to_options --check-args
# 仅CPU完整准入，不提交GPU
bash code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar --window-width 9 --path options_to_answer --preflight-only
```

默认结果根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_hybrid_mmar_attention_knockout_fp32_k{5或9}_step8526_grouped_v1/
    hybrid_attn2/mmar/{audio_to_options或options_to_answer}/
```

四组output和manifest按k/path隔离，manifest位于data/同namespace/mmar/path/manifest.json；日志code/RSmol/log/samsone356m_hybrid_mmar_attention_knockout。自定义--output-root时自动在其下增加k5/k9子目录，四组可安全共用根；--output-dir可显式指定独立完整目录。源码或输入变化时用新目录及新manifest；不可与旧Loop56/Eureka/别模型结果混写。

## 结果、恢复和CPU重画

逐条件samples/progress checksum与fsync；raw为准，13条件后中断可从第14条补缺，partial先备份、完整坏行/错分支审计/不同k/path或源码/权重/输入身份拒绝。输出锁独占，完成marker须完整995×44覆盖，同命令重提验证完成结果后不再启动worker。

最终检查experiment_report.status=PASS、rows995、conditions44和ranks/rank00/worker_report.status=PASS、rows43780，查看analysis scientific_status及controls。SUBMITTED只代表入队。失败看worker.log、ranks/rank00/worker_report.json；首题对照和逐题阶段即时记录。

每组analysis_b10000_seed1234/产物：

- mmar_hybrid_PATH_kK.png/svg：上准确率变化、中正确项概率变化、下43×43逻辑窗口覆盖；橙色表示两次attention联合命中，右侧逐层标记双attention层，四阶段/重入/重组边界和跨界窗口明确。
- window_metrics.csv：43窗口、实际宽度/坐标/双attention清单、selected/effective调用数及zero_target分支、两指标CI/配对计数/NLL等。summary的zero_target仅结构信息，逐题实际Query长度和边数在raw.mask_audit，避免将第一题长度当总体。
- window_ranges.csv：每个窗口内逐逻辑block对应physical/outer/stage/attention_passes/inner_prefix。
- paired_probabilities.jsonl、paired_deltas.npz、row_map.json、summary.json、analysis_report.json。

CPU重算统计/图不读权重/音频、无需GPU：

```bash
bash code/RSmol/samsone356m_hybrid_mmar_attention_knockout/run.sh analyze mmar --window-width 5 --path audio_to_options
bash code/RSmol/samsone356m_hybrid_mmar_attention_knockout/run.sh analyze mmar --window-width 5 --path options_to_answer
bash code/RSmol/samsone356m_hybrid_mmar_attention_knockout/run.sh analyze mmar --window-width 9 --path audio_to_options
bash code/RSmol/samsone356m_hybrid_mmar_attention_knockout/run.sh analyze mmar --window-width 9 --path options_to_answer
```

已有环境缺Matplotlib时保留数字，PASS_NUMERIC_PLOTS_UNAVAILABLE/退出2；使用已有绘图库CPU重画，不自动安装。

## 验证范围

本地入口tests/validate_samsone356m_hybrid_knockout.py。真实小native32/完整BPE34111、学习后的四bank/26gate/非初始delta、独立有效投影/QKV/RoPE/因果softmax/FFN/回环公式、两backend、精确69/43轨迹和Suffix mask、不同outer独立命中、晚inner零边/Answer双命中、实际schema10序列化strict恢复、真实WAV公开prefix/音频一次/空格读出、全部真实995题输入四protocol/同题池、四组合13条件恢复和完整后零前向、CSV/PNG/SVG、单卡资源/失败零vc和fresh worker启动夹具覆盖。

GPU/环境准入/vc和完整题池音频解析为明确fixture；本地未读生产checkpoint或运行CUDA/3090，实际显存/吞吐/曲线仍需服务器运行。验证音频ABI适配仅测试进程，不修改生产依赖。测试及失败历史见audit_reports/samsone356m_hybrid_knockout_validation.json，交付摘要见delivery.json。
