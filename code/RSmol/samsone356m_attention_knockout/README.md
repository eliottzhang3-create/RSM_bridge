# Samsone356M Layer-Wise Attention Knockout（8×3090）

按 [PLAN.md](PLAN.md) 实现的独立实验：原发布356M与用户指定单程full S2，从完整MMAR和原ReasonAQA5000中保留符合GT/选项要求的题，分别屏蔽Audio→Options与Options→Answer注意力连接。代码在本地Windows开发，经GitHub同步；生产权重、数据和GPU作业留在远程Linux。

## 固定模型和数据

`original` 默认完整发布 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

`full_s2` 默认完整单程微调 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt
```

原发布权重完整strict加载并转FP32；FT复用既有full/schema1模型恢复，核对初始化SHA、step12789/cursor[3,0]、route/recipe/geometry、合同checksum、全state键/shape/FP32/finite、冻结原值/checksum和embedding/head tie。没有循环/concat gate/参数回退/优化器或RNG恢复，不扫描训练数据。

`mmar` 读取 `data/MMAR/MMAR-meta.json`、`mmar-audio`，先核对完整来源1000题/四类43、404、412、141及原官方artifact，再排除GT无法唯一映射到原有效选项槽的题。两选项、三选项等均保留，空选项槽不重编号；至少两个非空有效选项。原题序/ID保持，不补样、不按模型表现筛题。最终题数记为 `M`，统计和图使用实际M，不再把筛后分数称作完整1000题分数。

例如用户回传的 `BV1NtQuYTELJ_00-00-00_00-00-26`，原GT为 `American\nColombian`、选项为American/Colombian，按同一规则排除。没有题号特例、联网纠正或修改原metadata。完整排除清单写入 `audit.excluded` / `audit.gold_mapping.excluded`，包含原ID/行号/问题/答案/选项/原记录和原因；保留题使用紧凑实验index，同时保留source_index。

GT正文采用规范化后的精确匹配，或核对明确字母及其正文；重复正文若没有唯一标签、空/缺失答案、越界/空槽标签和多答案均排除。选择策略固定，不提供按选项数量过滤的模式。全部被排除时停止提交并保存完整审计。来源ID/分类覆盖、官方scorer、token/span、权重或环境错误仍停止准入；源artifact中的scorer字段格式错误仅在对应题已因GT/选项被排除且其余审计通过时允许，原FAIL审计仍保存。

`reasonaqa_mcq` 只从原 `data/reasonaqa/test_close_ended_sample5000_seed1234_v1/manifest.json` 固定题池中保留 `audiocaps_mcq`、`clotho_mcq`，排除全部yes/no及不能匹配合法选项的MCQ GT，**不重新抽样或补题**。由原采样合同验证test.json/SHA/原5000记录；输出完整原ID、保留MCQ和排除清单，实际R以服务器manifest为准。MCQ的原A–D明确标签及其正文核对GT，重复正文有明确标签时不会改槽。

若已有原 `data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json`，核对其seal/全5000 ID及原记录后复用encoded音频引用；默认缺失时从原记录解析。默认根目录沿用 `data/audiocaps_v2`、`data/clotho_v2_1`；可显式传 `--audiocaps-root` / `--clotho-root` / `--audio-manifest` / `--test-json` 等。不会重新抽取tracing的合格500，也不用旧模型token IDs或hidden states。

## 干预与指标

两模型都为FP32/eval/inference_mode/seed1234/AMP off/TF32 off/原32物理层。SoundFile FP32解码，各声道重采样16k后mono，首30秒或补480000，原Whisper50音频token及两学习SEP。每个模型每题只构造一次其自身prefix，复用于全部窗口，不跨模型共享微调后的projector输出。

原题和原序选项后统一追加 `Reply only with the correct option letter.`，经过原生lowercase/ASCII/空白/重复符号规范化，再精确追加 ` answer: `。GT不进入输入；无system模板/EOT/PAD17/固定256截断。字符来源随规范化传递，用完整fast-tokenizer offsets定位选项；逐题核对原生完整token IDs和全部有效字母单token/裁剪映射。

| 干预 | 被屏蔽query | 被屏蔽key |
| --- | --- | --- |
| `audio_to_options` | 非空选项标签、分隔符、正文tokens | 位置1–50的audio tokens，不含SEP |
| `options_to_answer` | 最后有效prompt query，即预测首个答案字母的位置 | 上述全部非空选项tokens |

所有15个query heads同样在softmax前加负无穷，其余允许连接正常归一化；5组KV保持原生GQA。参数不改，不置零音频embedding或V，不把矩阵方向写反。正式baseline与KO均为同形显式4D additive causal mask及SDPA/no-cache，单次prefix前向；不自由生成100token。

按用户2026-12-07最新要求，**四组都取消数值一致性硬门槛**。原生2D/隐式因果参考与本实验显式4D baseline的logits差异、top1是否相同，以及repeat/observer/null/L32/restored的逐值相等性均只记录诊断，不因这些差异结束任务，不设置或放宽atol/rtol。正式baseline/KO的 `Runtime.forward`、mask、backend和概率计算保持原样；无效mask/shape/token、正式前向NaN/Inf、参数被修改等实际错误仍报错。

用户回传v4 full_s2/MMAR在rank7首题原生参考检查失败，最大logits差异0.04169142246246338；rank2已有多题完成。此前1e-4门槛把该差异变成torchrun失败。HF4.54.1的SDPA包装在无mask时可以启用GQA、显式4D mask时会展开KV，原生参考与正式路径的执行条件不同；[PyTorch说明后端可产生不同浮点结果](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。具体远程kernel未采集，不据此断言唯一误差来源或checkpoint有问题。原生参考现在仅用于观察，不参与KO−baseline主指标；其RuntimeError也保存为 `ERROR_RECORDED`。controls的PASS表示正式采集所需结构/参数检查通过，不宣称所有数值诊断都相等。

默认 `k=9`，中心L1…L32，两端裁剪：L1→L1–5、L16→L12–20、L32→L28–32。每题baseline1＋两路径各32＝65个条件。`--window-width 1` 可单独追加单层补充，会使用独立k1输入/输出根。原4/8层参数回退实验保持原代码与输出。

主指标 `100*mean(p_KO(gold)-p_baseline(gold))`，其中p在该题有效裸小写字母内重新归一化，空槽不进入softmax。负值表示敲除削弱正确答案支持；符号与旧参数回退drop相反。保存各候选logits/概率、标签accuracy、margin、正确↔错误配对、完整词表正确标签概率和有效标签总质量。它不是原官方MMAR自由生成分数；原scorer只用于MMAR数据artifact核验。

每数据集分别画Original/FT×两路径四条曲线，并计算FT敲除效应−Original敲除效应。默认10000次、seed1234的逐题paired bootstrap点态95%CI；相同规范化音频路径的重复题另保存path-cluster bootstrap，单位明确为 `audio_path_clusters`，不再用内容SHA分组，不识别不同路径下的相同文件内容。分类均值单独报告。主paired统计及其科学指标保持。

按用户2026-12-07要求，四组均固定关闭音频文件内容SHA：CPU输入冻结不预读音频做hash、每题prefix不核hash、八worker结束不再扫描全题音频核hash；manifest不存 `audio_source_sha256`。音频只在实际该题推理时按原SoundFile流程解码；保留原路径解析/必要的存在性定位，文件读取或解码错误正常报错。元数据/固定5000清单、模型、代码、tokenizer、GT与span校验仍保留，不提供重新开启音频hash的开关。

## 本地Git同步

在本地仓库根目录审阅后执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_attention_knockout/sync_files.txt
git diff --cached --stat
git commit -m "Make knockout numerical comparisons diagnostic only"
git push
```

清单包含真实传递依赖、独立包、计划、测试/报告和RM，不包括权重/数据/运行输出。旧来源保留核对见parent_sources.json。

## 四个提交命令

先停止仍在运行的旧版本作业，或等其全部结束后再更新共用代码目录，避免旧作业的源码身份中途改变。远程仓库根同步后运行下列四条，每条是一个独立8卡作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh original mmar
bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh full_s2 mmar
bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh original reasonaqa_mcq
bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh full_s2 reasonaqa_mcq
```

每作业 `pdgpu-3090 / 8 GPU / 64 CPU / 256G / 1 node`，沿用 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和已有 `mellow_c8204d8`，无安装/升级/联网下载。八worker在Torch导入前绑定各自scheduler GPU，各有完整模型，按index%8分题，同题完成全部条件；没有训练DDP。合计正式decoder前向数 `130*(M+R)`，不是生成轮数或GPU小时。原4gpu后缀入口保留为兼容别名，现在也提交8卡；建议使用上面的8gpu入口。

每条先进行登录节点CPU环境/输入/完整模型准入，再只调用一次vc。`SUBMITTED`仅表示入队。GPU作业内每rank第一题记录原生参考/重复/观察/null/L32/restored数值诊断，logits差异、top1不一致或逐值不等不会中止；参数/输入/mask/正式输出有效性等实际错误保存controls/worker traceback后停止。GPU显存峰值及逐题时间进worker/进度日志。

外层日志即时打印 `KNOCKOUT_ADMISSION` 的environment/inputs/model_load/ready阶段；输入token/span每250题打印一次进度。`torchrun.log` 打印各rank模型加载开始/结束、`KNOCKOUT_SAMPLE_BEGIN`、`KNOCKOUT_NUMERIC_DIAGNOSTICS`及每题65条件完成事件。数值诊断写入controls.json，包含diagnostic_only_no_thresholds政策及实际误差/top1/相等性结果。音频hash仍关闭，模型加载阶段不承诺固定耗时。

```bash
# 无Torch、无资产的参数预览，不提交
bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh original mmar --check-args
# 完整CPU准入，不提交
bash code/RSmol/run_samsone356m_attention_knockout_8gpu_3090.sh full_s2 reasonaqa_mcq --preflight-only
```

若指定新 `--output-root`，四条应使用同一根，以便配对汇总；保持两模型的所有数据/tokenizer选项一致。自定义manifest使用新空目录，不能与输出互相包含。修改计算源码或干预协议时使用新输出根及新manifest，不能强行续写旧source身份。

## 结果与两张主图

默认输出根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_attention_knockout_fp32_k9_v6_8gpu_no_audio_hash/
```

四组分别位于 `{original,full_s2}/{mmar,reasonaqa_mcq}/`。输入冻结manifest默认在 `data/samsone356m_attention_knockout_fp32_k9_v6_8gpu_no_audio_hash/{mmar,reasonaqa_mcq}/manifest.json`，两模型使用完全相同的筛后输入、排除清单和元数据封存SHA。旧v1～v5保留，不传旧output-root/manifest，不跨版本复用rank日志。运行身份记录workers=8并校验八个不同GPU UUID。schema仍为 `knockout_inputs_v4`，协议另声明numeric_control_policy=diagnostic_only_no_thresholds，音频hash保持关闭。用户已取得的旧original analysis保留，正式forward算法没有因诊断政策改变而变化；当前自动配对仍核对同版本manifest/协议/源码，不冒充旧分析已迁移。

各组包含root run_config/input_manifest/admission、torchrun.log、ranks/rank00…07的模型审计/controls/worker_report、samples/progress，以及 `raw_complete.json`、`experiment_report.json`。`analysis_b10000_seed1234/` 内有：

- `window_metrics.csv`：64个窗口的真实start/end/width、概率变化/CI、accuracy及配对计数。
- `summary.json`、`analysis_report.json`：完整分组、baseline与label mass、逐题/cluster bootstrap。
- `paired_probabilities.jsonl`：每题65个条件的全部候选数值；`paired_deltas.npz`、`row_map.json`。
- 本模型两路径图及分类图，PNG/SVG。

每个数据集的第二个模型完成后，会自动校验两组完全相同的manifest/协议/源码/初始化等，按相同题号配对并生成四曲线主图，位置为：

```text
comparison/mmar/analysis_b10000_seed1234/mmar_attention_knockout_k9.png
comparison/reasonaqa_mcq/analysis_b10000_seed1234/reasonaqa_mcq_attention_knockout_k9.png
```

同时输出SVG、分类图、FT−Original训练效应图、`comparison.json` / `comparison_report.json` / `training_effect.npz`。第一个模型完成时 `comparison.status=PENDING_PEER` 是正常等待；并发完成时一方负责合并。最后检查两个comparison_report的PASS与完整rows/64窗口；点态CI不是同时置信区间，边界窗口有裁剪。

## 续跑和纯CPU重算

同参数同目录重提只补剩余题/条件；13个条件中断能从第14个接续。raw逐行checksum和fsync，progress不能超前/冲突；partial尾先备份再截尾，完整坏行/重复/错分片/身份不同拒绝。完成marker经完整raw验证，重复正式命令仍做CPU准入但跳过torchrun；若只重算统计或画图直接使用CPU命令。

身份对完整字段统一JSON round-trip，真实HF config整数键落盘不会再误判；真实差异仍拒绝并保存 `identity_mismatches` 和 `identity_actual.json`。checkpoint/state/源码/manifest/环境版本等继续绑定；只读统计不要求重新加载这些外部资产。

2026-12-07用户回传v3在 `inputs.ensure → claim_output` 处失败，尚未启动torchrun。报错中的ReasonAQA来自复用存储组件，并不代表加载了ReasonAQA。回传显示owner和已保存manifest的SHA一致；来源参数为 `/hpc_stor03/...`，音频实路径却为 `/mnt/cloudstorfs/...`。旧错误只比较整SHA，没保存重建manifest，故无法仅凭该日志确认实际变化字段。

从v4起将本用户home的两种已观察路径前缀规范到 `/hpc_stor03/sjtu_home/jinwei.zhang`：CLI模型/tokenizer/Whisper/数据路径和MMAR/ReasonAQA解析后的音频路径统一；不改其他home或原记录的题面、GT、URL。v5继续该路径规范及原resolver越界检查，但按用户新指示不检查音频内容SHA；tokenizer完整BPE、输入token/span和原记录的校验保持。

冻结时先核对完整已有manifest，再核对owner；相同元数据输入直接复用且不重写原文件。元数据/协议真变化时，在manifest父目录旁创建 `<task>.input-mismatch-<ns>/`，保存 `actual_manifest.json` 与 `diagnostics.json`，后者给差异总数/前64个JSON字段路径及expected/actual。submission/experiment report含 `input_mismatch` 和诊断文件路径；原manifest/owner不覆盖。单纯改变同路径音频文件内容不再由清单hash检测。

```bash
# 单组CPU分析：无需权重/音频/CUDA
bash code/RSmol/samsone356m_attention_knockout/run.sh analyze original mmar
# 两模型CPU配对重画（同样不申请GPU）
bash code/RSmol/samsone356m_attention_knockout/run.sh compare original mmar
bash code/RSmol/samsone356m_attention_knockout/run.sh compare original reasonaqa_mcq
# 统计参数改变，自动写新analysis子目录
bash code/RSmol/samsone356m_attention_knockout/run.sh compare original mmar --bootstrap-repeats 20000
```

Matplotlib缺失保留数字，状态 `PASS_NUMERIC_PLOTS_UNAVAILABLE` / 退出2，不自动安装；之后在已有绘图库环境重跑analyze/compare。也可在RSmol目录直接 `python -B -m samsone356m_attention_knockout.compare original mmar` 使用自己已配置的Python。CPU分析只读raw，不修复坏输入；最终图与状态以最新analysis/comparison报告为准。

## GT纯CPU审计

以下只读全部metadata，**不读音频/权重、不导入Torch/NumPy、不调用vc**；可在提交前确认全部排除项和实际M，报告不是模型分数：

```bash
bash code/RSmol/samsone356m_attention_knockout/run.sh gold original mmar --report /tmp/samsone356m_mmar_gold_audit.json
```

常规CPU准入自动执行相同过滤并冻结manifest，不需要额外参数。全被排除时，完整 `gold_audit` 写入submission/experiment report，零次vc。

## 本地验证边界

`tests/validate_samsone356m_attention_knockout.py` 使用已有离线依赖。真实小native32的SDPA干预对独立eager参考、实际960维15:5 GQA手算q/k/v→RoPE→softmax→输出、禁止边权重为0、方向/因果/末层数学控制、恢复及异常hook清理均测试。实际schema1序列化/严格FT恢复、完整官方tokenizer/规范化/选项offset与空槽也覆盖。

合成官方格式MMAR1000经实际GT过滤与冻结/token/span审计；55379条合成ReasonAQA源经真实原采样合同产生固定5000，再检查MCQ/GT筛选、不重抽补样、重复正文有明确标签时不改GT。八个真实CPU子进程实际调用生产worker.main，使用明确GPU/model夹具覆盖四种model/task、65条件、13条件中断/partial备份/完成后0新前向、JSON身份和错误权重拒绝；八rank分片无遗漏/无重复、scheduler GPU/UUID顺序绑定、旧四卡身份拒绝、统计、两数据集配对绘图、无模型依赖CPU分析、新旧Bash入口四组参数链和CPU失败零vc/协调器保护另测。

验证数量、版本及限制见 `audit_reports/samsone356m_attention_knockout_validation.json` 和delivery报告。合成夹具的题数/分数/图不代表生产；没有加载远程checkpoint或运行CUDA/3090吞吐/真实MMAR和ReasonAQA准确率。本地测试用音频ABI适配不进入生产代码。

GT回归包含用户原始双答案记录按规则排除、合法两选项仍保留、不同选项数量/空槽不限制、混合坏GT仅过滤坏题、两模型题集及原顺序一致、来源metadata字节不变、空题集零vc及fresh无模型依赖的metadata-only审计。尚未读取完整生产metadata，最终M/R和排除ID以服务器审计为准；不预先假定仅有该一道坏GT。

路径回归覆盖两个独立Python进程/不同PYTHONHASHSEED、模拟不同挂载解析结果，实际对同一合成1000题进行token/span/元数据冻结并要求相同manifest；GT/tokenizer/音频路径元数据变化仍给字段诊断/零提交/原文件保留。新增断言：禁止音频后缀调用file_sha的夹具中，完整MMAR冻结、真实小模型WAV prefix以及全部八worker/两模型两任务仍通过；同路径音频字节改变不再阻断重复冻结；统计和row_map明确使用路径而非假造SHA。模拟挂载、合成数据和GPU/model夹具不代表真实集群已通过。

诊断政策回归对真实小32层模型原生参考注入大于0.04的logits差异及top1改变，并使null逐值不等，要求全部记录且继续正式baseline/两KO前向；原生参考RuntimeError只记录。八worker/两模型两任务夹具也带0.041691误差/top1不同并完成采集与分析。测试中的独立数学参考断言用于本地验证，生产不再设原生对照数值门槛。
