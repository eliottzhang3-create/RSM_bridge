# Samsone356M双区间delta v2：MMAU、MMAR、ADQA评测

固定用户指定v2/schema12完成checkpoint，不搜索latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2/formal_20261210_205029166359991/formal/checkpoints/model--step-8526.ckpt
```

模型key为 `l10_18x2_l20_28x2_delta_v2`。独立新增本包和 `run_samsone356m_dual_delta_eval_3090.sh`；Windows本地只维护代码，经用户GitHub同步至远程Linux，服务器读取权重/数据/音频执行。旧训练、已有评测和vendor不修改。

## 严格模型恢复

先完整strict加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 并逐tensor转FP32，安装对应原训练RecurrentDecoder/全部LoRA/两套delta模块，再恢复完整训练模型state含projector。核精确schema12/route v2/step8526/2epochs/完成游标[2,0]、完整recipe/AdapterConfig/合同自身checksum、保存实际rows重算geometry且总8526步、原初始化SHA。拒绝v1答案区schema11及其他路线，不能靠shape相同放行。

模型全部state键/shape/dtype/finite、冻结原发布值/冻结checksum、绑定embedding/head别名与strict加载后逐值一致检查。checkpoint weights_only/mmap CPU读取和内容hash前后stat必须稳定。只恢复模型，不恢复optimizer/scheduler/RNG、不扫描S2训练库；历史训练code/dataset seal只作溯源。

原native32/hidden960/MLP2560/15:5GQA/原RoPE/34111绑定输出头保持。全32层七投影primary LoRA共224份r16/alpha32/drop0；L10～18有63份stage1_loop，L20～28有63份stage2_loop，均r16/alpha32/drop.05，Base+当前唯一bank互斥。两套独立W/RMSNorm/beta/步数向量全部恢复学得值，不重置为初始化W=I/beta0/e0；projector全量恢复。推理全部eval/frozen/FP32，不合并LoRA、不替换Parameter对象、不复制第二套完整GPU模型。

## 两段前向与50槽缓存

层号1-based且含端点：

```text
L1～9
L10～18首轮完整序列 → stage1 delta重入 → L10～18第二轮全文本
L19单遍
L20～28首轮完整序列 → stage2 delta重入 → L20～28第二轮Options/Answer
L29～32
一次final norm → 原lm_head

每段 j：Uj2 = Uj1 + sigmoid(beta_j) * RMSNorm_j(W_j * (Yj1-Uj1)) + e_j
本段出口 = concat(本段首轮Prefix出口, 本段第二轮目标出口)
```

每forward **50次完整block、50次attention、50次FFN、一次final norm**；没有层内额外attention、第三轮或出口混合。L19连接第一段重组输出与第二段完整首轮输入。

| 第二轮区间 | 固定Prefix | 独立新增KV历史 |
|---|---|---|
| stage1 L10～18 | 本段本层首轮post-RoPE的SEP/audio50/SEP，共52位 | 全部Question/Options/cue/生成答案 |
| stage2 L20～28 | 本段本层首轮post-RoPE的音频52位＋Question | 原始第一个Options token起，含全部选项/cue/生成答案 |

每题独立50槽：32份primary完整历史＋9份stage1目标区历史＋9份stage2目标区历史。重复路径只拼自己的Prefix与自己的历史，不能混入primary目标区历史、不跨段/跨物理层借KV。Prefix由当前题prefill捕获并clone，核来源、边界、shape、FP32和与对应首轮KV前缀逐值一致；全部有效组合KV长度必须等于完整序列长度，历史存储独立。

prefill各段首轮完整计算、第二轮仅目标区；生成增量各路径只算新增token，保留本段本轮历史。原全局position_ids/cache_position/RoPE和因果mask保持，不随回环偏移。每题新cache，不把某题缓存保留在模型上；异常finally恢复primary bank并移除观察hooks。

Question/Options边界直接复用已验收 `samsone356m_suffix_kv_eval.split`：完整原生prompt一次分词取offset，规范化Question全文对齐；不能按题中 `a)` 或冒号猜边界，不能分别tokenize后拼接。原token IDs与公开API逐值一致，Question/Options分界不改prompt；第二段包含原生末尾空格，所以首个答案预测位置也经过回环。

首题prefill＋两步增量对原schema12训练decoder完整无跨forwardcache重算，浅复制decoder共享只读权重，保留此前atol/rtol1e-4与top1相同检查。正式推理按原8192上下文/prompt+100准入，不套训练500上限或截断；切分及原训练参考保留1000宽保护。首题另比较有/无只读观察的完整tokens/文本/prompt/prefix。正常每题音频/projector一次，首题参考和重复观察另计。

## 与此前一致的三个评测

FP32参数与前向、batch1、seed1234、eval/inference_mode、无AMP/TF32；原SoundFile FP32各声道先16k重采样→mono→首30秒或右补480000→Whisper50和两个learned SEP。原题/原序a)..e)选项、原生小写ASCII规范化、精确 ` answer: ` 保持，无新增letter/chat/reply-only指令、prompt EOS或固定256padding。原公开Samsone/HF greedy、beam1、cache、最多100新token、EOS0、原映射/decode-strip。GT不传generate。

| target | 完整输入及顺序 | 评分 |
|---|---|---|
| `mmau` | MMAU test-mini1000，原Parquet物理序、官方ID/原音频优先与fallback | 原官方evaluation.py，原始生成文本 |
| `mmar` | MMAR1000，原metadata序及原槽编号 | 原官方code/evaluation.py，原始生成文本 |
| `adqa` | ADQA eval3000，原序/空槽/重复项 | 原adqa_choice_exact_text_or_explicit_label_v3，本地Top1，非官方脚本 |

MMAR为完整1000自由生成评测，不使用其他分析实验的995筛题。ADQA正文/音乐音名优先、唯一原生Unicode别名、空槽编号与同文重复候选保持；解析不读GT，冲突/多答/解释/未知/空答都计错，完整3000分母，CSV仅原候选，不猜答案。

通用data/benchmark/preflight/score从已修复fullseq评测原字节复制，arguments/submit/run只替换本包/训练/任务身份。MMAU/MMAR保留成功原134M/356M FP32参考run_config/input_catalog/evaluation_report严格比较，默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`；也可 `--reference-root` 指向成功原356M结果根。参考须完整1000/官方评分PASS；输入、顺序、题面、选项、GT、音频内容、metadata/scorer和协议必须一致，模型权重及其projector输出不要求相同，缺失或错误参考不绕过。

沿用已修复audio-root/dataset-relative完整路径＋scope/编码内容SHA，实际音频路径按当前节点解析，避免hpc/cloudstorfs挂载别名误报catalog变化；原参考先比较后portable转换，根外文件绝对身份、ADQA原相对路径保持。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核；错误显示expected/actual。

## 同步和提交命令

本地仓库根用户审阅后自行提交；工具不自动stage/commit/push：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_dual_delta_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema12 dual-stage delta checkpoint evaluation on MMAU MMAR and ADQA"
git push
```

每项 **pdgpu-3090 / 1GPU / 8CPU / 32G / 1node**，既有镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、mellow_c8204d8/Transformers4.54.1。通过vc提交，不在登录节点直接执行CUDA。

一次提交三个独立单卡任务，合计申请3张卡：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh all
```

或分别提交，与all二选一，失败只重提相应单项：

```bash
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh adqa
```

参数预览不导入ML/读取数据权重；仅CPU预检不提交GPU：

```bash
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh all --preflight-only
```

all共享一次CPU完整模型加载，逐数据集全部catalog/题面准入后释放CPU模型，再独立vc。共享模型失败零提交，单数据集/参考/提交失败独立记录，其余通过项继续。支持原initial-checkpoint/text-model-dir/whisper-dir/reference-root/output-root；单target支持原数据/音频/scorer/output覆盖，ADQA拒绝不适用参数；checkpoint覆盖仍须满足注册schema12/v2/route/step/配方。

## 输出和断点恢复

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_dual_delta_eval_fp32_step8526_v2/l10_18x2_l20_28x2_delta_v2/formal_20261210_205029166359991/step-8526/{mmau,mmar,adqa}/
```

日志/submission报告在 `code/RSmol/log/samsone356m_dual_delta_eval/`。每项保存run_config/input_catalog/raw_generations/progress/evaluation_report，官方评测有原预测/official_evaluation.txt，ADQA有predictions.json/csv/scoring_report。

沿用JSON往返配置身份、输出锁、逐题fsync/checksum、partial尾先备份、raw/progress崩溃恢复。同命令只补缺题，完成后不重生成；真实源码/模型/数据/环境变化用新output-root，不混用旧raw。本包新增文件不改变旧评测source身份。

ADQA完整raw支持无权重/音频/ML依赖CPU重评分：

```bash
bash code/RSmol/samsone356m_dual_delta_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_dual_delta_eval_fp32_step8526_v2/l10_18x2_l20_28x2_delta_v2/formal_20261210_205029166359991/step-8526/adqa
```

完成要求evaluation_report PASS及rows_completed1000/1000/3000；官方reported_rows1000或ADQA scoring total3000。READY_FOR_GPU只是CPU准入、SUBMITTED只是入队，PASS只表示完整流程，实际准确率另报。

## 本地验证及边界

CPU入口 `tests/validate_samsone356m_dual_delta_eval.py`，真实ADQA入口同前缀 `_real_adqa.py`，官方metadata入口 `tests/audit_samsone356m_dual_delta_eval_local_prompts.py`。报告为 `audit_reports/samsone356m_dual_delta_eval_{validation,real_adqa,local_prompts,delivery}.json`。

真实小native32/完整BPE与34111头，非零三bank和两套学得回环，对各原训练完整重算及独立显式有效矩阵/QKV/RoPE/causal softmax/FFN/两段delta公式检查。覆盖eager/SDPA六增量和多token增量、两段各自Prefix来源/边界、L19桥接、第二段Options参与/音频Question出口保持、未来答案不泄漏、坏Prefix/位置/mask/异常bank恢复、实际schema12序列化strict恢复及v1/schema11等拒绝、生产meta库存和真实960维15:5GQA/MLP2560/projector/两段回环、公开HF EOS/max100及真实WAV前端/观察无干扰/hooks清理。

完整1000+1000+3000合成cohort使用实际reader/scorer/journal验证分母、各13条中断/partial备份/续跑/完成不重生成，严格成功参考与绑定拒绝、跨root目录别名、单CPU模型三独立作业/失败隔离及真实Bash无ML预览。环境/GPU模型准入、vc/conda、完整cohort回复、部分features/encoder是明确夹具，其计数不是模型分数。

真实ADQA本地副本核3000 metadata/编码音频catalog/原题面token摘要与既有审计相同，全部非空候选五类解析/空槽/重复项与完整评分续跑；生成回复明确使用夹具。MMAU/MMAR各1000官方metadata全分词/Question边界检查，不声称完整本地音频/远程参考已审计；生产MMAU仍原Parquet物理序。本地题面最大宽178/245/311，均满足原参考保护和生成预算。

只使用已有依赖及测试进程torchaudio ABI检测适配，不改生产依赖、不安装联网。未读取服务器生产checkpoint、运行CUDA/3090或提交任务，不声明实际分数、显存和吞吐已通过。

最终完整离线CPU **22/22通过、0skip**（360.29秒），运行期间源码稳定；此前9项核心验证也全部通过。真实ADQA3000验收通过（152.60秒），metadata/编码音频catalog/prompt摘要保持，11913非空候选五类解析、空槽处理、完整评分及续跑通过。MMAU/MMAR各1000题原生分词/Question边界/全部可能首题参考宽度通过。852份既有来源原字节保持，RM原完整历史只前插保留；交付检查另外核旧通用流程、strict恢复AST、Python3.10语法、Bash及文档命令、同步路径存在且未忽略。以上为本地CPU与真实输入证据，实际checkpoint加载、CUDA与真实分数仍由服务器评测确认。
