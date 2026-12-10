# Samsone356M hybrid / dual-prefix：MMAU、MMAR、ADQA评测

两个精确注册checkpoint，各做MMAU test-mini1000、MMAR1000、ADQA3000，共六个独立单卡任务。不搜索latest，Windows本地代码→用户GitHub同步→远程Linux权重/数据/GPU。原训练、已发布评测及vendor不修改。

| `--model` | schema | 精确run | attention / FFN / norm | 内层门控 |
|---|---|---|---|---|
| `hybrid_attn2` | 10 | formal_20261210_013403660379866 | 69 / 43 / 1 | 26 |
| `attn2_dual_prefix` | 11 | formal_20261210_013753480635204 | 56 / 43 / 1 | 13 |

默认checkpoint分别为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x2_hybrid_attn2_fp32_2epochs_gbs64_v1/formal_20261210_013403660379866/formal/checkpoints/model--step-8526.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x2_attn2_dual_prefix_fp32_2epochs_gbs64_v1/formal_20261210_013753480635204/formal/checkpoints/model--step-8526.ckpt
```

## 严格恢复与训练结构

先完整strict加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 并逐值转FP32，安装对应原schema10/11训练decoder/LoRA/回环模块，再恢复完整训练模型state，含projector。核精确schema/route/step8526/2epochs/完成游标[2,0]、完整recipe/合同自身checksum/AdapterConfig、实际rows重算geometry总8526步和初始化SHA。全部state键/shape/dtype/finite、冻结原值/冻结checksum、绑定embedding-head别名及加载后逐值一致检查。checkpoint mmap/weights_only CPU读取和内容hash前后stat稳定。只恢复模型，不恢复optimizer/scheduler/RNG，不扫描S2训练库；历史训练code/dataset seal只溯源。

原native32/hidden960/MLP2560/15:5GQA/原RoPE/34111绑定头保持。全32层七投影primary r16/alpha32/drop0共224份，core11七投影独立outer_g2 r16/alpha32/drop0共77份；hybrid26条内层q/k/v/o路径104份r8/alpha16/drop.05，dual13条内层52份同配置。所有bank为Base+当前唯一LoRA，FFN只有primary/outer_g2。全部学得W/RMSNorm/beta/步数向量及26/13份逐通道内层gate恢复；不重置为W=I/beta0/inner -2，不合并LoRA。缓存适配保留Parameter对象和state键，不复制第二套完整GPU模型。

共同前向为L1～17→L18～28首轮→文本delta reentry→L18～28第二轮文本→L29～32→一次final norm：

```text
U2 = U1 + sigmoid(beta2) * RMSNorm(W * (Y1-U1)) + e2
core_exit = concat(first_outer_audio_exit, second_outer_text_exit)

Z = X + Attention_main(input_norm(X))
Z2_R = Z_R + sigmoid(inner_gate_layer_outer) * Attention_inner(input_norm(Z_R) | Prefix)
Y = concat(Z_prefix, Z2_R) + FFN_main(post_attention_norm(concat(Z_prefix, Z2_R)))
```

每层访问只有一次FFN。hybrid的内层物理层为L10、13～15、17～19、22～31，与core重叠9层，共26条内层路径；dual为L8～17和L29～31，共13条，与core无重叠。

## 双Prefix与69/56槽增量缓存

按实际attention执行顺序各建69/56个独立逻辑槽：32份primary完整历史、11份outer_g2文本历史加首轮本层MAIN音频52位，以及26/13份inner目标区历史加本层当前MAIN的Prefix。首次prefill计算完整原生prompt；每个重复路径只算自己的目标区，增量时各路径只处理新token。所有有效组合KV长度一致，三类路径不混用Suffix历史；每题新cache，不在模型对象保存某题cache。Prefix捕获为post-RoPE clone，来源和边界固定，运行中核来源值、shape/长度、独立历史存储及轨迹，异常finally恢复bank/移除hooks。

| 路径 | 固定Prefix | 目标区 |
|---|---|---|
| 两模型outer_g2 MAIN | 本物理层首轮MAIN的SEP/audio50/SEP，共52位 | 所有文本，含Question/Options/cue/答案 |
| hybrid早层inner、dual L8～17 inner | 本层本轮MAIN音频52位 | 所有文本 |
| hybrid L25～31 inner、dual L29～31 inner | 本层本轮MAIN音频及Question/Options/最后追加cue截至冒号 | 原生末尾空格及生成答案 |

特别是hybrid L25～28的g2 INNER，Prefix必须是 `[g1 MAIN音频, g2 MAIN当前Question/Options/截至冒号上下文]`。dual L29～31则在大圈第二轮完成之后，从自身当前primary取得Prefix；不能借用前一层。运行与负对照测试都检查这些来源。

完整prompt一次BPE offsets只定位**最后追加**的 ` answer: ` 冒号后边界，验证末尾恰好一个原生空格token、IDs与公开API逐值一致，不分别tokenize拼接、不按问题中冒号猜边界。该空格仍为prompt，不增加token；它必须经过晚层第二attention以预测第一个答案token。Question/Options之间不切分。两轮/内层均保持原全局位置/RoPE/因果mask，不按轮数偏移。

首题prefill＋两增量对各自原训练RecurrentDecoder无跨forward缓存的完整重算，复用只读权重，维持既有atol/rtol1e-4及top1相同检查。原训练参考保留其1000宽保护；正式缓存推理按原8192上下文/prompt+100，不套训练500上限、不截断。另比较有/无只读观察的完整tokens/文本/prompt/prefix，正常音频编码/projector每题一次，首题参考和重复观察另计。

## 保持此前评测协议

FP32参数和前向、batch1、seed1234、eval/inference_mode、无AMP/TF32；SoundFile FP32各声道先16k重采样→mono→首30秒/右补480000→Whisper50/两learned SEP。原问题、原序a)..e)选项、原生小写ASCII规范化和精确 ` answer: ` 保持；无新增letter/chat/reply-only指令、prompt EOS或固定256padding。原公开Samsone/HF greedy/beam1/cache/max100/EOS0、原映射decode-strip；GT不传generate。

| target | 完整输入 | 评分 |
|---|---|---|
| `mmau` | MMAU test-mini1000，原Parquet物理序、官方ID/原音频优先与fallback规则 | 原官方evaluation.py，原始生成文本 |
| `mmar` | MMAR1000，原metadata序和原槽编号 | 原官方code/evaluation.py，原始生成文本 |
| `adqa` | ADQA eval3000，原序/空槽/重复项 | 原adqa_choice_exact_text_or_explicit_label_v3，本地Top1，非官方脚本 |

ADQA沿用已验收正文优先/音乐音名/唯一原生Unicode别名解析，原空槽编号、同文重复候选及正确答案位置集合保持。解析不读GT；冲突/多答/未知/解释/空答计错，完整3000分母，CSV只写原候选，不猜答案。

MMAU/MMAR保留成功原134M/356M FP32参考run_config/input_catalog/evaluation_report严格比较；默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，可 `--reference-root` 指向成功原356M根。参考须完整1000且官方评分PASS，题面/顺序/选项/GT/音频内容/metadata/scorer/协议必须一致，模型checkpoint和projector输出不要求相同，不绕过缺失参考。

data/preflight/score从已修复fullseq评测原字节复制，benchmark仅改为模型参数身份。完整audio-root/dataset-relative路径＋scope＋编码内容SHA保持，实际读取路径按当前节点解析，避免hpc/cloudstorfs挂载别名误报；原参考先比较再变换catalog，根外文件保持绝对身份，ADQA原相对路径保持。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核，错误保留expected/actual。

## 本地同步与服务器提交

用户在本地仓库根审阅后提交，工具不自动stage/commit/push：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_hybrid_attn2_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema10 and schema11 checkpoint evaluation on MMAU MMAR and ADQA"
git push
```

每任务 **pdgpu-3090 / 1GPU / 8CPU / 32G / 1node**，既有镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、mellow_c8204d8/Transformers4.54.1。通过vc提交，不在登录节点直接运行CUDA。

分别提交两个checkpoint的三项评测；两条共六个独立单卡任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all --model hybrid_attn2
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all --model attn2_dual_prefix
```

也可一次六项，与上述两条二选一：

```bash
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all
```

分别单项提交（与all二选一，失败只重提相应单项）：

```bash
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh mmau --model hybrid_attn2
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh mmar --model hybrid_attn2
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh adqa --model hybrid_attn2
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh mmau --model attn2_dual_prefix
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh mmar --model attn2_dual_prefix
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh adqa --model attn2_dual_prefix
```

`--model all`默认选两个；单数据集target且model all提交该数据集两项。参数预览无ML/数据/权重，CPU预检不提交GPU：

```bash
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all --preflight-only
```

一次六项时每数据集只做一次公共catalog/参考准入，随后每模型加载一次检查三套全部题面，释放后再加载另一模型，不同时驻留两完整CPU模型。两模型原生题面摘要要求一致。某数据集失败只阻止相关两项，某模型失败只阻止该模型三项，其余通过项继续；全部CPU模型释放后才分别vc。支持原reference/output-root/资产覆盖；checkpoint覆盖须单模型且仍满足该schema/route/step/配方；output-dir须单模型单数据集。

## 输出与恢复

独立默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_hybrid_attn2_eval_fp32_step8526_v1/{model}/{formal_run}/step-8526/{mmau,mmar,adqa}/
```

日志/submission报告在 `code/RSmol/log/samsone356m_hybrid_attn2_eval/`。每项有run_config/input_catalog/raw_generations/progress/evaluation_report，官方预测/official_evaluation.txt或ADQA predictions.json/csv/scoring_report。JSON往返配置身份、输出锁/fsync/checksum/partial先备份/同身份补缺/完成后不重生成保持。数据/源码/环境/权重真实变化使用新output-root，不混用旧raw；本包独立文件不改变旧评测source身份。

完整ADQA结果可无权重/音频/ML依赖CPU重评分，替换MODEL/RUN为上表实际值：

```bash
bash code/RSmol/samsone356m_hybrid_attn2_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_hybrid_attn2_eval_fp32_step8526_v1/MODEL/RUN/step-8526/adqa
```

完成要求每项evaluation_report PASS、rows_completed1000/1000/3000，官方reported_rows1000或ADQA scoring total3000。READY_FOR_GPU仅CPU准入、SUBMITTED仅入队、PASS仅完整流程，实际准确率另报。

## 验证边界

离线CPU入口 `tests/validate_samsone356m_hybrid_attn2_eval.py`；真实ADQA入口同前缀 `_real_adqa.py`；官方metadata入口 `tests/audit_samsone356m_hybrid_attn2_eval_local_prompts.py`。报告为 `audit_reports/samsone356m_hybrid_attn2_eval_{validation,real_adqa,local_prompts,delivery}.json`。

测试使用真实小native32、完整BPE/34111头、非零全部bank和学得W/RMSNorm/beta/e/内层gate。对原schema10/11训练完整重算及独立显式QKV/RoPE/softmax/FFN/嵌套公式检查eager/SDPA、多长度六步/多token增量；专测混合g2 Prefix、upper自身Prefix、末尾空格读出、因果性、坏Prefix和异常恢复。实际完整checkpoint序列化/strict恢复与错误schema/route/recipe/bank/gate/frozen拒绝、生产meta库存与实际960维15:5GQA/MLP2560/projector/内层attention、公开HF EOS/max100/真实WAV前端和hooks清理；两个模型各完整5000合成cohort的实际reader/scorer/journal/中断恢复/完成续跑、跨root别名、六项提交失败隔离与真实Bash无ML预览。

真实ADQA核3000 metadata/编码音频catalog/原prompt摘要，11913非空候选五类解析、空槽/重复项、两个模型完整评分和续跑。回复/完整cohort、环境/vc/conda、原生产权重准入及部分features/encoder是明确夹具，夹具计数不是模型分数。MMAU/MMAR本地核官方metadata/全部分词和冒号空格边界；生产MMAU仍原Parquet序。未完整审计本地MMAU/MMAR音频或远程成功参考资产，须服务器准入。

测试只用已有依赖、测试进程torchaudio ABI检测适配；不安装联网、不改生产依赖。未读取远程生产checkpoint、运行CUDA/3090或提交GPU，不声明实际准确率、显存或吞吐已验收。

最终完整离线CPU **31/31通过、0skip**，623.19秒、运行期间源码稳定；真实ADQA3000及两个模型完整评分/续跑验收通过（200.21秒），原metadata/编码音频catalog/prompt摘要保持，11913非空候选五类解析全过。MMAU/MMAR各1000题最终源码的全原生分词/冒号空格边界检查通过，两模型相同。794份既有来源原字节保持，RM原完整历史只前插保留。交付检查另核严格恢复/protocol AST、通用流程、Python3.10语法、Bash及README命令和同步清单。

开发期顺序释放测试的记录式Mock额外持有模型引用，导致误报；将该测试夹具改为普通callable后，三项提交专项与最终31项完整回归通过，生产释放逻辑未因此改动。诊断运行与失败历史保留在validation报告，最终证据以latest完整稳定源码运行及delivery为准。
