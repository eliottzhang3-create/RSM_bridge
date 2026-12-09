# Samsone356M full-sequence delta-reentry：MMAU、MMAR、ADQA评测

固定评测用户指定的schema9完整序列三遍checkpoint，不搜索latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1/formal_20261208_201900316703989/formal/checkpoints/model--step-8526.ckpt
```

独立新增本包及 `run_samsone356m_fullseq_delta_eval_3090.sh`。Windows本地维护代码，经用户GitHub同步后，远程Linux读取权重、数据和音频执行。原训练、Suffix/单遍/attention2评测与共享vendor不修改。

## 模型恢复和完整序列缓存

先完整strict加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 并逐值转FP32，安装原schema9训练decoder/LoRA/回环模块，然后恢复训练checkpoint的完整模型state，含训练后的projector。

检查精确schema9/route/step8526/2epochs/完成游标[2,0]、完整recipe/合同checksum、实际rows重算geometry且总8526步、AdapterConfig及初始化权重SHA。全部state键、shape、dtype、finite、冻结原值/冻结checksum、绑定embedding-head别名及strict加载后逐值相同都检查；读checkpoint与内容hash前后检查stat稳定。只恢复模型，不恢复optimizer/scheduler/RNG，不扫描S2训练库；历史训练code/dataset seal只作溯源。

32个不同物理层、hidden960/MLP2560/15:5GQA/原RoPE/34111绑定头保持。全32层七投影primary LoRA为r16/alpha32/dropout0，共224份；L18～28七投影各有独立loop_t2/t3，r8/alpha16/dropout.05，共154份。恢复学得的共享W、RMSNorm、两份beta logits及步数向量；初始W=I、beta=0、e=0都不能覆盖学得值。

```text
L1～17 → L18～28 primary → 全序列reentry2
       → L18～28 loop_t2 → 全序列reentry3
       → L18～28 loop_t3 → L29～32 → 一次final norm → head

Delta = Y_previous - U_previous
U_next = U_previous + sigmoid(beta_t) * RMSNorm(W * Delta) + e_t
```

每forward是54次完整block，即54次attention、54次FFN及一次final norm。三组bank互斥而非叠加，第三遍完整输出直接进尾部，无出口混合。LoRA不合并，缓存适配保留全部Parameter对象与state键。

推理专用54槽分别保存每物理层/每遍的**完整**KV历史。prefill三遍都处理SEP/audio/Question/Options/cue；没有语义切分、冻结Prefix或共享首遍Prefix KV。后两遍音频/问题也由对应新隐藏状态重算KV。增量时每遍只计算新token，读取该遍自己的完整历史；各遍因果mask/全局位置/RoPE保持原位置，不以遍数偏移。每题新cache、不留模型级cache；核54槽长度、独立存储、bank轨迹、两reentry/一次norm及有限值，异常finally恢复bank和清理hooks。

首题prefill加两增量对原schema9训练decoder无cache完整重算，复用只读权重、不另分配完整GPU模型；保持既有rtol/atol1e-4及top1相同检查。另比较有/无观察的完整tokens/文本/prompt/prefix。仅此原训练参考保留其500宽保护，正式cached推理按原8192上下文做prompt+100准入，不套训练500限制、不截断。无需Question/Options边界。本地既有三集最大prompt宽178/245/311，均足够完成原参考与100-token预算。

## 与此前一致的评测协议

FP32参数和前向、batch1、seed1234、eval/inference_mode、无AMP/TF32。SoundFile FP32→每声道先16k重采样→mono→首30秒或右补480000→原Whisper50和两个learned SEP。正常每题音频/投影一次；首题参考和重复观察另计。

原问题和原序a)..e)选项，原生小写/ASCII规范化后精确追加 ` answer: `；不增加letter/chat/reply-only指令，不追加prompt EOS或固定256 padding。原公开Samsone API/HF greedy/beam1/cache/max100/EOS0/原映射decode-strip；GT不传给generate。

| target | 完整输入 | 评分 |
|---|---|---|
| `mmau` | MMAU test-mini1000，原Parquet物理序、官方ID、原音频优先/fallback规则 | 原官方evaluation.py，原始生成文本 |
| `mmar` | MMAR1000，原metadata序和原槽编号 | 原官方code/evaluation.py，原始生成文本 |
| `adqa` | ADQA eval3000，原序、空槽和重复候选 | 原adqa_choice_exact_text_or_explicit_label_v3，本地Top1，非官方脚本 |

ADQA沿用已经真实数据验收的v3：完整候选正文优先（含音乐音名），唯一原生Unicode规范化别名映射回原正文；同文重复槽保持，空槽标签计无效，编号不移位；解析不读GT，多答/冲突/解释/未知/空答计错，完整3000分母，CSV保留原候选，不猜答案。

MMAU/MMAR保留成功原134M/356M FP32参考的run_config/input_catalog/evaluation_report严格比较；默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`。参考必须完整1000且官方评分PASS；题面、顺序、选项、GT、音频内容、metadata/scorer和协议保持；模型checkpoint及其projector输出不要求相同。可传 `--reference-root` 指向成功原356M结果根，不绕过缺失或不匹配参考。

data/benchmark/preflight/score直接复制当前已修复singlepass包，arguments/submit/run仅替换包/训练/任务身份。沿用完整audio-root/dataset-relative路径、scope及编码内容SHA，实际解码路径由当前节点解析；避免登录节点hpc与计算节点cloudstorfs别名误报catalog变化，不按basename匹配。原参考比较先于portable catalog变换，ADQA原相对路径保持。CPU绑定source/checkpoint/catalog/assets/native prompt摘要，GPU重新核验；错误显示expected/actual。

## 同步与提交

工具不自动stage/commit/push。用户在本地仓库根审阅清单后：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_fullseq_delta_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema9 full-sequence delta checkpoint evaluation on MMAU MMAR and ADQA"
git push
```

每项pdgpu-3090/**1GPU/8CPU/32G/1node**，既有镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、mellow_c8204d8与Transformers4.54.1。通过vc提交，不在登录节点直接执行CUDA。

一次提交三个独立单卡任务，合计申请3张卡：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh all
```

或分别提交，与all二选一：

```bash
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh adqa
```

参数预览无ML/权重/数据读取；CPU预检完整加载与准入、不提交GPU：

```bash
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh all --preflight-only
```

all共享一次CPU模型加载并逐数据集全catalog/题面检查，释放CPU模型后分别提交。共享模型失败零vc，单数据集或提交失败独立记录、其余通过项继续。支持全局checkpoint/initial-checkpoint/text-model-dir/whisper-dir/reference-root/output-root；单target允许原dataset/metadata/audio/parquet/scorer/output覆盖，ADQA不接受不适用覆盖。换checkpoint也必须满足注册schema9/route/step/recipe，不能用于旧schema6。

## 输出和断点

独立默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_fullseq_delta_eval_fp32_step8526_v1/fullseq_delta_reentry_sigmoid0/formal_20261208_201900316703989/step-8526/{mmau,mmar,adqa}/
```

日志和submission报告在 `code/RSmol/log/samsone356m_fullseq_delta_eval/`。每项保存run_config/input_catalog/raw_generations/progress/evaluation_report；官方评测保存原预测与official_evaluation.txt，ADQA保存predictions.json/csv及scoring_report。

沿用输出锁、逐题fsync/checksum、partial尾先备份、raw/progress崩溃恢复及JSON往返配置身份。同一命令只补缺题，完成后不重新生成；真实输入/权重/源码/环境变化使用新output-root，不混用旧raw。本包新文件不改变旧评测的执行source身份。

ADQA完整结果可无权重/音频/ML依赖CPU重评分：

```bash
bash code/RSmol/samsone356m_fullseq_delta_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_fullseq_delta_eval_fp32_step8526_v1/fullseq_delta_reentry_sigmoid0/formal_20261208_201900316703989/step-8526/adqa
```

完成需evaluation_report PASS、rows_completed1000/1000/3000，官方reported_rows1000或ADQA scoring total3000；READY_FOR_GPU仅CPU准入，SUBMITTED仅入队，PASS只代表完整流程，准确率另报。

## 本地验证边界

CPU入口 `tests/validate_samsone356m_fullseq_delta_eval.py`，真实ADQA入口 `tests/validate_samsone356m_fullseq_delta_eval_real_adqa.py`，官方metadata题面入口 `tests/audit_samsone356m_fullseq_delta_eval_local_prompts.py`。报告在 `audit_reports/samsone356m_fullseq_delta_eval_{validation,real_adqa,local_prompts,delivery}.json`。

数值测试使用真实小native32/完整BPE与34111输出头，非零三组LoRA和学得W/RMSNorm/beta/e；独立显式QKV/RoPE/softmax/FFN/回环公式、原训练完整重算、多步/多token缓存、全音频问题历史、异常恢复/坏cache拒绝、原生HF EOS/max100与真实WAV前端；生产meta库存及实际960维15:5GQA/MLP2560/三bank/回环/projector。三集完整5000合成cohort验证实际reader/scorer/journal、13条中断/partial恢复/完成续跑、参考与绑定拒绝、跨root挂载别名、CPU一次加载和独立单卡提交。

真实ADQA副本审计会核完整3000及原音频编码内容/catalog/prompt摘要、全部非空候选五类解析和完整评分续跑；生成回复为明确夹具，不能当模型分数。MMAU/MMAR本地检查官方metadata与原生分词；生产仍用原Parquet/MMAR顺序，完整音频与远程成功参考资产需服务器准入。本地沿用测试进程torchaudio ABI检测适配，无生产依赖修改。

远程生产权重初始化/实际checkpoint、CUDA/3090显存吞吐和真实评分尚未运行；环境/vc/conda、部分features/encoder及cohort生成使用明确测试夹具。没有安装依赖、联网或自动提交任务。

最终完整CPU回归 **22/22通过、0skip**（164.50秒），源码在运行期间保持；真实ADQA3000验收通过（88.58秒），metadata/编码音频catalog/原生prompt摘要与原审计相同，11913个非空候选各五类解析通过。MMAU/MMAR全部2000题原生分词/首题参考长度准入通过，prompt摘要与此前相同。706份既有来源原字节保护，RM仅前插保留原完整历史。开发期语法及测试inference tensor写入上下文问题已修正；数值与完整流程复验通过，已记录的失败历史保留。
