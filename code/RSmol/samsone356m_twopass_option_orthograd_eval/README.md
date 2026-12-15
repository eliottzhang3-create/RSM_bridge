# Samsone356M 两遍 Option Orthograd：MMAU / MMAR / ADQA

独立schema104评测，固定以下训练run的最终step12789，不搜索latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/
  formal_20261214_132552594086383/formal/checkpoints/model--step-12789.ckpt
```

| target | 完整数据 | 每任务资源 |
|---|---|---|
| `mmau` | MMAU test-mini 1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `mmar` | MMAR完整1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `adqa` | ADQA eval 3000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |

## 模型恢复与推理

使用实际训练包 `samsone356m_s2_twopass_option_orthograd` 的初始化构造器，完整strict加载原发布Samsone356M，核固定SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。安装实际schema104 decoder后，恢复全部学得projector、基础32层LM、各norm/FinalNorm和共享concat gate。audio encoder、SEP、绑定embedding/head按本路线定义冻结，核原发布值及frozen checksum；评测整模型eval/FP32/关闭梯度。

严格检查schema104、route、step12789、游标 `[3,0]`、3epochs/formal非smoke、保存actual rows重算geometry且总12789/计划保存步、完整两遍Orthograd recipe、合同checksum/初始化SHA、state键shape/dtype/finite、冻结值、embedding-head绑定、具名训练分组及加载后全部逐值相同。部分旧三遍concat模型与本模型state键shape相同，不能只依赖strict加载；完整schema/recipe是必要检查。旧schema101/102/103、错遍数/损失/detach/权重或固定radius字段均拒绝。

只恢复模型，不构造optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2训练库。历史训练code/data seal只作溯源，不要求当前评测代码等于历史训练代码。原发布权重仍默认 `models/Samsone/samsone_356m_model_bf16.ckpt`，不以随机权重替代。

```text
H0 = Front L1～13(X)
H1 = Gate(Core L14～25(H0), H0)
H2 = Gate(Core L14～25(H1), H1)
raw T2 = head(FinalNorm(Coda L26～32(H2)))

Gate(candidate, previous):
g = sigmoid(Linear(cat(candidate, previous)))
output = g*candidate + (1-g)*previous
```

共享Core总共两遍；同一学得gate在两遍之后均作用于全部当前query位置，包含第一遍，不重置gate。Coda只接受H2，不回流Core。最终推理 **44次block / 2次gate / 1次FinalNorm，原始T2 logits**；训练双出口图为51block/2gate/2norm。无第三遍、LoRA、delta回环或step bias。

Orthograd在训练loss中改变反向Jacobian，前向logits保持原值（FP32舍入范围）。评测完全不调用该变换，不执行训练loss/反向，不进行T1/T2平均或按.2/.8加权，不改成选项likelihood评分。本路线没有R/tau及标定依赖，仍核共同原发布初始化SHA。

44个完整历史独立逻辑KV槽按13+12×2+7组织，原physical layer_idx、Parameter对象、全局位置、RoPE及native因果mask保持。两遍同物理层KV分槽存储，不做Prefix语义分段、不冻结音频或题面、不跨遍共享KV。增量只计算当前新增token/分块，既有历史保存在对应槽；每题新cache。核各槽长度/shape/FP32/独立内存、原始位置及完整全1 batch1 mask；拒绝超上下文/缺槽/错位置/别名KV。HF4.54首prefill空DynamicCache仅作为空壳转换为44槽，带历史外来cache拒绝。

每项首题实际多模态prefix prefill+两增量，对实际schema104无cache完整重算，FP32 `atol=rtol=1e-4`且argmax相同；另有/无观察器完整生成tokens/text/prefix/prompt一致检查。参考共享只读权重，不复制整套GPU模型。观察器核44block/gate在第25和37个block之后/一次norm/独立cache轨迹，不改变输出。正常逐题音频只编码一次，首题诊断有额外调用。

## 原有三项评测协议

数据、评分、CPU准入、benchmark执行和续跑原样复用成熟三数据集流程，旧训练/评测及输出身份保留。

- FP32、batch1、seed1234、eval/inference_mode、关闭AMP/TF32；原镜像、`mellow_c8204d8`、Transformers4.54.1。
- 原SoundFile float32→torchaudio各声道16k→mono→首30秒或右补480000→Whisper50音频token＋两learned SEP。
- 原题原槽原序、native小写ASCII规范化、精确 ` answer: `；无chat/额外回复指令/题面EOS/固定256padding。GT不传generate。
- 原Samsone API/HF greedy、beam1、cache、最多100新token、EOS0、原token映射/decode/strip。完整8192上下文要求prefix+100可容纳，不套训练500、不截断。
- MMAU完整1000原Parquet物理序，原ID.wav优先否则原编码bytes；MMAR完整1000原metadata序/空槽保留，非分析995子集。官方原始生成文本scorer与完整分母保持。
- MMAU/MMAR要求成功原134M/356M FP32参考三artifact、完整1000题PASS及协议/metadata/scorer/ID顺序/题面选项GT/音频内容一致。默认 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，可改为已有成功原356M结果根；跨模型权重不要求多模态prefix值相同。
- ADQA默认 `data/ADQA/eval.jsonl` 完整3000、原JSONL物理序、2～5原槽/空槽/重复候选/额外metadata、dataset相对音频。原本地 `adqa_choice_exact_text_or_explicit_label_v3` Top-1，非官方脚本；完整正文优先、唯一native别名、原槽标签与匹配正文。音乐音名、Unicode、重复及空槽语义不改；解析不读GT，空答/非法计错、完整3000分母。CSV原选项正文/无效空白，不猜答案，csv_submission_ready独立标记。ADQA不依赖MMAU/MMAR参考。

## 同步与提交命令

本地Windows只维护代码，生产权重/数据/GPU在远程Linux。按本包 `sync_files.txt` 审阅后由用户提交同步：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_twopass_option_orthograd_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema104 two-pass Orthograd benchmark evaluation"
git push
```

远程RSLAM根，分别提交三个单卡任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh adqa
```

或一次提交三项，与分别提交二选一：

```bash
bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh all
```

纯参数预览无ML导入/无资产读取；仅CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh all --preflight-only
```

all只完整CPU模型加载一次，在同一模型完成三完整catalog及题面准入，释放后再三个独立vc。模型失败零提交；单数据集/参考/提交失败独立记录，其余通过项继续。CPU绑定checkpoint/source/catalog/assets/native_prompt，GPU节点复核。单项可覆盖checkpoint/资产路径/output-dir，仍严格本路线合同；all统一输出用output-root。失败单项重提对应target。

## 输出、续跑与完成标准

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_twopass_option_orthograd_eval_fp32_v1/
  twopass_option_orthograd/formal_20261214_132552594086383/
  step-12789/{mmau,mmar,adqa}/
```

JOB日志及提交报告在 `code/RSmol/log/samsone356m_twopass_option_orthograd_eval/`。各项保存run_config/input_catalog/raw_generations/progress/evaluation_report；MMAU/MMAR另有官方预测JSON和official_evaluation.txt；ADQA另有scoring_report和predictions JSON/CSV。

完整audio-root/dataset-relative路径＋scope＋编码内容SHA，原参考先比较再portable转换，节点实际挂载路径临时解析、根外绝对身份保留，避免hpc/cloudstorfs别名误报。原JSON往返配置、输出锁、逐题fsync/checksum、partial尾先备份、同身份补缺和完成不重生成保持。跨checkpoint/源码/数据内容或题面身份拒绝混用。

完成须evaluation_report.status=PASS、rows_completed=1000/1000/3000；MMAU/MMAR还须official_evaluation PASS/reported_rows1000，ADQA须scoring PASS/total3000。PASS表示流程完整有效；SUBMITTED仅表示提交成功。

完整ADQA raw可无权重/音频/ML仅CPU重评分，保留raw另写v3目录：

```bash
bash code/RSmol/samsone356m_twopass_option_orthograd_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_twopass_option_orthograd_eval_fp32_v1/twopass_option_orthograd/formal_20261214_132552594086383/step-12789/adqa
```

## 本地验收边界

`tests/validate_samsone356m_twopass_option_orthograd_eval.py` 使用真实小native32/eager+SDPA/非恒定学得gate，对实际schema104 two_exits T2和无cache前向、独立native分段及显式F.linear门控参考；一遍/三遍/跳过首gate负对照、六增量/分块/501长前缀/未来因果/44独立KV、51/2/2训练与44/2/1推理轨迹、完整34111 BPE头/公开HF EOS-max100/真实WAV/观察器清理。实际schema104 payload序列化、模型独立恢复/冻结SEP与encoder/head绑定/错schema-recipe拒绝，三套完整5000题reader/scorer/journal夹具、断点续跑/挂载别名/单CPU三项资源和失败隔离。

真实输入审计核MMAU/MMAR各1000 metadata原生题面摘要，以及ADQA3000全部编码音频/metadata/catalog/BPE、11913非空候选五种解析、1空槽行/75重复候选行。MMAU本地metadata序审计不代替远程Parquet物理序/完整音频/成功参考准入。

证据见 `audit_reports/samsone356m_twopass_option_orthograd_eval_{validation,inputs,delivery}.json`。小audio/features、发布构造接口、生产权重和vc为明确夹具；Windows既有torchaudio ABI适配只在测试启动器，不进入Linux。未自动stage/commit/push、安装联网、读取远程权重或提交GPU。生产分数、显存和吞吐以远程报告为准。

最终首次完整离线CPU **27/27通过、0跳过**，主体332.038秒/总342.188秒，受测源码全程不变；真实输入审计55.121秒通过。308份既有来源文件字节保持。没有生产checkpoint/CUDA实跑，夹具成绩仅验证评分分母与流水线。
