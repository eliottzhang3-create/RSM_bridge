# Samsone356M L14～28×3 delta LogitNorm：MMAU / MMAR / ADQA

独立 schema103 评测，固定用户指定 run 的最终 step12789，不搜索 latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_s2_l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1_fp32_3epochs_gbs64_v1/
  formal_20261213_131229936813710/formal/checkpoints/model--step-12789.ckpt
```

| target | 完整数据范围 | 各任务资源 |
|---|---|---|
| `mmau` | MMAU test-mini 1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `mmar` | MMAR完整1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `adqa` | ADQA eval 3000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |

## 模型恢复与62槽缓存

采用本次实际训练包 `samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8` 的初始化构造器，从原发布Samsone356M完整 strict 加载，核初始化 SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`；安装实际schema103 decoder后恢复全部训练state。包括基础32层LM、projector、各norm/FinalNorm、**学得SEP**、双LoRA和delta回环模块。该路线训练了SEP，冻结值检查只对训练合同中的冻结参数生效；不能套旧版冻结SEP或冻结基础LM的规则。

严格检查 schema103、route、step12789、游标 `[3,0]`、三轮formal非smoke、按保存实际rows重算geometry且总12789/计划保存步、完整recipe及R3.5195/clip1/rank8-alpha16/回环合同、合同checksum和初始化SHA。核state键/shape/FP32/finite、冻结发布值/frozen checksum、embedding-head绑定、具名训练分组及加载后全部逐值相同。只恢复模型，不构造optimizer，不恢复训练optimizer/scheduler/RNG，不扫描S2训练库。历史code/data seal作溯源，不要求评测代码等于历史训练代码。

```text
U1 = Front L1～13(X)
Y1 = Core_base L14～28(U1)
U2 = U1 + sigmoid(b2) * RMSNorm(P(Y1-U1)) + e2
Y2 = Core_base+LoRA2(U2)
U3 = U2 + sigmoid(b3) * RMSNorm(P(Y2-U2)) + e3
Y3 = Core_base+LoRA3(U3)
raw T3 = head(FinalNorm(Coda L29～32(Y3)))
```

残差基点是上一遍输入U，delta为同遍Y-U，先共享P再共享RMSNorm、再逐通道sigmoid gate，最后加U和对应e。第一遍直接输出Y1，无concat gate；Coda不回流。保留全部学得P/norm/b2/b3/e2/e3，不重置为初始单位P、−1/−2或零bias。仅Core15层七projection（q/k/v/o及MLP gate/up/down）各有pass2/pass3双bank，r8/alpha16/scale2/dropout0，首遍/Front/Coda为base only，无全层primary bank，不merge进共享W。全宽LoRA4070400、回环926400，共4996800新增参数。

推理 **62 block / 2 reentry / 1 FinalNorm / 原始T3 logits**。训练70block三出口、R/tau/.07/.29/.64损失权重及clip1均不在评测执行。不做出口平均、logits归一化或候选likelihood替代生成。

62个独立完整历史逻辑KV槽按13+15×3+4组织；不跨遍共享同物理层的KV，不冻结音频/题面prefix，不做语义分段。原physical layer_idx、Parameter对象、原全局位置/RoPE和native因果mask保持。每次增量对当前新位置执行相同回环公式，其历史已存在各自逻辑槽中；每题新cache。正式batch1无padding，显式检查完整全1 attention mask，拒绝静默截断、错位置、缺槽/别名KV。bank context用finally清理。

每项首题实际多模态prefix的prefill+两增量对实际schema103无cache完整重算，FP32 `atol=rtol=1e-4`且argmax相同；参考共享只读权重，不另复制整套GPU模型。另比较有/无观察器的完整生成。观察器核真实bank轨迹、重入P/RMSNorm位于第28/43个block之后、62槽/两重入/一次FinalNorm。正常逐题仅一次音频编码；首题诊断有额外调用。

## 与既有评测对齐

数据、评分、CPU准入和benchmark执行/持久化流程直接复制成熟 `samsone356m_logitnorm_lora_stepbias_eval`；旧训练/评测源码与输出身份保留。

- FP32参数和前向、batch1、seed1234、eval/inference_mode、关闭AMP/TF32；原镜像、`mellow_c8204d8`、Transformers4.54.1。
- 原SoundFile float32→torchaudio各声道16k→mono→首30秒/右补480000→Whisper50音频token＋两learned SEP。SEP布局相同，数值来自本次训练checkpoint。
- 原题原槽原序、native小写ASCII规范化、精确 ` answer: `；无chat模板、额外回复指令、题面EOS或固定256padding；GT不传generate。
- 原公开Samsone API/HFgreedy、beam1、KVcache、最多100新token、EOS0、原token映射/decode/strip。完整8192上下文prefix+100准入，不套训练500、不截断。
- MMAU1000按Parquet物理序、ID.wav优先否则原编码bytes；MMAR完整1000原metadata序及空槽，非分析995子集。官方原始生成文本scorer和完整分母保持。
- MMAU/MMAR强制成功原134M/356M FP32参考三artifact/1000题PASS，核协议、metadata/scorer、ID/题面/选项/GT/顺序和音频内容。默认 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，可改为已有成功原356M结果根。不同权重/学得SEP不要求多模态prefix值相同；题面token及音频处理必须一致。
- ADQA原 `data/ADQA/eval.jsonl` 3000条JSONL物理序、原2～5槽/空槽/重复候选/metadata、dataset相对音频。原本地 `adqa_choice_exact_text_or_explicit_label_v3` Top-1，不冒称官方脚本：完整正文优先、唯一native别名、原槽标签/匹配正文；音乐音名、Unicode、重复及空槽规则保持。解析不读GT，空答/非法计错，完整3000分母，CSV原选项正文/无效空白，不猜答案；`csv_submission_ready`独立标记。ADQA不依赖MMAU/MMAR参考。

## 同步与提交命令

本地Windows代码由用户经GitHub同步，生产权重/数据/GPU在远程Linux。按本包 `sync_files.txt` 精确审阅后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_l14_28_delta_logitnorm_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema103 L14-28 delta LogitNorm benchmark evaluation"
git push
```

远程RSLAM根，分别提交三个单张3090任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh adqa
```

或一次提交三项，与上面分别提交二选一：

```bash
bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh all
```

纯预览不导入Torch/音频依赖、不读资产；仅CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh all --preflight-only
```

`all`仅完整CPU模型加载一次，在同一模型完成三完整catalog及题面准入，释放后才三个独立vc。模型失败零提交，单数据集/参考/提交失败隔离，其余通过项继续。CPU绑定checkpoint/source/catalog/assets/native_prompt，GPU节点逐项复核。单项可覆盖资产路径/`--checkpoint`/`--output-dir`，仍严格本路线合同；all统一输出用`--output-root`。提交报告与JOB日志在 `code/RSmol/log/samsone356m_l14_28_delta_logitnorm_eval/`。

## 输出、续跑与评分

默认独立输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_l14_28_delta_logitnorm_eval_fp32_v1/
  l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1/formal_20261213_131229936813710/
  step-12789/{mmau,mmar,adqa}/
```

保留run_config/input_catalog/raw_generations/progress/evaluation_report；MMAU/MMAR另有官方预测JSON和official_evaluation.txt；ADQA另有scoring_report和predictions JSON/CSV。沿用输出锁、逐题fsync/checksum、partial尾先备份、同身份补缺、完成不重生成。catalog使用完整audio-root/dataset-relative路径＋scope＋编码内容SHA，实际路径按节点临时解析，避免hpc/cloudstorfs别名误报；根外绝对身份保留。跨内容/metadata/checkpoint/源码拒绝混用，配置经过JSON往返规范化。

完成须 `evaluation_report.status=PASS`、`rows_completed=1000/1000/3000`；MMAU/MMAR另要求official_evaluation PASS/reported_rows1000，ADQA要求scoring PASS/total3000。PASS表示流程完整有效；SUBMITTED仅表示已提交。失败单项可重提同target继续。

完整ADQA raw可无权重/音频/ML只CPU重评分，保留原raw另写v3目录：

```bash
bash code/RSmol/samsone356m_l14_28_delta_logitnorm_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_l14_28_delta_logitnorm_eval_fp32_v1/l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1/formal_20261213_131229936813710/step-12789/adqa
```

## 本地验收边界

`tests/validate_samsone356m_l14_28_delta_logitnorm_eval.py` 用真实小native32/eager+SDPA/非零LoRA及学得P/norm/b/e，检查62槽缓存对实际训练T3和独立dense W+2BA参考、六增量/分块/501前缀/原因果、错残差/delta/P与norm顺序/bank负对照；实际schema103序列化、全训练值及SEP恢复、冻结encoder/tie、严格反例；完整34111 BPE头/原生HF EOS-max100/真实WAV、三套完整5000题reader/scorer/journal夹具、续跑/挂载别名/单CPU三项vc资源和失败隔离。

真实本地输入审计核MMAU/MMAR各1000 metadata题面原生BPE摘要，ADQA3000全部原编码音频/metadata/catalog/BPE、11913非空候选五种解析和1空槽行/75重复候选行。MMAU本地metadata序审计不代替远程Parquet物理序、完整音频和成功参考准入。

报告在 `audit_reports/samsone356m_l14_28_delta_logitnorm_eval_{validation,inputs,delivery}.json`。小audio/features、发布构造、生产权重和vc为明确夹具。Windows既有torchaudio ABI适配仅测试启动器，不进入Linux；未自动stage/commit/push、安装联网、读取远程checkpoint或实际提交GPU。生产分数、显存和吞吐以远程报告为准。

最终完整离线 CPU **30/30通过、0跳过**，主体299.646秒/总303.840秒，受测源码全程不变；真实输入审计44.415秒通过。首轮核心18项中14通过，发现HF首个prefill传入空DynamicCache，以及小encoder夹具无state导致冻结反例未执行；已接收原生空cache壳并建立62槽、拒绝带历史的外来cache，且为小encoder夹具补上冻结buffer。最终完整30项通过，历史保留在validation_runs。原训练数学和三数据协议未因此改变。
