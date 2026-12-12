# Samsone356M LogitNorm 两个快照的四项新增评测

本包隔离新增，原 `samsone356m_logitnorm_eval/` 及其 step12789 MMAU/MMAR 输入、源码身份和续跑目录保持不变。四项均使用 **单张3090、FP32**：`pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node`，原镜像、`mellow_c8204d8`、Transformers4.54.1。

固定同一次训练 run，不搜索 latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/
  formal_20261212_151349137648162/formal/checkpoints/
    model--step-12789.ckpt
    model--step-8526.ckpt
```

| 提交 target | checkpoint | 评测 | 完整题数 | 保存游标 |
|---|---|---|---:|---|
| `step12789_adqa` | step12789 | ADQA | 3000 | `[3,0]` |
| `step8526_mmau` | step8526 | MMAU test-mini | 1000 | `[2,0]` |
| `step8526_mmar` | step8526 | MMAR | 1000 | `[2,0]` |
| `step8526_adqa` | step8526 | ADQA | 3000 | `[2,0]` |

## 模型恢复

两个快照都属于同一 **schema101、R3.5195、三轮FP32训练**。step8526 为第二轮结束的中间快照，其 `epochs` 和完整 recipe 仍为3，geometry 的计划总步数仍为12789；仅当前 step/cursor 不同。按保存的实际 rows 重算 geometry，并核当前 step、注册游标及计划保存步数，不伪造两轮训练合同。严格拒绝错步数、错游标、smoke、旧schema2、LoRA/stepbias的schema102、不同R/损失合同和其他route。

沿用原实际训练初始化构造器，完整strict加载发布模型，核固定初始化SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。再安装实际schema101 decoder，恢复所有训练state，包括学得projector、32层LM、FinalNorm和共享concat gate。核合同自身checksum、键/shape/FP32/finite、冻结原发布值/frozen checksum、绑定embedding/head、命名参数分组和加载后逐值相同。发布权重默认仍为 `models/Samsone/samsone_356m_model_bf16.ckpt`，不以随机权重替代。只恢复模型，不创建optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2训练集；历史code/data seal保留为溯源信息。

## 推理及可比性

`recurrent.py` 与原LogitNorm评测原字节一致；`generate`、`cache_reference` 计算保持。L1～13 → [L14～25 + 学得共享concat gate]×3 → L26～32 → 一次FinalNorm/head，共 **56次block、3次gate、一次norm、原始T3 logits**。gate每遍含首遍均全序列生效，全部保留学得值；不应用训练LogitNorm的R/tau，不平均三出口，不改为字母likelihood。

- FP32参数/前向、batch1、seed1234、eval/inference_mode、关闭AMP/TF32。
- 原SoundFile float32解码、torchaudio各声道16k再mono、首30秒或右补480000、原Whisper50音频token/两learned SEP。
- 原固定选项槽及顺序、原生小写ASCII规范化、精确 ` answer: `；无题面EOS、chat模板、额外reply-only指令或固定256padding。GT不传generate。
- 原公开Samsone API/HFgreedy、beam1、56个独立逻辑KV槽、最多100新token、EOS0、原映射/decode/strip。8192上下文检查完整prefix+100，禁止截断，不套训练500上限。
- 每项首题实际prefix的prefill+两增量对原schema101无cache完整重算，FP32 `atol=rtol=1e-4` 且argmax相同；另核有/无观察器的完整生成相同。参考decoder共享只读权重，不另复制整套GPU模型。每个正常逐题生成仅编码/投影音频一次，首题诊断有额外调用。

MMAU/MMAR直接复用原完整读取和官方原始生成文本scorer。MMAU test-mini1000按Parquet物理序，ID.wav优先、否则原编码bytes；MMAR完整1000按原metadata序，保留空选项，非分析995子集。仍要求成功原134M/356M FP32参考的三artifact、1000题PASS以及协议/metadata/scorer/ID/题面/选项/GT/顺序/音频内容一致。默认 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，可覆盖为已有成功原356M结果根，不能绕过；不同权重不要求prefix相等。

ADQA使用原 `samsone356m_adqa_eval.data/scoring`，默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA/eval.jsonl`，完整3000题/原JSONL物理顺序。音频相对于ADQA根，保留原始元数据、2～5槽、空槽和重复候选，不去重/重排/筛题。CPU只核编码原字节身份，不预解码全库。ADQA不依赖MMAU/MMAR参考报告。

ADQA评分原样复用 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top-1，**不是官方脚本或MMAR词集合评分**。完整候选正文优先，接着唯一原生候选别名，再原槽标签；音乐音名、Unicode别名、空槽、同文重复项语义保持。解析只读回复和choices、不读GT。空答/非法/冲突/含额外解释回复计错，完整3000分母；CSV输出原候选正文，无效项保留空白、不猜答案，并单独记录 `csv_submission_ready`。

## 四个提交命令

本地Windows修改由用户commit/push，经GitHub同步到Linux。没有自动推送、安装或实际提交GPU。同步清单为本包 `sync_files.txt`。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step12789_adqa
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step8526_mmau
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step8526_mmar
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step8526_adqa
```

一次提交本次四项：

```bash
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh all
```

`all` 不包含旧step12789 MMAU/MMAR。每个checkpoint完整CPU加载一次，ADQA共同catalog只准备一次，并要求两个快照的完整ADQA原生prompt token摘要相同。保持至多一个CPU整模，所有CPU检查/模型释放完成后才调用vc。某个checkpoint/数据集失败只阻断相应任务；ADQA跨模型token摘要不同则阻断两项ADQA，其他准入成功项可独立提交。CPU的checkpoint/source/catalog/assets/native_prompt摘要传给计算节点再次核对。

纯预览不导入Torch/音频依赖、不读资产；CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh all --preflight-only
```

单target可覆盖 `--checkpoint`、数据路径和 `--output-dir`，仍按注册step/route严格验证。`all` 的统一输出覆盖用 `--output-root`，不允许单checkpoint/单数据集覆盖。提交报告和JOB日志在 `code/RSmol/log/samsone356m_logitnorm_multistep_eval/`。

## 输出与续跑

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_logitnorm_multistep_eval_fp32_v1/
  multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/
    step-12789/adqa/
    step-8526/mmau/
    step-8526/mmar/
    step-8526/adqa/
```

各项保存 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl` 和 `evaluation_report.json`。MMAU/MMAR另有原官方预测JSON及 `official_evaluation.txt`；ADQA另有 `scoring_report.json`、`predictions.json`、`predictions.csv`。

完成标准为 `evaluation_report.status=PASS`、`rows_completed` 等于完整题数；MMAU/MMAR要求 `official_evaluation.status=PASS/reported_rows=1000`，ADQA要求 `scoring.status=PASS/total=3000`。PASS表示流程有效、完整，不要求特定准确率。

原输出锁、逐题fsync/checksum、partial尾先备份、原始记录先写后更新progress、同身份补缺沿用既有storage。MMAU/MMAR完整audio-root/dataset-relative路径+scope+编码内容SHA，ADQA原dataset-relative路径，均避免挂载别名误报。相同target/输出重跑会跳过完成题目；完整生成后仍重新准入再评分。不同step或身份不能共享同一输出。

ADQA完整结果可仅CPU重评分，不读权重、音频或ML依赖，保留原raw，另写 `rescore_adqa_choice_exact_text_or_explicit_label_v3/`。示例：

```bash
bash code/RSmol/samsone356m_logitnorm_multistep_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_logitnorm_multistep_eval_fp32_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/step-8526/adqa
```

## 本地验收边界

`tests/validate_samsone356m_logitnorm_multistep_eval.py` 检查两个schema101快照实际序列化/严格模型恢复、原始T3和56槽cache、真实小native32/eager+SDPA/学得门控/完整34111分词器与头/原生HFgreedy/WAV、四项完整8000题scorer及续跑夹具、checkpoint输出隔离、四任务资源和Bash链。小audio encoder/features、发布构造接口、生产权重以及vc是明确夹具，不能视为生产GPU成绩。

真实本地ADQA3000编码音频/metadata/catalog/原生BPE和全部候选解析另有只读审计，MMAU/MMAR真实题面也核对原摘要。证据及失败历史见 `audit_reports/samsone356m_logitnorm_multistep_eval_*`。Windows已有torchaudio ABI适配只用于测试启动器，不进入Linux生产代码。远程checkpoint/CUDA/3090实跑需用户同步并提交后验证。
