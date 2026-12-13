# Samsone356M LogitNorm + LoRA r8/a32 + step bias：三项评测

独立 schema102 评测适配，固定以下训练 run 的最终 step12789，不搜索 latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/
  formal_20261212_191937275186783/formal/checkpoints/model--step-12789.ckpt
```

| target | 完整评测集 | 每任务资源 |
|---|---|---|
| `mmau` | MMAU test-mini 1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `mmar` | MMAR 1000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |
| `adqa` | ADQA eval 3000题 | pdgpu-3090 / 1 GPU / 8 CPU / 32G / 1 node |

## checkpoint 恢复及计算路径

采用本次实际训练包 `samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias` 的初始化构造器，完整 strict 加载原发布模型，核固定 SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，再安装本路线 decoder 并加载全部训练 state。包括基础32层 LM、projector、FinalNorm、学得 concat gate、两套 LoRA 和两套 step bias。基础 LM 在训练时参与更新；不能只提取新增适配器。

严格检查 schema102、route、step12789、游标 `[3,0]`、formal 非 smoke、三轮完整 recipe、实际 rows 重算 geometry 且总步数12789、R3.5195 损失合同、LoRA/bias 合同、合同 checksum、初始化 SHA；核 state 键/shape/FP32/finite、冻结原发布权重/frozen checksum、embedding-head 绑定、命名训练分组及加载后逐值相同。只恢复模型，不构造 optimizer，不恢复训练 optimizer/scheduler/RNG，不扫描 S2 训练库。历史训练 code/data seal 保留作溯源；拒绝 schema101/旧 schema/错路线/错步数/缺失新增参数。

```text
H0 = Front L1～13(X)
H1 = Gate(Core_base L14～25(H0), H0)
U2 = H1 + e2
H2 = Gate(Core_base+LoRA2(U2), U2)
U3 = H2 + e3
H3 = Gate(Core_base+LoRA3(U3), U3)
raw T3 = head(FinalNorm(Coda L26～32(H3)))
```

LoRA 仅 L14～25 的 q/k/v/o、MLP gate/up/down 七种 projection，rank8/alpha32/scale4/dropout0，共84个双 bank wrapper。第一遍及 Coda 为 base only；第二、三遍各用 pass2/pass3。偏置按各遍入口仅加一次，广播当前评估的全部位置；gate residual 是该遍带偏置的输入。恢复学得值，不重置、不合并进共享 W。全宽新增 LoRA 3256320、bias1920，共3258240参数。

正式推理 **56 block / 3 gate / 2 bias / 1 FinalNorm，原始 T3 logits**。训练70 block/三出口及 R/tau/.07/.29/.64只用于训练损失。56个完整历史逻辑 KV 槽分别对应每次 block 调用；物理 layer_idx、Parameter 对象、RoPE/position/mask 保留。增量推理只对当前新位置加对应 bias，已缓存历史保持。bank context 用 finally 清理，每题新建 cache。

各项首题实际多模态 prefix 的 prefill+两增量对实际 schema102 无缓存完整前向，FP32 `atol=rtol=1e-4` 且 argmax 相同；另比较有/无观察器的完整生成。共享只读参考权重，不额外复制整套 GPU 模型。观察器检查逐 block 的真实 active bank、bias 位置、56槽/3gate/1norm，不改变输出。

## 评测协议与可比性

直接复用既有三数据集 reader/scorer、音频前端、原题面及持久化逻辑，旧训练/评测源码、原输出和续跑身份保持。

- FP32、batch1、seed1234、eval/inference_mode、AMP/TF32关闭；原镜像、`mellow_c8204d8`、Transformers4.54.1。
- SoundFile float32 → torchaudio 各声道16k → mono → 首30秒/右补480000 → 原 Whisper50音频 token＋两 learned SEP。
- 原题及原选项槽/顺序、原生小写 ASCII 规范化、精确 ` answer: `，不添加 chat/答题指令、题面 EOS 或固定256 padding。GT 不传给 generate。
- 原公开 Samsone API/HF greedy、beam1、use_cache、最多100新 token、EOS0、原 token 映射/decode/strip。8192上下文检查完整 prefix+100，保持不截断，不套训练500上限。
- MMAU1000按 Parquet 物理序，原 ID.wav 优先、否则原编码 bytes；MMAR完整1000按原 metadata 序，保留空槽，非分析995子集。使用原官方 raw-text scorer，空答仍计完整分母。
- MMAU/MMAR核成功原134M/356M FP32参考的三 artifact、1000题 PASS，以及协议、metadata/scorer、ID/顺序/题面/选项/GT/音频内容。默认 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，可覆盖为已有成功原356M结果根。不同模型不要求多模态 prefix 相同。
- ADQA默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA/eval.jsonl`，完整3000、原 JSONL 序、原2～5槽，保留空槽、重复候选和额外 metadata。使用原 `adqa_choice_exact_text_or_explicit_label_v3` 本地 Top-1，非官方脚本。正文优先、唯一 native 别名/原槽标签、音乐音名/Unicode/重复项规则保持；解析不读取 GT。空答/非法计错，完整3000分母；CSV为原候选正文，无效项空白，`csv_submission_ready` 单独标记。ADQA不依赖旧 MMAU/MMAR参考。

## 同步和提交

本地代码经用户 GitHub 同步到远程 Linux。同步清单为本包 `sync_files.txt`；没有自动 stage/commit/push 或实际提交 GPU。

远程 RSLAM 根目录，分别提交三个单卡任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh adqa
```

或者一次提交三项，与上面三个提交方式二选一：

```bash
bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh all
```

纯参数预览不导入 ML/音频包、不读资产；CPU准入不提交：

```bash
bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh all --preflight-only
```

`all` 只完整 CPU 加载一次模型，在同一模型上完成三个完整 catalog/原生题面准入，释放后才分别 vc。共享模型失败零提交；单数据集/参考/提交失败独立记录，其余通过项继续。CPU绑定 checkpoint/source/catalog/assets/native_prompt，计算节点复核。单项可覆盖资产路径/`--checkpoint`/`--output-dir`，仍严格检查本路线合同；all统一输出用 `--output-root`。失败单项重提对应 target 即可。提交报告及 JOB 日志在 `code/RSmol/log/samsone356m_logitnorm_lora_stepbias_eval/`。

## 输出与续跑

默认根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
  samsone356m_logitnorm_lora_stepbias_eval_fp32_v1/
  logitnorm_lora_r8_a32_stepbias_r3p5195/formal_20261212_191937275186783/
  step-12789/{mmau,mmar,adqa}/
```

每项保存 run_config/input_catalog/raw_generations/progress/evaluation_report。MMAU/MMAR另存官方预测 JSON 与 `official_evaluation.txt`；ADQA另存 scoring_report/predictions JSON/CSV。

沿用输出锁、逐题 fsync/checksum、partial 尾先备份、同身份补缺及完成不重生成。稳定 catalog 使用完整 audio-root/dataset-relative 路径＋scope＋编码内容 SHA，节点实际挂载路径临时解析，避免 hpc/cloudstorfs 别名误报；不同内容、metadata、checkpoint 或源码仍拒绝混用。配置经过 JSON 往返规范化。

完成标准：`evaluation_report.status=PASS`，`rows_completed=1000/1000/3000`；MMAU/MMAR要求 `official_evaluation.status=PASS/reported_rows=1000`；ADQA要求 `scoring.status=PASS/total=3000`。PASS表示流程完整有效；`SUBMITTED`只表示提交成功。

已有完整 ADQA raw 可只用 CPU 重评分，不加载权重/音频/ML，保留原 raw、另写 v3重评分目录：

```bash
bash code/RSmol/samsone356m_logitnorm_lora_stepbias_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_logitnorm_lora_stepbias_eval_fp32_v1/logitnorm_lora_r8_a32_stepbias_r3p5195/formal_20261212_191937275186783/step-12789/adqa
```

## 验收证据和边界

`tests/validate_samsone356m_logitnorm_lora_stepbias_eval.py` 使用真实小 native32、eager/SDPA、非零 LoRA/bias/gate、实际 schema102 序列化及严格恢复，比较56槽缓存、训练完整前向和独立 dense W+4BA参考；覆盖增量/分块、错误 residual/bank负对照、异常清理、原生HF EOS/max100/完整34111 BPE头/真实 WAV、三套完整5000题 reader/scorer/journal夹具、断点续跑/路径别名及单 CPU三任务提交接口。

真实输入审计另核本地 MMAU/MMAR各1000 metadata原生题面、ADQA3000全部编码音频/metadata/catalog/BPE，与已有摘要对齐；ADQA全部非空候选五种解析及原1空槽行/75重复候选行保持。MMAU本地metadata序审计不能代替远程 Parquet物理序/完整音频/参考结果检查。

结果与范围见 `audit_reports/samsone356m_logitnorm_lora_stepbias_eval_{validation,inputs,delivery}.json`。小 audio/features、发布构造接口、生产权重及 vc 是明确夹具；Windows既有torchaudio ABI适配仅用于测试启动器。未安装联网、未运行远程生产 checkpoint/CUDA/3090，实际分数、显存和吞吐以远程报告为准。

最终离线 CPU **27/27通过、0 skip**，主体270.721秒/总275.275秒，受测源码全程不变。最终真实输入审计42.664秒通过。首次完整验收发现纯预览提前导入Torch，已改为运行时延迟导入，定向验证及最终完整验收均通过；完整历史保留在validation_runs。数据、生成数值及评分协议未因这一导入修复改变。
