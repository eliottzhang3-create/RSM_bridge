# Samsone356M L18～28 三遍 Suffix：两个 step8526 checkpoint 的 MMAU/MMAR 评测

Windows 本地维护代码，经 GitHub 同步到远程 Linux；生产权重、数据、音频和评测执行均在服务器。入口为 `code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh`。本包独立于训练包和既有 LoopedQwen/原生评测器。

## 精确目标

两个模型各运行 MMAU test-mini1000 与 MMAR1000，共四个独立作业，不搜索 latest：

| model key | checkpoint |
|---|---|
| `delta_reentry_sigmoid0` | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1/formal_20261207_225158600335252/formal/checkpoints/model--step-8526.ckpt` |
| `suffix_kv_lora` | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1/formal_20261207_153305552219468/formal/checkpoints/model--step-8526.ckpt` |

先 strict 加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 转 FP32，再安装相应原训练模块，strict 恢复完整模型，最后启用推理缓存。核对 schema6/schema5、注册 route、step8526/最终游标[2,0]、两轮 recipe、按实际训练行数重算的 geometry、AdapterConfig 与公式、合同自身 checksum、初始化 SHA、全部 state 键/shape/dtype/finite、冻结值/checksum、embedding/head 三别名及 Parameter 绑定，加载后逐 tensor 精确一致。projector、全部 LoRA、W/norm/e/beta 或 alpha 使用 checkpoint 学得值。

训练源码 SHA 与 S2 seal 记录溯源，不要求当前训练文件 SHA 等于历史值，不读取训练全库，不恢复 optimizer/scheduler/RNG。加载和 SHA 期间检查 checkpoint 是否变化。

## 对齐的评测设置

设置沿用 `samsone356m_loopedqwen_eval` 和原生 FP32 evaluator：

- FP32 参数/前向、batch1、eval/inference_mode、seed1234、关闭 AMP/TF32；全部 dropout 处于 eval。
- SoundFile float32 解码，各声道先16k重采样再 mono，首30秒或右补480000；Whisper50 audio tokens、两个 learned SEP，音频每题编码/投影一次。
- 原题/原序选项，原公开 Samsone 小写/ASCII 等规范化、精确 ` answer: `；题后不追加 EOS，不固定补齐到256，不截断题面或答案生成。
- 原公开 API -> AudioLM -> HF greedy generate，单 beam/cache，最多100新token，EOS0；原 token map/decode/strip。
- 生成原文直接交原官方 `evaluation.py`。MMAU 按 Parquet 物理序/官方 ID，官方音频文件优先、原 bytes 回退；MMAR 按 metadata 原序，保留空选项及编号。空答计入完整1000分母，异常停止并续跑，不跳题或重抽。

默认 reference-root 为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`。其 mmau/mmar 下需有原成功1000题 `run_config.json`、`input_catalog.json`、`evaluation_report.json`；逐题核对 ID/顺序/问题/选项/prompt/实际音频内容身份及 metadata/scorer 和 FP32协议。可传 `--reference-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32` 使用原356M成功结果。参考缺失或失败会给出具体诊断，不绕过核对。

## 专用结构和缓存

```text
P = [SEP][audio50][SEP][Question]
S_infer = [原序Options][" answer: "][当前已生成的答案token]

L1～17 primary：完整序列一次
L18～28 primary：首遍完整序列；保存11层已RoPE的原Prefix KV
L18～28 loop_t2：仅Suffix，读取原Prefix KV和本遍Suffix历史
L18～28 loop_t3：仅Suffix，读取原Prefix KV和本遍Suffix历史
Concat(首遍Prefix出口, 本路线Suffix出口) -> L29～32 primary -> final norm/head
```

32物理层、54次block调用；prefill额外22次只处理Suffix。后续每个新token依次经过同样54个逻辑位置，三个pass的Suffix历史互相独立。t2/t3的Suffix缓存只保存本遍Suffix张量，引用同一首遍只读Prefix KV；参与attention时拼接，不将t2 Prefix或Suffix作为t3来源。缓存通过标准 HF `past_key_values` 参数携带每题 split/context，保留原 physical layer_idx 和 Parameter；每题新建，不跨题复用。

delta路线直接调用原 `U_next = U + sigmoid(beta_t)*RMSNorm(W*(S-U)) + e_t`，保存正确的上一入口U与出口S，最终使用S3。suffix路线调用原 `S + W*RMSNorm(S) + e_t`，最终使用 `S1 + raw_alpha*(S3-S1)`，不限制学得alpha范围。三套LoRA互斥，不叠加primary。

完整原生prompt一次BPE，按官方question字段定位字符边界并使用offset切开，核对完整token IDs与公开API一致。Question中已有`a)`不当作边界；BPE跨界/不可对齐明确失败。Prefix长度=52+question token数。推理无gold输入；每遍沿用原始global RoPE位置，不重新编号、不随pass递增。

CPU准入逐题核对1000题split及长度，保存摘要和最大prompt宽。首题按原训练decoder执行prefill+两步增量对完整重算，要求FP32 atol/rtol1e-4和top1相同，记录实际max差异；该未改训练参考有1000宽保护，prompt+2超过1000时报告具体题号且不截断，不套用训练500-token样本上限。正式缓存仍遵循原模型context上限。首题另核对有/无只读观察的完整生成IDs/原文/prefix/token一致。正式每步检查54层/LoRA轨迹、有效缓存长度、原Prefix来源、一次final norm及有限FP32 logits，异常finally清理hook和bank上下文。

## 本地同步

仓库根审阅后自行提交；sync清单含实现、原训练/评测依赖、测试和报告：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_suffix_kv_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M suffix KV final-checkpoint evaluations"
git push
```

## 远程提交

现有 `run_samsone356m_loopedqwen_eval_3090.sh` 已是4090兼容入口；本包明确命名4090。每项 **pdgpu-4090/1GPU/8CPU/32G/1node**，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，原 `mellow_c8204d8`/Transformers4.54.1，不安装依赖。

同步后，从远程RSLAM根一次提交四项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all
```

也可选择一个模型提交两项，或逐项提交（与上面的all二选一，避免重复排队）：

```bash
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all --model delta_reentry_sigmoid0
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all --model suffix_kv_lora

# 单项示例
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh mmau --model delta_reentry_sigmoid0
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh mmar --model delta_reentry_sigmoid0
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh mmau --model suffix_kv_lora
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh mmar --model suffix_kv_lora
```

预览不读权重/数据、不导入Torch、不提交；CPU预检只读取资产和校验，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all --check-args
bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all --preflight-only
```

普通提交每模型CPU完整加载一次，再分别做两个benchmark输入/参考/split准入；一个模型或任务失败会记录，继续处理其它独立任务。四项同时入队共申请4张卡，可按单项命令逐项使用。

## 输出与中断恢复

默认总根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_suffix_kv_eval_fp32_step8526_v1/
  delta_reentry_sigmoid0/formal_20261207_225158600335252/step-8526/{mmau,mmar}/
  suffix_kv_lora/formal_20261207_153305552219468/step-8526/{mmau,mmar}/
```

提交报告和JOB日志在远程仓库 `code/RSmol/log/samsone356m_suffix_kv_eval/`。每项保留run_config/input_catalog/raw_generations/progress/evaluation_report/official_evaluation以及官方predictions。输出锁/身份冲突拒绝、逐题fsync/checksum、partial尾先备份、原始记录逐行核验沿用原实现。重跑同一单项命令补缺；已有1000条时验证身份并重新评分，不重新生成。新checkpoint/代码/环境身份变更需新 `--output-root`，单项也支持 `--output-dir`。

完成标准是 `evaluation_report.status=PASS`、`rows_completed=1000`、`official_evaluation.status=PASS`、`reported_rows=1000`。READY_FOR_GPU只表示CPU准入，SUBMITTED只表示入队。

## 验证

本地离线验证入口与报告：`tests/validate_samsone356m_suffix_kv_eval.py`、`audit_reports/samsone356m_suffix_kv_eval_validation.json`；最终交付检查见 `audit_reports/samsone356m_suffix_kv_eval_delivery.json`。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_suffix_kv_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

真实小32层/eager/SDPA/非零LoRA和学得回环参数、完整官方BPE和34111 head、真实WAV前端/54-slot cache/HF generate、独立原训练完整重算、schema5/6序列化、生产meta库存与960宽15:5 GQA、四组1000合成数据经原官方scorer、逐题续跑及实际Bash参数链。小模型音频features/encoder、生产初始化准入、环境/seal/vc/conda是明确夹具；本地torchaudio ABI适配只在测试进程使用。未加载远程生产checkpoint/CUDA，也未验证4090实际显存、吞吐或真实分数。

最终完整离线 CPU 验收 **21/21通过、0skip**。首轮两个公开生成夹具缺EOS/PAD绑定的失败及修正后的定向2/2、完整21/21结果均保存在validation报告。492份原来源字节保持；Python3.10 AST、两Bash入口、README命令和同步清单见delivery报告。
