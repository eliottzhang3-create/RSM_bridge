# Samsone S2 L9～12／L16～19：MMAU和MMAR评测

独立实现于 `samsone_s2_ranges_eval/`，固定评测用户指定的两个最终step4264，默认提交各自MMAU1000/MMAR1000，共四项。复用原Samsone完整FP32生成和官方评分协议。复制隔离自旧晚层评测器，改为只依赖当前L9～12/L16～19训练结构；已有训练、评测、两循环实现和结果保持。`parent_sources.json`记录35份既有母本/训练/测试文件摘要，供本地验收原文件未改，不作为生产加载门槛。

本地Windows修改核心代码，经GitHub同步；checkpoint、数据和输出留在远程Linux。不会自动安装依赖、commit/push或提交GPU。

## 精确模型绑定

| `--model` | 固定run | 结构 |
|---|---|---|
| `l9_12x3` | `formal_20261130_161621627269866` | L1～8 → [共享L9～12＋共享门控]×3 → L13～30 |
| `l16_19x3` | `formal_20261130_161646501062335` | L1～15 → [共享L16～19＋共享门控]×3 → L20～30 |

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l9_12x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_161621627269866/formal/checkpoints/model--step-4264.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l16_19x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_161646501062335/formal/checkpoints/model--step-4264.ckpt
```

不扫描latest，不自动选择其他训练run。两个模型均30个物理层、38次block调用和3次共享gate，循环四层各执行三次；第一轮和最后一轮也门控。gate融合本轮完整四层块输入previous与candidate，严格按训练时 `[candidate,previous]` 和 `g*candidate+(1-g)*previous`；共享训练后的Linear(1152,576)，共664128 gate参数，不重新初始化或post_init。final norm仅一次。

加载顺序：原发布Samsone完整strict构造冻结参考→安装**对应路线自己的训练decoder**→strict覆盖完整训练checkpoint。核对schema2/route/step4264/cursor[2,0]/FP32、正确循环范围/三轮/38次schedule及共享gate。两模型state名称形状相同，范围合同检查防止“加载成功却执行错模型”。完整tensor keys/shape/dtype/finite、加载后逐值相同、冻结encoder/SEP/embedding与初始化相同、embedding/head三别名及Parameter绑定均核对。保留训练后的projector/全部30层decoder/final norm/gate。

只恢复模型，不创建/恢复optimizer、scheduler或训练RNG，不核验S2训练全库，不要求训练源码SHA与当前checkout一致；训练摘要只记录。单模型可用 `--checkpoint` 传相同路线step4264副本。

## 生成、缓存与可比性

固定沿用此前原始Samsone完整评测 `samsone_eval.arguments.protocol('float32')`：

* 全参数/前向FP32，batch1、eval/no_grad、无AMP/TF32、seed1234；不自动降为BF16。
* SoundFile/libsndfile FP32解码，torchaudio逐声道16k后原生mono；首30秒或右补零480000，原Whisper特征、50audio和两学习SEP。无TorchCodec/FFmpeg/旧Mizar32k或fixed20。
* 原问题、原序选项经原生规范化后精确追加 ` answer: `，不添加题面EOT；真实动态prefix/mask，不固定prompt256/PAD17。
* 原公开Samsone→AudioLM→HuggingFaceLM→HF generate，greedy、单beam、KV cache、最多100新token、首EOS0停止，原decode skip_special_tokens/strip。
* 生成原文交原官方evaluation.py，不去字母、不替换为选项正文，不使用内部分析的字母likelihood。MMAU按parquet物理1000行/官方ID/原选项顺序，原ID.wav优先否则原编码bytes；MMAR按metadata原1000顺序、保留空槽和原编号。GT仅元数据，空回答仍计完整1000分母，异常停并续跑、不跳题补抽。
* 原官方scorer返回0且有效总分分母1000才PASS，保留原官方分项和stdout/stderr。

缓存适配只作用于当前评测实例，38个逻辑执行位置各有一份KV；同一循环层三轮共享权重但缓存独立。物理layer_idx、原Parameter对象、mask/RoPE保持。每forward核验38次层轨迹、3gate、一norm、38槽等长；门控必须在L9～12的第12/16/20次block后，或L16～19的第19/23/27次block后发生。

各循环任务首题在真实native prefix上做prefill+两步增量解码，与**对应路线原训练RecurrentDecoder**无cache完整重算逐步比较，logits rtol/atol1e-4且argmax精确相同才继续；不通过即停，不自动改算法/精度。探针对EOS后的强制续写只验证增量路径，不改变正式EOS停止。首题另保留观察/无观察公开调用的token/text/prefix对照，每题正常只编码一次音频。

提交前和GPU节点只读核对此前成功的原始Samsone FP32结果，默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmar/
```

各目录应保留 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。检查原报告PASS/1000、同原协议、原初始化checkpoint、metadata/scorer及逐题ID/顺序/问题/选项/题面/实际音频bytes。允许挂载路径别名不同但内容相同，不要求训练后projector的prefix数值等于原模型。旧成功结果另存时用 `--reference-root /absolute/original/float32`，根下含mmau/mmar；缺失或差异具体报文件/字段/题号，不改写旧结果。

## 同步和提交

本地仓库根由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_ranges_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone S2 L9-12 and L16-19 evaluation"
git push
```

远程仓库根，一次提交本次四项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all
```

按模型提交，每条各两项：

```bash
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all --model l9_12x3
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all --model l16_19x3
```

四条单项命令：

```bash
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh mmau --model l9_12x3
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh mmar --model l9_12x3
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh mmau --model l16_19x3
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh mmar --model l16_19x3
```

每项独立 `pdgpu-4090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`。每选中模型CPU完整严格加载预检一次，再逐任务核对数据/旧结果与提交；一个模型/任务失败仍处理其他任务。GPU节点重新核对并加载。

```bash
# 只看四项参数，不读资产、不导入Torch、不提交
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all --check-args

# 实际CPU模型、数据和原结果预检，不申请GPU
bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all --preflight-only
```

原初始化默认 `models/Samsone/samsone_134m_model_bf16.ckpt`，SmolLM2配置/tokenizer及随stage1的Whisper配置保持。支持 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`；单项可覆盖原数据/评分路径和 `--output-dir`。新输出不能与旧结果/checkpoint目录重叠。

## 输出、恢复与状态

默认新根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_ranges_eval_fp32_step4264_v1/`：

```text
l9_12x3/formal_20261130_161621627269866/step-4264/mmau/
l9_12x3/formal_20261130_161621627269866/step-4264/mmar/
l16_19x3/formal_20261130_161646501062335/step-4264/mmau/
l16_19x3/formal_20261130_161646501062335/step-4264/mmar/
```

每项保留 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema预测、`official_evaluation.txt`、`evaluation_report.json`，报告含恢复/原结果对齐审计，首题raw含缓存对照。逐题记录原生成文本、两套token IDs、prefix/mask/音频/特征指纹。日志及提交报告在 `code/RSmol/log/samsone_s2_ranges_eval/`。

相同命令重提补缺失题；1000题完成后只重评分。逐题fsync、partial尾先备份、完整坏行/进度/身份冲突拒绝，进程锁防并发，不混写其他模型结果。加载前失败写新目录旁 `*.failure-*.json`，不覆盖旧拥有者。以最终各项evaluation_report PASS与官方完整1000分母为准；SUBMITTED/READY_FOR_GPU仅表示提交/预检。

## 本地验证边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_ranges_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

新测试分别验证两范围真实FP32小30层Llama/projector/非恒定已训练gate，eager/SDPA三种prefix长度各六步缓存与各自原训练完整重算、正确物理层调用计数和gate位置/38KV/Parameter保持，576维9heads/3KVheads/664128 gate短序列、完整checkpointstrict恢复和跨路线伪造范围/坏state拒绝，原生EOS/100token/无题面EOT/公开生成对照、四项完整1000合成流程实际原官方scorer、空答分母/原序空槽/完成零再生成、两模型13+987恢复、partial备份、旧音频差异拒绝、CPU每模型一次/失败继续/真实Bash入口。

全套同时复验原stage1/原完整eval/前一批单遍与L11～14的42项。小encoder/features/模型tokenizer及全量cohort/model准入明确为夹具；原stage1另验真实音频/Whisper/完整词表。已有本地ABI适配仅测试进程，无安装或生产环境修改。本次不维护旧晚层包，不把旧依赖仍可用作为交付结论。

验收报告 `audit_reports/samsone_s2_ranges_eval_validation.json` 记录实际结果。生产checkpoint/CUDA/4090和真实分数须远程提交确认，本地CPU测试不表示生产PASS。

最终 **56/56项本地CPU回归通过，无skip**，包含本次两范围14项与此前42项。11份Python3.10语法、两个新Bash入口和README四块Bash命令、141项同步清单存在/Git未忽略/空白检查通过；35份既有母本/训练/测试源码摘要未变。沙箱拒读已有SoundFile后获准沙箱外离线验收，无安装联网。
