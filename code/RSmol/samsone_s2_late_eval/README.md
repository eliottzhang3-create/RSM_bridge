# Samsone S2 晚层模型：两checkpoint × MMAU/MMAR

从已交付的 `samsone_s2_eval/` 复制隔离到本目录，仅评测用户指定的 L18～21、L23～26 三循环最终 step4264。此前单遍/L11～14评测入口、续跑身份、训练代码及原始Samsone评测均保持。`parent_sources.json` 记录复制母本及两条训练路线35份既有文件的摘要，用于本地验收未改原文件，不作为生产加载门槛。

本地Windows修改核心代码，经GitHub中转；权重、音频和输出位于远程Linux。不会自动commit/push、安装依赖或申请GPU。

## 模型与严格加载

| `--model` | run | 模型结构 |
|---|---|---|
| `l18_21x3` | `formal_20261130_131111322100526` | L1～17 → [共享L18～21＋共享门控]×3 → L22～30 |
| `l23_26x3` | `formal_20261130_110904301092954` | L1～22 → [共享L23～26＋共享门控]×3 → L27～30 |

精确checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l18_21x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_131111322100526/formal/checkpoints/model--step-4264.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l23_26x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_110904301092954/formal/checkpoints/model--step-4264.ckpt
```

两个模型均30个物理层、38次block调用、3次gate；循环四层各前向3次，包含第一轮的门控。门控融合本轮块输入previous与四层计算结果candidate，保持训练公式 `sigmoid(Linear(cat(candidate, previous)))` 和 `g*candidate+(1-g)*previous`。所有轮共享原四层参数与同一个576维逐token逐通道gate，final norm仅一次。

先从原发布Samsone严格构造初始化参考，再按当前模型导入其自己的训练 `recurrent.install`，最后strict覆盖训练checkpoint完整state。保留训练后的projector、30层LM、norm、gate，不重置gate，不post_init。核对schema2/route/step4264/cursor[2,0]/两轮/FP32，以及对应循环层范围、三轮/38次轨迹和共享门控。两个模型的state名称/形状相同，范围合同检查必不可少。逐tensor检查keys/shape/dtype/finite、加载后等值，冻结encoder/SEP/embedding与初始化相同，保留embedding/head三别名和Parameter绑定。

只恢复模型，不创建/恢复optimizer、scheduler或训练RNG，不读S2训练数据，不要求训练源码SHA与当前checkout相同。训练code/contract摘要仅记溯源；文件摘要用于此次输入对齐与输出续跑配对。默认不扫描latest；单模型可用 `--checkpoint` 指定相同路线/step4264的副本路径。

## 原生FP32生成与可比性

数值协议直接复用此前原始Samsone完整评测的 `samsone_eval.arguments.protocol('float32')`：

* FP32参数和前向，eval/no_grad，无AMP/TF32，seed1234，batch1；不使用内部分析的BF16或字母likelihood。
* SoundFile/libsndfile解码，torchaudio逐声道16k重采样后mono；首30秒或右补零480000，原Whisper特征、50audio token和两侧学习SEP。无TorchCodec/FFmpeg/旧Mizar32k或fixed20路径。
* 原问题和原序选项，原生规范化后精确追加 ` answer: `，无题面EOT；动态长度、真实mask，不固定prompt256/PAD17。
* 保持原Samsone公开入口→AudioLM→HuggingFaceLM→HF generate；greedy、单beam、KV cache、最多100新token、首EOS0停止，原decode skip_special_tokens/strip。
* MMAU test-mini原parquet1000行物理顺序/官方ID关联，原ID.wav优先否则原编码bytes；MMAR原metadata1000题顺序、空槽及原编号保持。GT仅元数据，不进入模型额外输入。
* 原始生成文本原样送原官方evaluation.py，不去字母、不替换为选项正文、不用候选likelihood计分。空回答保留全1000分母；异常停止续跑，不跳题/补抽。官方返回0、合法总分且1000分母才PASS。

缓存适配仅作用于当前评测实例。38个逻辑执行位置各存一份KV，循环三轮权重共享但缓存独立，不修改物理层 `layer_idx`。按模型选择范围和轨迹；每forward核对38次block、3次gate及其发生位置（L18～21为第21/25/29次block后；L23～26为第26/30/34次后）、一次norm及38槽等长。保留原mask/RoPE，不修改训练decoder源码。

每项第一题在真实prefix上做prefill+两步增量解码，对照**该路线原训练decoder**无cache完整重算，logits rtol/atol1e-4且argmax必须精确一致；不通过即停止，不自动切换算法/精度。另保留首题观察/无观察公开生成逐token/prefix对照。探针对EOS后强制继续只为检查增量路径，不改变正式生成EOS停止。

提交前和GPU节点都会只读核对此前成功的原始Samsone FP32结果：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmar/
```

各目录保留 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。核对原报告PASS/1000分母、同FP32协议、原初始化checkpoint、metadata/scorer及逐题ID/顺序/题面/选项/实际音频bytes摘要。允许挂载别名造成audio_path不同，内容与模型相关输入必须相同。若原成功结果另存，传 `--reference-root /absolute/original/float32`（根下包含mmau/mmar）；缺失或不一致会说明文件/字段/题号并停止，不跳过核对或改写旧结果。新projector输出随训练变化，不要求新prefix数值与原模型相同。

## 同步与提交

本地由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_late_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add comparable late-range Samsone S2 evaluation"
git push
```

远程仓库根一次提交**本次新增四项**，不重提前一批：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_late_eval_4090.sh all
```

按模型提交，每条各两个benchmark：

```bash
bash code/RSmol/run_samsone_s2_late_eval_4090.sh all --model l18_21x3
bash code/RSmol/run_samsone_s2_late_eval_4090.sh all --model l23_26x3
```

四条单项命令：

```bash
bash code/RSmol/run_samsone_s2_late_eval_4090.sh mmau --model l18_21x3
bash code/RSmol/run_samsone_s2_late_eval_4090.sh mmar --model l18_21x3
bash code/RSmol/run_samsone_s2_late_eval_4090.sh mmau --model l23_26x3
bash code/RSmol/run_samsone_s2_late_eval_4090.sh mmar --model l23_26x3
```

每项独立 `pdgpu-4090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、原 `mellow_c8204d8`。每选中模型CPU严格加载预检一次，再各任务检查数据/原结果并提交；一模型或一项失败仍处理其他任务。GPU节点再核对及加载。

```bash
# 只预览四项路径和vc参数；不读权重/数据/旧结果、不导入Torch、不提交
bash code/RSmol/run_samsone_s2_late_eval_4090.sh all --check-args

# 实际CPU预检和输入对齐，不提交GPU
bash code/RSmol/run_samsone_s2_late_eval_4090.sh all --preflight-only
```

默认原初始化 `models/Samsone/samsone_134m_model_bf16.ckpt`、SmolLM2配置/tokenizer和随第一阶段包的Whisper配置。支持 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`；单项可覆盖原数据/评分路径。`--output-dir`仅允许单模型单benchmark且不能与旧结果/checkpoint目录重叠。原先 `run_samsone_s2_eval_4090.sh all` 仍只提交full/L11～14四项。

## 输出和续跑

新输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_late_eval_fp32_step4264_v1/`：

```text
l18_21x3/formal_20261130_131111322100526/step-4264/mmau/
l18_21x3/formal_20261130_131111322100526/step-4264/mmar/
l23_26x3/formal_20261130_110904301092954/step-4264/mmau/
l23_26x3/formal_20261130_110904301092954/step-4264/mmar/
```

每项保存 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema预测文件、`official_evaluation.txt`、`evaluation_report.json`，包含恢复和旧评测对齐审计。首题raw保留对应训练decoder的cache对照；逐题记录原文、两套token IDs、prefix/mask/音频/特征指纹。

相同命令重新提交补缺失题，1000题完成后只重评分，逐题fsync；partial尾先备份再恢复，完整坏行/进度/输出身份冲突拒绝，进程锁防并发。模型/benchmark/run输出隔离，不混写前一批。加载前失败保存在新目录旁 `*.failure-*.json`，不覆盖已有拥有者。提交报告及GPU日志在 `code/RSmol/log/samsone_s2_late_eval/`。

`SUBMITTED/READY_FOR_GPU`仅代表排队/预检通过；以各项最终 `evaluation_report.json` PASS及官方完整1000分母为准。

## 本地验证与边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_late_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

新测试覆盖两模型真实小30层Llama/projector及38次循环、非恒定已训练gate、eager/SDPA三种prefix长度/六步缓存对照、正确物理层计数/门控位置、576维9heads/3KVheads/664128参数gate、真实checkpointstrict恢复、错路线/错范围/缺gate/FP32/冻结漂移拒绝、原生EOS/100token、四项完整1000合成流程实际官方scorer、两模型13+987续跑、partial备份、空答分母、旧结果差异拒绝、真实Bash入口/每模型预检一次/独立失败继续及母本文件未变。

全套同时运行原第一阶段、原完整评测和前一批S2评测回归。小模型encoder/features/模型tokenizer及完整1000cohort/model准入明确为夹具；本地ABI适配仅测试进程。不代表远程生产checkpoint/CUDA/4090已经通过。实际验收记录在 `audit_reports/samsone_s2_late_eval_validation.json`，真实模型和benchmark分数由远程提交确认。

最终 **56/56项本地CPU回归通过，无skip**：新增晚层14项与此前42项全部通过；新增14项也曾单独完整通过。两路线eager/SDPA、三种prefix长度各六步缓存对照、正确门控位置、真实576维短序列，以及四项完整1000合成流程实际官方评分、两路线13+987恢复均通过。11份Python3.10语法、两个Bash入口和README四块Bash命令、114项同步清单存在/Git未忽略检查通过；35份既有母本/训练文件摘要未变。沙箱拒读已有SoundFile后获准沙箱外离线验证，无安装/联网。
