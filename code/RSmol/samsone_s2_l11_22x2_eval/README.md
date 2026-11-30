# Samsone S2 L11～22 两循环：MMAU／MMAR FP32评测

独立评测用户指定的最终step4264，原Samsone完整评测协议保持。复制隔离自已有 `samsone_s2_late_eval`，只依赖当前 `samsone_s2_l11_22x2_concat_gate` 训练结构，不导入已改名的旧晚层训练包，不修改其他训练/评测入口。`parent_sources.json` 记录31份母本/训练/原评测源码摘要，用于本地确认原文件未改，不是远程加载准入门槛。

本地Windows修改核心代码，经GitHub同步，生产权重/音频/结果在远程Linux。不会自动安装环境、commit/push或提交GPU。

## 固定模型

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l11_22x2_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_145348165513732/formal/checkpoints/model--step-4264.ckpt
```

模型别名默认 `l11_22x2`，常规命令无需传 `--model`；不扫描latest或自动选择其他checkpoint。原生结构为：

```text
L1～10 → [共享L11～22十二层完整块 → 共享门控] × 2 → L23～30 → final norm/head
```

30个物理层，42次block调用，2次门控；L11～22每层各执行两次，其他层各一次。门控分别位于第22、34次block调用后，第一轮也门控。每轮保留完整十二层块输入previous，与candidate按训练时 `[candidate,previous]` 顺序和 `g*candidate+(1-g)*previous` 融合；共享训练后的 `Linear(1152,576)`，逐token逐通道，新训练gate参数664128。评测不重新初始化门控、不post_init覆盖原权重。

从原发布Samsone完整strict构造冻结参考，安装对应两循环训练结构，再strict覆盖完整训练checkpoint。检查schema2、route、step4264、cursor[2,0]、FP32、两次循环/42次schedule、两次共享gate及范围11～22；逐tensor核对完整keys/shape/dtype/finite、加载后等值，保留训练后的projector/全部30层decoder/norm/gate。冻结encoder/SEP/共享embedding与初始化逐值一致，embedding/head三别名和Parameter绑定保持。

只恢复模型，不创建/恢复optimizer、scheduler或训练RNG，不核验S2训练全库，不检查训练源码SHA等于当前checkout；训练code/contract摘要仅记溯源。单项可 `--checkpoint` 指定相同路线step4264副本，不接受其它结构/步数。

## 评测协议与42槽缓存

* 直接使用原 `samsone_eval.arguments.protocol('float32')`：全参数FP32/前向FP32、batch1/eval/no_grad、无AMP/TF32、seed1234。不自动降到BF16，不使用分析实验的字母likelihood。
* SoundFile/libsndfile FP32解码，各声道先torchaudio重采样16k再原生mono；首30秒或右补零480000，原Whisper特征、50audio token、两侧学习SEP。无TorchCodec/FFmpeg/32k/fixed20。
* 原问题和原序选项经原生规范化追加精确 ` answer: `；无题面EOT、无固定prompt256/PAD17，真实动态prefix/mask保持。
* 原Samsone公开入口→AudioLM→HuggingFaceLM→HF generate；greedy、单beam、KV cache、最多100新token、首EOS0停止。保持原native decode skip_special_tokens/strip，将生成原文交原官方evaluation.py，不去字母或替换答案正文。
* MMAU test-mini1000按parquet物理顺序/官方ID关联，原ID.wav优先否则编码bytes；MMAR1000按metadata原顺序/选项空槽和编号保持。空回答计入完整1000分母，任何异常停止续跑，无跳过/补抽。原官方scorer返回0且合法1000分母分数才PASS。

评测专用缓存forward仅用于当前实例，不改训练decoder。42个逻辑执行位置各存一份KV，十二个循环层两轮共享权重、缓存分别存储；物理层编号和Parameter对象保持，原mask/RoPE与final norm一次保持。每个生成forward核验42层轨迹、两次gate位置、一次norm、42槽长度一致。

第一题从真实原生prefix做prefill+两步增量续写，与 **本路线原训练 RecurrentDecoder** 的完整无cache重算比较，logits rtol/atol1e-4、argmax完全相同才继续；不通过即停止。探针即使遇EOS仍继续两步仅为验证增量路径，不改变正式生成EOS停止。首题另做与既有评测相同的观察/无观察公开生成对照；每题音频编码一次，首题公开重复对照额外一次。

## 与原成功评测对齐

提交前和GPU节点只读核对此前成功的原始Samsone FP32结果，默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmar/
```

各目录保留 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。核对原报告PASS/1000、同FP32协议、原初始化checkpoint、metadata/scorer及逐题ID/顺序/问题/原选项/题面/实际音频bytes摘要；允许跨挂载audio_path别名不同但内容必须一致。缺失或差异会列文件/字段/题号并在推理前停止，不修改旧结果。训练后projector输出可以变化，不要求新prefix数值等于原模型。

如果旧成功结果在其他目录，追加 `--reference-root /absolute/original/float32`，根下应含 `mmau/`、`mmar/`。comparison与preflight直接沿用母本。

## 同步和提交

本地仓库根由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x2_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone S2 L11-22 two-pass checkpoint evaluation"
git push
```

远程仓库根，一次提交两项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh all
```

分别提交：

```bash
bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh mmau
bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh mmar
```

每项独立 `pdgpu-4090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、原环境 `mellow_c8204d8`。all只做一次CPU完整模型预检，再分别核对数据/旧评测并提交；一项数据或提交失败继续处理另一项。GPU节点再核对并严格加载。

```bash
# 只预览两个任务的路径和vc参数，不读权重/数据/旧结果、不导入Torch、不提交
bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh all --check-args

# CPU模型加载/数据/原结果核对，不申请GPU
bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh all --preflight-only
```

原初始化默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt`，文本config/tokenizer默认 `models/SmolLM2`，Whisper配置随stage1。支持 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`。单任务可覆盖原数据/评分路径和 `--output-dir`，新输出不能与旧结果/checkpoint目录重叠；`--report`指定当前报告路径。

## 输出和续跑

默认两个独立目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l11_22x2_eval_fp32_step4264_v1/l11_22x2/formal_20261130_145348165513732/step-4264/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l11_22x2_eval_fp32_step4264_v1/l11_22x2/formal_20261130_145348165513732/step-4264/mmar/
```

每项 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema预测文件、`official_evaluation.txt`、`evaluation_report.json`完整保留；报告附加载、42次执行和原结果对齐审计，首题raw含cache对照。提交报告/GPU日志在 `code/RSmol/log/samsone_s2_l11_22x2_eval/`。

相同命令重提补齐剩余题；全部1000已生成则只重评分。逐题fsync；partial尾先备份，坏完整行/进度/输出身份冲突拒绝，进程锁防并发。加载前失败写新目录旁 `*.failure-*.json`，不覆盖旧拥有者结果。以各项最终 `evaluation_report.json` PASS和官方完整1000分母为准；SUBMITTED/READY_FOR_GPU仅表示提交/预检。

## 本地验收边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_l11_22x2_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

新测试覆盖真实小30层Llama/projector、42次执行/两次非恒定已训练gate，eager/SDPA三种prefix长度各六步缓存vs本路线原训练完整重算、全部十二层两次/其它一次、门控22/34、42KV独立、576维9heads/3KVheads/664128 gate短序列、真实checkpoint严格恢复与错结构/缺gate/冻结漂移拒绝、原生EOS/100token、两项完整1000合成流程实际原官方scorer、13+987续跑、partial备份、原音频差异拒绝、CPU只预检一次/失败不提交/一项失败继续及真实Bash入口。

全套同时运行原stage1、原完整eval及前一批单遍/L11～14评测42项回归。小encoder/features/模型tokenizer与全量cohort/model准入明确为夹具；实际原音频/Whisper/完整词表由stage1回归覆盖。已有本地torchaudio ABI适配仅测试进程，不修改生产环境。旧晚层评测原依赖已在另一个用户任务中改名，本次不维护或运行其旧范围回归，新入口不依赖它。

报告 `audit_reports/samsone_s2_l11_22x2_eval_validation.json` 保留实际验收结果。生产checkpoint/CUDA/4090与真实benchmark分数仍待远程提交确认，不以本地CPU通过登记GPU PASS。

最终 **56/56项本地CPU回归通过，无skip**：原42项与新增两循环14项均通过；新增14项也曾单独完整通过。11份Python3.10语法、两个Bash入口及README三块Bash命令、128项同步清单存在/Git未忽略/空白检查通过，31份既有母本/训练/原评测源码摘要未变。沙箱拒读已有SoundFile后获准沙箱外离线验证，无安装/联网。
