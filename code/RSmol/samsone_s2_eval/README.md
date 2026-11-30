# Samsone S2 两模型 × MMAU/MMAR：FP32 原生生成评测

隔离实现于 `samsone_s2_eval/`，固定评测用户指定的两个最终 step4264。数据遍历、题面、音频、原生 greedy generation、官方评分和逐题恢复与此前成功的 `samsone_eval` 保持一致。旧评测、第一阶段、训练、内部分析和 Mizar 文件不修改。

本地 Windows 修改核心代码，经 GitHub 中转；生产 checkpoint、数据和输出在远程 Linux。不自动安装依赖、commit/push 或提交服务器作业。

## 固定的两个 checkpoint

| `--model` | 训练输出路线 | run | 执行结构 |
|---|---|---|---|
| `full` | `samsone134m_s2_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1` | `formal_20261130_094043356544866` | 原30层单遍 |
| `l11_14x3` | `samsone134m_s2_l11_14x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1` | `formal_20261130_105534326247596` | L1～10→[L11～14＋共享门控]×3→L15～30，38次block |

精确路径：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_094043356544866/formal/checkpoints/model--step-4264.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l11_14x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_105534326247596/formal/checkpoints/model--step-4264.ckpt
```

不扫描 latest，不扩展到另外两个晚层循环模型。`--checkpoint` 仅允许单模型时覆盖文件位置，仍须本路线、相同结构和最终4264步；默认无需传入。

## 与原始 Samsone 完整评测的对齐

* FP32 参数/前向、eval、no_grad、无 AMP、TF32 off、seed1234、batch1。禁止 BF16 回退。
* SoundFile/libsndfile FP32解码，torchaudio 各声道先重采样到16k，再原生mono；首30秒/短右补零480000、原Whisper特征、50音频token保持。无TorchCodec/FFmpeg/32k/fixed20。
* 原完整问题与原序选项，经原生规范化后精确追加 ` answer: `；题面不加 `<|endoftext|>`，不固定prompt256，不注入PAD17。真实动态prefix为SEP/audio50/SEP/text，保留原生mask。
* 原生 `Samsone134M.__call__` → `AudioLM.generate` → `HuggingFaceLM.generate` → HF `generate`；greedy、do_sample=False、单beam、原生动态KV cache、max_new_tokens100、首EOS=0停。保留原生decode skip_special_tokens和公开接口strip。
* **生成原文交官方评分，不使用内部分析的字母likelihood。** 不去字母、不改成选项正文、不注入GT，空回答仍进入完整1000分母。
* MMAU test-mini按parquet物理1000行和官方ID关联、原选项顺序；原ID.wav优先，否则原编码bytes。MMAR按官方metadata原1000条顺序，空槽和原编号保持。任何异常停止并续跑，无跳题/补抽。
* 原 `MMAU_test_mini/evaluation.py`、`MMAR/code/evaluation.py` 实际子进程评分，兼容既有scorer output_key；只有返回0、合法总分和1000分母才记PASS。

除模型结构/权重外，上述协议直接使用原 `samsone_eval.arguments.protocol('float32')`。单遍生成直接委托未改动的 `samsone_stage1.runtime.generate`；循环生成保留同一公开原生调用，仅扩展38步执行及缓存审计。

提交前和GPU作业内都只读检查此前成功的原始评测产物，默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmar/
```

每目录需保留 `run_config.json`、`input_catalog.json`、`evaluation_report.json`。检查原报告PASS/1000分母、原FP32协议、metadata/scorer、原始Samsone初始化checkpoint身份，以及逐题ID/顺序/问题/原选项/GT元数据/题面/实际音频bytes摘要。允许挂载别名使绝对audio_path不同，但模型相关输入及内容必须一致。原音频encoder/projector输出随训练模型变化，不要求新模型完整prefix数值等于原模型。

若旧成功结果放在其他目录，追加 `--reference-root /absolute/original_output/float32`；该根下应有 `mmau/`、`mmar/`。缺少或不一致会给出具体文件/字段/行号并在推理前停止，不自动跳过此对齐检查。不会改写这些旧产物。

## Checkpoint恢复及循环缓存

先从原始发布Samsone checkpoint完整构造原生模型，作为冻结encoder/SEP/embedding的逐值参考；循环路线先安装当前对应训练结构，再strict覆盖完整训练state_dict。保留所有训练过的projector、30层LM、final norm和共享gate；不重置gate、不重新post_init。

核对schema1/2、route、step4264、cursor[2,0]、两轮、FP32及循环架构，逐tensor检查完整names/shape/dtype/finite与恢复后等值，冻结部分与初始化相同，embedding/head三别名及Parameter绑定保持。只恢复模型，不创建/恢复optimizer、scheduler或训练RNG，不核验S2全库或要求训练源码SHA等于当前checkout；训练code/contract摘要仅记录。文件摘要仅用于原始评测对齐和本次输出续跑配对。

原循环训练decoder禁止cache。新 `recurrent.py` 仅作用于这个评测实例，保留原30个物理层和Parameter，通过每次attention调用的cache view将原physical slot映射到38个独立logical slot；不改原层 `layer_idx`，不复制循环层权重。三轮（含第一轮）共享同一已训练concat gate，原[candidate,previous]次序/融合公式不变，mask/RoPE保持，final norm仅一次。每个生成forward核验38层、3gate、1norm和38槽相等长度。

每项循环任务第一题，在同一个真实prefix上做prefill+两步续写，与原训练 `RecurrentDecoder` 完整无cache重算逐步对照。logits rtol/atol均1e-4、argmax必须完全一致；不通过即停止，不静默换算法/精度。探针包括EOS后强制续写以覆盖增量路径，但不改变正式生成的EOS停机。另保留与原评测相同的第一题观察/无观察公开调用生成对照。每题只编码一次音频，第一题额外公开对照编码一次。

## 同步和提交

本地仓库根（由用户执行）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add comparable Samsone S2 checkpoint evaluation"
git push
```

远程仓库根提交全部四项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_eval_4090.sh all
```

也可分两个模型，各自一次提交两项：

```bash
bash code/RSmol/run_samsone_s2_eval_4090.sh all --model full
bash code/RSmol/run_samsone_s2_eval_4090.sh all --model l11_14x3
```

四条单独提交命令：

```bash
bash code/RSmol/run_samsone_s2_eval_4090.sh mmau --model full
bash code/RSmol/run_samsone_s2_eval_4090.sh mmar --model full
bash code/RSmol/run_samsone_s2_eval_4090.sh mmau --model l11_14x3
bash code/RSmol/run_samsone_s2_eval_4090.sh mmar --model l11_14x3
```

每项 `pdgpu-4090 / 1 GPU / 8 CPU / 32G / 1 node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 与 `mellow_c8204d8`。每选中模型CPU完整加载预检一次，再分别核对数据/旧评测和提交；一个模型/任务失败仍处理其他任务。GPU节点重新检查并加载。

```bash
# 不读权重/数据/旧结果，不提交：预览四项精确路径与vc参数
bash code/RSmol/run_samsone_s2_eval_4090.sh all --check-args

# 完整CPU预检/数据/旧评测对齐，但不提交GPU
bash code/RSmol/run_samsone_s2_eval_4090.sh all --preflight-only
```

原初始化默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt`，配置/tokenizer默认 `models/SmolLM2`，Whisper配置随第一阶段包。支持 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`；单项可覆盖原数据/评分路径。`--output-dir`只允许单模型单benchmark；不允许把新输出放在旧结果或checkpoint目录内。`--report`是当前提交/单项报告路径。

## 输出与续跑

默认新根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_eval_fp32_step4264_v1/`：

```text
full/formal_20261130_094043356544866/step-4264/mmau/
full/formal_20261130_094043356544866/step-4264/mmar/
l11_14x3/formal_20261130_105534326247596/step-4264/mmau/
l11_14x3/formal_20261130_105534326247596/step-4264/mmar/
```

每项保留 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、官方schema predictions、`official_evaluation.txt`、`evaluation_report.json`；报告附原评测对齐、模型恢复和循环执行审计。首题raw中含cache/reference对照。提交报告和GPU日志独立放在 `code/RSmol/log/samsone_s2_eval/`。

相同命令重提只补缺失题，全部生成完成则仅重新评分；每题fsync。partial尾先备份再恢复，坏完整行/输出身份/进度冲突拒绝；原结果不混写。进程锁防止同一输出并发。加载前失败报告在新输出目录旁的 `*.failure-*.json`，不覆盖已有结果。

`SUBMITTED`和`READY_FOR_GPU`只表示提交/预检；以四个最终 `evaluation_report.json` 的PASS及完整官方1000分母为准。

## 本地验证边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖原第一阶段/完整评测回归、真实FP32小30层Llama和38次循环的eager/SDPA缓存对照、576维门控短序列、训练状态strict恢复/坏状态拒绝、EOS与100token上限、四项完整1000合成cohort和真实官方scorer、13+987续跑、旧评测差异拒绝及真实Bash入口。音频encoder/features/部分模型tokenizer及全量任务的模型/metadata准入明确为夹具；不表示生产权重/CUDA/4090已经通过。测试仅复用已有本地依赖，torchaudio未用native扩展适配仅测试进程。

最终 **42/42项本地CPU回归通过，无skip**：原29项加新适配13项。真实缓存对照覆盖eager/SDPA、多种prefix长度和六步连续解码；576维/9heads/3KVheads/664128参数门控短序列也通过。四项完整1000题合成流程实际调用原官方scorer，空回答仍保留分母，完整重跑不再生成。

11份Python3.10语法、两个Bash入口、README四块Bash命令及89项同步清单存在/Git未忽略检查通过。首轮测试暴露help入口提前导入Torch和测试子进程依赖路径问题，以及把MMAU物理顺序误当metadata顺序的测试断言；修正后13项适配及完整42项均通过。实际结果保存在 `audit_reports/samsone_s2_eval_validation.json`，保留失败历史。生产模型和真实分数由用户同步后远程运行验证。
