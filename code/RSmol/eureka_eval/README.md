# Eureka-Audio-Instruct：BF16/SDPA 推理与 MMAU/MMAR 完整评测

2026-12-05评测题面更新：MMAU/MMAR完整eval在原问题和原序选项后换行追加用户指定的原句：

```text
Reply only with the correct option's letter and exact text, without any explanation or discussion of other options.
```

指令位于原生user文本内，不新加system消息。完整eval protocol schema3记录精确指令及位置，新默认输出`eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1/{mmau,mmar}`。原题面、选项、音频、GT和顺序不改，保存`benchmark_prompt`供原始题面比较，`prompt`是实际包含指令的模型输入。原始回复仍直接交官方scorer，生成上限512、BF16/SDPA/greedy/cache/repetition1.05和原生模板保持。旧输出保留，新题面必须重新生成，不能复用旧行。

本次完整27/27项离线CPU测试通过、0skip，约48秒，包含指定原句/GT隔离、真实原生模板与音频一致、两项各1000题原评分器、13+987恢复、旧题面身份拒绝及原参考题面比较；默认512及显式100/512共六个提交参数往返通过且不导入Torch。当前同步清单56项。真实GPU新题面生成和分数仍待远程运行。

这次修改限于完整eval题面；`run_eureka_infer_3090.sh`的原试跑/自由音频题面以及tracing/angular输入保持原合同。下文2026-12-04记录是旧题面历史；当前完整eval以本段和以下正式命令为准。

2026-12-04生成预算更新：用户要求将生成上限改为512，当前CLI、共享runtime和protocol默认值均为512。完整重新评测命令为 `bash code/RSmol/run_eureka_eval_3090.sh all --max-new-tokens 512`，独立输出t512_v2，原t100_v2结果保留。仅改变输出预算；原生输入、BF16/SDPA、greedy/cache、repetition1.05和官方scorer保持。

2026-12-04验收v2更新：用户回传MMAU/MMAR两组完整采样步的KV/RoPE检查均通过、BF16 top1均相同；BF16默认SDPA和固定math仍超出旧logit阈值，精确升FP32的math对照最大误差分别6.29e-5/4.86e-5且全部满足1e-4，参数对象恢复。证据支持低精度不同计算形状的数值误差；不能据此宣称BF16 logits逐项等价或后续所有无cache生成都相同。选取字段已记录audit_reports/eureka_cache_remote_evidence.json，注明用户提供、未获得原完整JSON。

现在分开记录BF16数值对照与缓存正确性：原BF16 atol0.125/rtol0.02原样保留为strict_bf16_status；若strict PASS，沿用原路径。若仅数值超差，则必须原生prefill与生成首步一致、三步finite/top1/KV/RoPE均正确、BF16 math同样无结构/top1问题、同延长token的FP32 math严格通过1e-4、全部生产参数/缓冲对象已恢复，才经STRICT_FP32_WITH_NATIVE_BF16_TOP1路径通过；任一失败、诊断异常/OOM/超1024限制均拒绝。只有FP32通过或只有top1相同均不充分。FP32仅用于首题检查，实际生成和完整eval仍是BF16/SDPA/cache。

cache_reference.status记录联合验收结论，strict_bf16_status保留原数值失败，numerical_drift_recorded及validation_route解释原因；inference/evaluation_report也保存首题验收。生成设置保持，验收策略已写入protocol schema2，默认新输出v2，拒绝与旧v1结果混用。同步后先运行 `bash code/RSmol/run_eureka_infer_3090.sh all` 验证各前5题；旧失败目录保留。本次CPU23/23通过、0skip，约65秒；新增真实FP32缓存错误仍拒绝、BF16数值漂移保留原FAILED但须独立证据通过、逐项缺失/失败条件拒绝。更新后的真实GPU试跑仍待用户运行。

本路线实现推理与 eval。用户已澄清“训练实现”为笔误；这里没有新增训练、tracing 或 angular。

本地 Windows 维护核心代码，经 GitHub 同步到远程 Linux；生产权重、数据、日志与输出保留在远程。模型目录默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`，身份为 `cslys1999/Eureka-Audio-Instruct`。使用现有 conda `Eureka`、Torch/torchaudio2.11.0+cu128、Transformers4.57.6、tokenizers0.22.2。无需安装外部flash-attn或为此安装nvcc。

## 模型与原生输入

共享 `eureka_audio` 显式加载项目内的适配类，继承固定官方实现，仅覆盖Whisper encoder与Qwen3 backbone构造，二者都选择SDPA。不会依靠外层参数尝试覆盖内部写死的FA2，也不会从HF动态缓存重新执行远程目录内的原FA2类。

保留28层Qwen3/hidden2048、32层Whisper-large-v3/128mel、原MoE专家计算、参数名、BF16和HF生成。源代码与许可证在 `eureka_audio/upstream/`，HF revision、GitHub revision及原文SHA在sources.json；`reference_api.py`只有音频工具import路径适配。原远程模型资产不改。

CPU preflight仅检查现有依赖、真实PCM解码/重采样、模型小文件和分片头、meta模型参数库存及processor；不在登录节点加载完整模型或运行CUDA。已固定发布小文件身份；不同配置/tokenizer/template/mel/index/源码明确报错。GPU加载记录分片完整SHA、loading_info，检查实际前向参数覆盖/shape/BF16/finite、两个子模型逐层SDPA，以及embedding/实际head绑定及源值。发布权重中17个未构造key为原理解模型之外的音频生成分支和顶层lm_head，逐key记录；实际使用 `backbone.lm_head`，不能随机补建活动参数。

输入保留Eureka官方流程：

1. 显式SoundFile/libsndfile FP32解码，文件或parquet原编码bytes。
2. 官方mono→torchaudio重采样16k→波形补1280点倍数→自带mel_filters与NumPy log-Mel→3000帧分块，保持官方末块log-Mel补值。
3. 完整录音、动态音频token数量；不使用Samsone首30秒/480000点/固定50token。上下文超限或OOM明确失败并保留进度，不改裁剪或精度后继续。
4. user消息内先 `audio_url` 再text，使用模型原生 `Qwen3OmniMoeProcessor.apply_chat_template`，`enable_thinking=False`、`add_generation_prompt=True`；沿用官方逐段tokenize与音频占位展开，音频token_type=3、文本/边界=0。
5. eval题面复用原问题和 `a) ... b) ...` 固定原序选项；MMAR空槽原编号保留。大小写不经Samsone归一化，不加Samsone ` answer: `；在原问题/选项之后追加页首指定的letter+exact text指令。GT仅存元数据和评分，不传给生成接口。

SoundFile是明确采用的解码适配，不调用TorchCodec/FFmpeg再静默fallback。其余前处理由固定官方函数执行。SDPA内部使用Torch的kernel分派，不依赖外部flash-attn；报告请求后端和实际attention配置，不把kernel可用性当执行证据。

## 生成与可比性

每题batch1、BF16、eval/inference_mode、TF32关闭、seed1234；HF greedy、单beam、cache开启、repetition_penalty1.05，EOS151645/PAD151643、首EOS停止。默认最多512个Eureka新token，保留显式100供旧预算对照；输出默认目录包含上限，同目录不能改变上限续跑。

temperature1/top_p1/top_k50在greedy下不参与抽样，显式覆盖以免继承不匹配配置；完整generation_config默认值及生效合同记录在报告。原API的skip_special_tokens与生成ID过滤保留，不额外strip/清洗/答案替换。保存完整151936模型词表IDs、decode用IDs、过滤数量及原文；tokenizer仅151676项，不裁logits词表。

与既有eval可比的部分是：相同官方MMAU1000/MMAR1000、原题ID/顺序/选项与源录音、相同原始官方scorer和完整1000分母、greedy与cache。差异明确包括：新增reply-only指令、当前Eureka512而Samsone100新token、Eureka BF16而Samsone FP32、各自tokenizer、原生chat template、完整录音前处理和repetition1.05。旧Eureka结果独立保留，结果不称为“只换权重”的受控消融。

可选 `--reference-root /absolute/samsone356m_eval_fp32_v1/float32` 只读比对旧成功结果，要求该根包含mmau/和mmar/；逐题核对原题/选项/追加指令前的benchmark_prompt/源音频内容SHA、metadata与scorer，并核对实际prompt恰好追加指定指令，记录协议差异。默认独立核对官方数据资产，不要求旧模型checkpoint存在。

## 同步本地代码

在Windows仓库根执行，先审阅暂存内容：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add reply-only instruction to Eureka MMAU and MMAR eval"
git push
```

同步清单只包含本路线、规划文档/RM、目标验收报告/测试及必要只读共享依赖，不包含生产资产或本地测试依赖。没有自动commit/push或提交GPU。

## 远程检查与推理试跑

在远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 只预览参数，不导入Torch、不读模型/数据、不提交。
bash code/RSmol/run_eureka_infer_3090.sh all --check-args

# CPU真实环境、模型资产和各前5题检查，不申请GPU。
bash code/RSmol/run_eureka_infer_3090.sh all --preflight-only

# 两个单卡小样本作业：MMAU/MMAR各原序前5，当前默认上限512。
bash code/RSmol/run_eureka_infer_3090.sh all
```

试跑默认输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_infer_bf16_sdpa_t512_v2/`，各benchmark下创建独立时间戳run目录，避免不同试跑混写。明确 `--output-dir` 时同身份可续跑；`--output-root`指定mmau/和mmar/共同根。

单个真实音频推理，用本机实际存在的音频路径：

```bash
bash code/RSmol/run_eureka_infer_3090.sh audio \
  --audio /absolute/path/to/audio.wav \
  --question 'Describe the sound in this audio.'
```

少量512-token试跑可执行：

```bash
bash code/RSmol/run_eureka_infer_3090.sh all --samples 2 --max-new-tokens 512
```

GPU试跑检查真实完整模型、两类SDPA、每题一次音频编码、28层cache长度及finite logits；首题做prefill与两步受控增量，和实际多模态embeddings完整重算对照，再比较有/无只读观察的生成IDs/原文和输入。即使首题EOS，缓存探针仍可受控延长，但不改正式回答。按页首v2协议分别记录BF16数值对照及结构/严格FP32联合验收；CPU FP32小模型另有更严格SDPA/eager与因果前缀测试。记录原误差，不自动增大容忍阈值。

## 完整 eval 提交

已有原生推理已由用户确认通过；本次题面变更直接提交完整评测，不增加独立GPU试跑要求：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM

# 可先预览或完整CPU预检。
bash code/RSmol/run_eureka_eval_3090.sh all --check-args
bash code/RSmol/run_eureka_eval_3090.sh all --preflight-only

# 分别提交MMAU1000和MMAR1000两个单卡作业。
bash code/RSmol/run_eureka_eval_3090.sh all --max-new-tokens 512
```

也可单独提交：

```bash
bash code/RSmol/run_eureka_eval_3090.sh mmau
bash code/RSmol/run_eureka_eval_3090.sh mmar
```

每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`、原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，wrapper明确激活Eureka。GPU任务只能走这些vc入口，登录节点不直接执行benchmark/probe模块。all共享CPU模型资产检查，分别核对数据/提交，一项失败保留另一项状态。

正式默认目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1/mmar/
```

每项保存run_config、model_load_report、input_catalog、official_records、逐题raw_generations/progress、首步logits、官方schema预测、official_evaluation及evaluation_report。提交报告和队列日志在远程 `code/RSmol/log/eureka_infer/`、`log/eureka_eval/`。正式每项1000个唯一ID完成且原官方scorer报告完整1000分母，才标记eval PASS；答错/空回答不当作系统失败。

## 恢复与CPU重评分

相同命令重复执行可续跑，仅补缺题。输出绑定权重、源码、配置/tokenizer/template/mel、原数据/源音频/scorer、环境与生成合同；改变任一身份需新输出目录。

使用独立Eureka词表/EOS/停止校验与journal，逐题fsync、进程锁，raw写入而progress未写时安全重建；不完整尾行先备份再截断，完整坏行/重复ID/内容摘要冲突拒绝。首题缓存/重复生成与logits证据也是完整性检查的一部分。

已完成1000题再运行同命令自动走CPU重评分，不加载权重、不解码音频、不申请GPU；也可显式：

```bash
bash code/RSmol/run_eureka_eval_3090.sh all --score-only
```

CPU重评分读取已冻结official_records/input_catalog/raw与当前相同官方scorer，输出rescore_report，保留原GPU评测报告。scorer、源码或合同变化明确拒绝。GPU系统异常保存failed_phase和原始traceback；claim之前失败写输出旁的独立failure报告，不覆盖已有拥有者。

## 已有回复的CPU首选项评分

当模型只输出字母时，可对现有`raw_generations.jsonl`额外计算首选项准确率。独立脚本仅用Python标准库，不导入Torch/Transformers/NumPy，不读权重或音频、不生成、不调用vc，也不核对当前生成源码身份。只读取raw中每行的`sample.choices/answer/id/row_index`与`generation.generated_text`，不依赖预测JSON或官方评分输出。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
python code/RSmol/scripts/rescore_eureka_first_option.py \
  --root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1
```

默认同时评分mmau/mmar、每项必须完整1000个唯一ID/连续原行。终端打印`correct/1000`、百分比及无法解析/无效槽/未映射GT计数。结果另存根目录下`first_option_scores_v1/`：`first_option_summary.json`、`mmau_first_option_report.json`、`mmar_first_option_report.json`及两份`*_first_option_details.jsonl`。原始raw、evaluation_report和official_evaluation完全保留。可用`--benchmark mmau`或`--benchmark mmar`单独评分，`--output-dir`可改自定义统计目录。

规则：Unicode NFKC、大小写/空白统一、Markdown标记清理后，在输出开头读取独立字母；支持`B`、`b)`、`(B)`、`[B]`、`Ｂ．`及`Answer: B`、`The correct option is B`、`答案是B`等常见前缀。不在解释正文中搜索后面的字母。后续出现其他选项或任何正文均不影响首项；首项无效也不改取后项。因此`B or A`按B、`A. Definitely not Blue.`只按A，`Because ... b ...`无法解析，`Blue`不被误读为B。

GT仅从已保存answer定位原始choices中的槽：NFKC/大小写/空白及位置匹配的标签规范化后唯一匹配，或明确的GT字母/字母加对应原文。预测正文不与GT比较，MMAR空槽不重编号；选择空槽/超范围、空输出、无法解析或GT歧义/未映射都计错、保持完整分母并记录原因。这个指标明确标为`custom_first_option_accuracy_not_official_text_score`，与原官方文本评分并列保留。

针对性7项CPU测试通过，覆盖两项各1000合成回复、首字母后正文不影响分数、全角/格式归一化、空槽/GT歧义/坏JSON及重复ID拒绝；独立进程禁止导入模型/音频依赖仍能完成评分，原输入/官方文件摘要逐值保持。验证入口：`python -m unittest discover -s tests -p test_eureka_first_option.py -v`。

## 本地验收边界（生成路线）

本地测试使用Transformers4.57.6、完整本地参考tokenizer/template、原始mel工具、真实小Qwen3/Whisper/MoE与显式夹具；不读生产权重tensor payload。生产资产只读小文件和safetensors JSON头，meta库存不分配真实大模型。

本机CPU Torch2.15与远程Torch2.11不同；本地torchaudio扩展兼容仅由验收进程适配，processor测试只缺少无关图像/视频组件，保留真实Omni模板方法/完整tokenizer。生产代码没有这些测试适配，要求现有完整processor真加载。报告明确记录这些限制；CUDA/BF16实际kernel、完整生产加载和3090显存吞吐仍待远程作业验证。

验收入口为 `tests/validate_eureka_eval.py`，报告 `audit_reports/eureka_eval_validation.json`。本地隔离依赖位于 `.eureka_test_deps/`，不进Git和同步清单。规划与源码差异详情见 `eureka_instruct/INFERENCE_EVAL_PLAN.md`。

首版CPU验收16/16、诊断版21/21，当前v2版23/23通过，均0skip；当前同步清单54项、Python3.10语法、4个Bash入口和10份原共享源码LF摘要保持检查通过。其间曾遇本地processor缺Pillow/torchvision、loguru Windows依赖与测试fixture输出目录边界问题，均在隔离依赖/明确测试fixture中处理；生产完整processor要求未放宽。首版Git子进程配置导致的保持测试错误，改用已独立对照HEAD的固定LF摘要后完整复验通过。
