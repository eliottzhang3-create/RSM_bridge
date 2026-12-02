# Samsone356M：MMAU1000／MMAR1000 原生 FP32 完整评测

新增独立 `samsone356m_eval/`，固定使用原发布 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

复用成功356M tracing的模型构造及官方360M配置/tokenizer；完整评测的数据/生成/官方评分/恢复来自此前Samsone完整eval。原tracing、134M训练/评测、其它路线代码和输出保持。

本地Windows编辑核心代码，经GitHub同步；权重、数据和输出在远程Linux。不自动安装依赖、commit/push或提交GPU。

## 模型与精度

- 原生32层SmolLM2-360M，hidden960、MLP2560、15 attention heads／5 KV heads，原RoPE100000/epsilon、embedding与head绑定，裁剪词表34111。
- 完整Whisper-tiny/pooler、384→960→960 projector、学习SEP和全部语言模型参数均strict恢复。核对完整keys/shape/支持浮点类型/finite、三个绑定别名及恢复后逐值相同。
- checkpoint文件名虽为BF16，恢复后全模型驻留和前向为**FP32**，不自动回退BF16。batch1、eval/inference_mode、无AMP/TF32、seed1234；无optimizer或训练状态。
- `model.py`与已跑通的`samsone356m_tracing/model.py`逐字节相同。自带`assets/smollm2-360m/`官方配置和完整tokenizer，来源/摘要在upstream_assets.json，不需360M基础权重。核对完整BPE/normalizer/pre-tokenizer/49152词表/特殊ID及34111映射，拒绝同shape却不同激活/RoPE/attention/cache的配置。
- 继续使用已有`mellow_c8204d8`和原容器。Whisper配置默认随stage1提供，音频明确使用SoundFile/torchaudio，不需要TorchCodec/FFmpeg。

成功tracing使用BF16、候选字母likelihood与筛选。此次遵循之前完整eval的FP32生成协议，全量1000题均评测；不复用tracing筛选子集或分数。

## 保持完整评测协议可比

新协议仅将原`samsone_eval.arguments.protocol('float32')`的model字段改为Samsone356M，其余设置相同：

- SoundFile/libsndfile FP32解码→torchaudio逐声道16k→原生mono→首30秒或右补零480000→Whisper特征。50audio＋两个学习SEP。
- 原问题、原序选项经原生lowercase/ASCII/空白/重复符号处理，精确追加` answer: `；题面不加EOT，无固定prompt256/PAD17，真实动态prefix/mask。
- 原公开Samsone356M→AudioLM→HuggingFaceLM→HF generate，greedy、单beam、原生32层KV cache、最多100个新tokens、首EOS0停止，原decode/skip_special_tokens/strip。
- 原始生成文本直接交原官方evaluation.py；不抽取字母、不换成选项正文、不额外清洗。空回答计完整1000分母；异常停止后续跑，不跳题或补抽。
- MMAU按原parquet物理1000行/官方ID/原选项序，ID.wav优先否则原编码bytes；MMAR按metadata原1000题序，空槽和原编号保留。GT只作metadata，不送入生成prompt。
- 官方scorer成功且报告准确率的完整1000分母才PASS，保留官方总分、分项和stdout/stderr。直接复用`samsone_eval.data/scoring/storage`。

仅增加32层只读观察和原生缓存检查，无模型结构修改。每次生成forward核对完整32层轨迹、FP32 logits/32等长KV、有限数值，每题正常只编码一次音频。

正式首题在真实音频prefix做prefill＋两步增量，对照同权重原生LlamaModel完整无cache重算，logits atol/rtol1e-4且argmax相同才继续；探针EOS后续写仅检查缓存，不改变正式首EOS停止。首题再比较有／无观察公开调用的token IDs、文本、prompt IDs和prefix一致。失败即停止，不自动改精度或解码设置。

## 原始134M结果的输入对照

提交前和GPU节点读取原成功评测根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32/
```

mmau/和mmar/各需run_config.json、input_catalog.json、evaluation_report.json。检查原PASS/1000、原FP32协议、metadata/scorer SHA、逐题ID/顺序/问题/选项/prompt/音频内容SHA；允许挂载别名不同而内容相同。

此为跨模型比较，明确允许模型/checkpoint/配置不同，不要求356M checkpoint等于134M，也不比较模型相关prefix数值。原checkpoint SHA只溯源记录；356M自己的checkpoint和配置仍独立strict检查并绑定输出身份。缺失或输入差异明确报错，不跳过或修改旧结果。原结果另存时用`--reference-root /absolute/original/float32`。

## 同步和提交

本地仓库根由用户检查后执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M FP32 MMAU and MMAR evaluation"
git push
```

远程仓库根，分别提交两项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_eval_3090.sh mmar
```

也可一次提交两项：

```bash
bash code/RSmol/run_samsone356m_eval_3090.sh all
```

每项独立`pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，容器`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境`mellow_c8204d8`。all模式CPU完整模型预检一次，再逐benchmark核对完整输入和原结果，分别提交；单项失败不阻断另一项。单项命令各自预检。

```bash
# 不读模型/数据、不导入Torch、不提交
bash code/RSmol/run_samsone356m_eval_3090.sh all --check-args
# 实际CPU完整checkpoint和输入/原结果核对，不申请GPU
bash code/RSmol/run_samsone356m_eval_3090.sh all --preflight-only
```

支持`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`及单项数据/scorer/output-dir覆盖。覆盖360M配置/tokenizer仍须完整合同一致。输出不能与参考结果或checkpoint目录重叠。

## 输出和恢复

默认目录：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32/mmau/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_eval_fp32_v1/float32/mmar/
```

各项保留run_config.json、input_catalog.json、raw_generations.jsonl、progress.jsonl、官方schema预测、official_evaluation.txt和evaluation_report.json。首题raw含native_repeat_parity和cache_reference。提交报告和队列日志在`code/RSmol/log/samsone356m_eval/`。

重复相同命令可续跑，仅补缺失题；完成1000题后只重评分。逐题fsync、进程锁、partial尾先备份、完整坏行/进度/身份冲突拒绝保持；加载或claim前失败写输出旁`*.failure-*.json`，不覆盖其它拥有者。最终以两份报告PASS和官方完整1000分母为准；READY_FOR_GPU/SUBMITTED仅表示预检/提交。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验收覆盖真实FP32小32层Llama eager/SDPA、多prefix长度/六步KV对完整重算、原生公开EOS/100token/无EOT/观察一致与hooks清理、Parameter和物理编号保持；真实960宽15:5 GQA/projector短前向、官方32×960/MLP2560配置meta库存、完整tokenizer和BPE变化拒绝、真实完整32层BF16 checkpoint序列化到FP32逐值strict恢复及损坏拒绝；两项合成1000题实际原官方scorer、原序/空槽/空答分母/13+987恢复/输入差异拒绝；真实Bash入口和失败隔离。回归原stage1和完整eval。

小encoder/features/model tokenizer、合成cohort和模型准入是明确夹具，meta库存没有分配完整生产权重；真实音频前端/完整官方tokenizer另有覆盖。CPU通过不代表远程生产checkpoint/FP32 CUDA/3090显存吞吐或分数已验证。报告`audit_reports/samsone356m_eval_validation.json`。parent_sources.json核对原tracing与134M代码LF摘要保持，不作为生产加载门槛。

本次完整本地CPU验收 **43/43通过，0 skip**：356M新适配14项＋原stage1/full eval29项，用时约134秒。首轮仅一个提交编排测试未设置comparison模拟返回值，导致MagicMock无法JSON序列化；补齐测试返回值后完整复验通过，生产代码未为该失败修改，历史保留。

交付检查通过：10份Python3.10语法、两个Bash入口/README三块Bash命令、117项同步文件存在且Git未忽略、新进程两项预览无Torch导入；69份原始tracing/134M运行文件LF摘要保持，356M构造文件和360M配置/tokenizer与已跑通tracing逐字节相同。沙箱拒读已有SoundFile及Bash信号管道后获准沙箱外离线验收，无安装依赖或联网。
