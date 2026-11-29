# Samsone-134M 第一阶段：现有环境检查与小规模原生推理

本目录只准备环境检查、完整模型严格加载、MMAU/MMAR 原序前5题真实推理。
不训练、不执行1000题正式评测、不计算小样本准确率、不自动安装或升级依赖。
默认沿用 Mizar 的 `mellow_c8204d8`，默认 **FP32**；保留显式 BF16 诊断选项，不自动降精度。
本地 Windows 改代码，经 GitHub 同步；权重、数据和 CUDA 执行在远程 Linux。

## 模型与推理

固定默认 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt
```

完整 `state_dict` 必须具有 `audio_lm.` 前缀。按原生架构构造后严格覆盖全部参数：
Whisper-tiny encoder、projector、SmolLM2、学习到的 SEP；检查 keys/shape/dtype/finite、
embedding/head 别名值及绑定，并在 CPU FP32 目的模型中逐tensor核对加载值。
BF16 发布参数转 FP32 不恢复其保存时已舍入的精度。没有 optimizer/scheduler/训练游标恢复。

原生数值模块位于 `vendor/samsone`，`upstream_manifest.json` 登记复制来源及摘要。
按用户要求，`inference/models.py` 仅替换音频解码导入与读取调用；原文件、适配后摘要和两处精确替换均登记。
只精简包的 `__init__.py` 导出，避免推理导入无关 Lightning/训练/评测依赖。
离线路径构造和只读观察放在 vendor 外。不存在 checkpoint 训练源码 SHA 的准入门槛。

推理保留：

- 显式 SoundFile/libsndfile 解码float32，各声道先经 `torchaudio.functional.resample` 到16k，
  再进入原 `ToMono`、开头30秒/短右补零480000点；不调用旧 Mizar fixed20。
- 原 Whisper feature extractor、50个音频token、非线性projector、音频前后学习到的SEP。
- 30个独立LM层、34111词映射；输入原ID转裁剪ID，生成ID再映射回原tokenizer。
- 原题与原序全部选项拼接后，原生小写/ASCII清理并追加精确 ` answer: `。
- 不附加问题EOS、不固定prompt256、不使用prefix383或首logit382。
- 原 Hugging Face `generate`、greedy/单beam/最多100新token、原生KV cache、EOS停。
- 原 `skip_special_tokens=True` 和公开接口 `.strip()`；同时保存strip前文本、含特殊token文本和两套ID。

每题生成期间检查30层执行顺序及最后位置logits有限；记录实际prefix/mask、音频波形/特征指纹。
每个任务第一题额外重复一次原生公开推理，与观察调用比较prefix、prompt IDs、生成IDs和文本。
每任务5题、实际最多6次完整生成。审计包含同步/指纹拷贝，耗时不能当作正式吞吐benchmark。
标准答案只保存在输出元数据，不参与自由生成。
此处明确固定SoundFile后端，不导入TorchCodec、不需要FFmpeg，也不自动切换其它解码后端。
重采样使用torchaudio的 `sinc_interp_hann` / lowpass_filter_width=6 / rolloff=0.99；
与官方FFmpeg路径不承诺波形逐样本或生成逐token一致。协议、环境、模型审计和逐题结果均记录实际后端，
后端变更参与输出身份检查，避免混用已有不同后端的结果。原生重复对照指同一已配置后端下的公开调用对照。

## 1. 同步代码

本地仓库根目录可按清单暂存；commit/push 由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_stage1/sync_files.txt
git commit -m "Add Samsone stage-one FP32 inference probes"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
```

## 2. 先检查原 Mizar 环境

2026-11-29入口修正：公开命令 `env` 显式映射到 `environment.py`；此前错误地调用不存在的 `samsone_stage1.env`。原命令保持不变，此类报错发生在依赖检查之前。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/samsone_stage1/run.sh env \
  --report /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_stage1_fp32_v1/environment_report.json
```

该命令不申请GPU、不读生产checkpoint，实际导入 NumPy/Torch/Transformers/torchaudio/SoundFile，
再用实际SoundFile解码和torchaudio重采样一段临时PCM WAV，核对双声道8k→16k及输出形状/精度。
报告同时记录libsndfile版本；已安装但不可导入的TorchCodec不会影响本路径。
只依据功能检查结果判断兼容性，不因现有 Python3.10、Transformers4.54.1 低于官方声明而直接拒绝。
`ENVIRONMENT_READY` 只表示这些CPU检查通过；不表示CUDA推理通过。

报告保留逐项version、import/native异常和traceback。若失败，先根据报告调整实际缺失/ABI不匹配的部分再重跑；
不要直接整体安装官方训练依赖。SoundFile是明确选定的唯一解码后端，不会自动修改环境。
官方锁定参考版本仅供排查：Python3.12、Torch/torchaudio2.9.1、TorchCodec0.9.1、Transformers4.57.4。

## 3. 离线构造配置

默认文本目录是已有 `/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2`，需要原始config/tokenizer。
不使用Mizar的final文本权重；构造的初值会被完整Samsone权重覆盖。
2026-11-29修正：原 `upstream_manifest.json` 的参考词表摘要填错，导致未修改的官方tokenizer也被拒绝。
现已用官方 `HuggingFaceTB/SmolLM2-135M` 与Samsone Android的完整49152词/ID逐项核对并修正；
继续核验词表、特殊ID和原生34111词裁剪映射，失败报告附实际路径/大小/摘要/特殊ID。
遇到旧版 `tokenizer vocabulary/IDs differ`，先同步本修正后重跑CPU预检，无需因此重装环境或下载模型权重。
Whisper的两个官方配置文件现随代码交付，默认读取本包 `assets/whisper-tiny/`：
`config.json` 和 `preprocessor_config.json` 共约187KB，保留官方原始字节，包括mel滤波器表。
来源为 `openai/whisper-tiny` revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`，
来源URL和摘要记在manifest的 `whisper_configuration_assets`，没有新增模型权重。

同步时包含新增的两个JSON即可；**常规命令省略 `--whisper-dir`**，不依赖服务器联网或已有HF缓存。
若继续显式传入旧的 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/whisper-tiny-config`，
该目录仍必须存在且含两个JSON；缺失会直接报明缺少哪些文件，不自动替换自定义路径。
已有完整配置目录或已缓存HF ID仍支持覆盖，例如 `--whisper-dir openai/whisper-tiny`。
所有实际检查/推理入口强制离线，不下载配置或基础Whisper权重；全部音频编码参数由完整Samsone checkpoint提供。
非默认文本目录用 `--text-model-dir` 指定。

## 4. CPU预检，再提交小规模真实推理

CPU严格加载一次完整模型并检查两项任务前5题的来源；失败不调用vc：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/run_samsone_stage1_4090.sh all --preflight-only
```

预检通过后正式提交本阶段两项小规模作业：

```bash
bash code/RSmol/run_samsone_stage1_4090.sh all
```

每任务 `pdgpu-4090 / 1GPU / 8CPU / 32G / 1node`，沿用原镜像和 `mellow_c8204d8`。
两项独立日志/输出；单项提交失败继续另一项，并整体返回非零。
`READY_FOR_GPU` 和 `SUBMITTED` 均不是推理PASS。

纯参数预览不读取任何生产资产，也不提交：

```bash
bash code/RSmol/run_samsone_stage1_4090.sh all --check-args
```

单任务或路径覆盖：

```bash
bash code/RSmol/run_samsone_stage1_4090.sh mmar --samples 5
```

MMAU按parquet物理顺序前5题，与原metadata按ID/选项连接；优先原ID WAV，缺失才使用原parquet编码音频bytes。
MMAR按原metadata顺序前5题，空选项槽与所有选项顺序保持。不筛选、不排序、不补抽；坏输入直接失败。
`--samples` 只允许1..20；本阶段不接受1000题全评。
显式 `--dtype bfloat16` 仅用于人工诊断，会使用另一输出目录；FP32失败不自动切BF16。

## 输出和状态

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_stage1_fp32_v1/float32/{mmau,mmar}/
```

- `run_config.json`：checkpoint实际内容、配置、输入、代码及协议身份；只用于同目录续跑配对。
- `samples.jsonl`：逐题原题/GT、音频来源、实际输入指纹、生成IDs/文本/停止原因和原生重复对照。
- `inference_report.json`：最终执行状态及环境/模型审计。
- `code/RSmol/log/samsone_stage1/`：提交报告与每任务GPU日志。

同身份重提只补未完成题；完整坏行、未完成末行或身份冲突均保留并拒绝，不自动修补。
准入失败在任务目录旁写独立的 `*.failure-*.json`，不覆盖旧结果。
`INFERENCE_ONLY_PASS` 表示小样本执行与对照检查通过，**不表示答案正确，也不是1000题评测PASS**。
空回答、截到100token等实际现象保存在报告，需阅读回答判断质量。
后续1000题官方评分、MMAU辅助字母分数及训练改造属于下一阶段，本入口不自动启动。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_stage1.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
git diff --check
```

测试使用真实CPU小Llama/原生AudioLM/projector、BF16 checkpoint保存重载、原生裁剪和Whisper特征；
微型encoder/tokenizer/部分音频特征为明确模型夹具；真实SoundFile解码、torchaudio重采样参与公开生成回归。
另在禁止导入TorchCodec的情况下，验证真实PCM WAV/编码FLAC、立体声8k→16k后转mono、原生首30秒裁剪/短补零、
官方Whisper真实特征逐值对照、16k输入不重采样和坏音频拒绝。
随包官方Whisper配置另外验证真实原生encoder构造及真实音频特征逐值相等；检查期间禁止网络下载和基础权重加载。
完整词表回归另读取manifest中本地官方源码目录的 `android/app/src/main/assets/tokenizer.json`，
实际加载全部49152词并核对原生34111词映射；该本地验收要求此源码文件存在。
本地没有生产Samsone checkpoint或CUDA验证，不以本地测试冒充远程PASS；当前路径不需要TorchCodec/FFmpeg。
已有本地Torch2.15/torchaudio2.9的未用native扩展适配仅在validator进程中使用，生产环境不做此适配。

参考：[Samsone仓库](https://github.com/SamsungLabs/samsone)、[论文](https://arxiv.org/pdf/2609.21666)、
[Whisper配置](https://huggingface.co/openai/whisper-tiny/raw/main/config.json)、
[Whisper特征配置](https://huggingface.co/openai/whisper-tiny/raw/main/preprocessor_config.json)。
