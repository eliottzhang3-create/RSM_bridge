# Samsone S2：CPU 审计、过滤与训练 manifest

以远程 `data/Mizar/s2.json` 为唯一监督来源，保留所有能够可靠配对、实际存在、完整可解码且通过 Samsone CPU 波形输入检查的 AudioMCQ/AVQA 样本。代码在 Windows 本地维护，经 GitHub 同步后在 Linux 运行；正式音频和生成的 manifest 留在远程。

本阶段不训练、不加载 checkpoint/Whisper/LM、不计算音频特征、不申请 GPU、不运行 `vc submit`、不安装或升级依赖。

## 输入和录音语义

默认根目录 `/hpc_stor03/sjtu_home/jinwei.zhang`：

| 参数 | 相对根目录的默认值 |
| --- | --- |
| `--source` | `data/Mizar/s2.json` |
| `--historical-manifest` | `data/Mizar/s1_stage1_hybrid_filtered.json` |
| `--historical-audit` | `outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv` |
| `--avqa-metadata` | `data/AVQA/train_r1aqa_line.json` |
| `--avqa-root` | `data/AVQA`，包含四个 `VGG*` 目录 |
| `--s3-dataset` | `data/Mizar/s3_full_filtered_v1` |
| `--output-dir` | `data/Mizar/s2_samsone_filtered_v1` |

`--mapping-json` 默认使用仓库中已有 `scripts/mizar_s1_audio_mapping_s2_hybrid.json`。

CLI 核对 S2 schema、四选项/gold/完整直接答案、唯一 ID 和原发布来源计数：总计 289,952，AudioMCQ 256,077、AVQA 33,875。AudioMCQ 各来源为 AudioCaps 49,687、Clotho 1,992、CompA-R 48,045、LP-MusicCaps-MTT 7,871、MusicCaps 637、SpeechCraft 123,529、TACOS 24,316。这是未过滤输入规模，最终 N 由远程实际审计决定。

S2 全部 AVQA 的 `filepath1/2` 是历史 chunk1/chunk2。本路线明确选择 **核实同一原录音后使用单份原录音**，并执行 Samsone 的 16 kHz/首30秒/短音频右补零；不是旧 Mizar S2 的 exact20 chunk-pair 复现。不拼接、重建或打开作者服务器的两个 chunk，也不把它们当两条独立录音。

`train.json` 的原始 S2 对象、字段、大小写、题面、完整答案、选项顺序和相对行序保持不变，包括旧 chunk 路径、旧 `audio_identity` / `formal_exact20_audio_hash`。真实文件读取由单独的 sample-key 映射完成。旧32k/exact20哈希只作血缘记录，不能与本次 native hash 或16k/30s hash比较。

## 配对和过滤

1. 已有 S3 数据集存在时，先验证其 seal、文件清单和全部产物内容，再按 `sample_key` 核对 S2 的 ID/source/source_sample_key、原选项顺序、gold 位置，以及仅大小写/空白规范化后的题面和答案。只取旧配对证据，不取 S3 文本作为监督。存在但损坏的 S3 明确报错，不静默忽略。
2. AudioMCQ 优先采用与 S2 身份一致的封存 S3 路径，再采用旧实际训练 strong-direct 身份和成功 audit 路径。源录音名、SpeechCraft split、历史路径冲突都检查；历史答案差异不覆盖 S2。先前成功但现在缺失/空的文件明确排除，不悄悄换副本。
3. 未被旧数据覆盖或没有成功 audit 的 AudioMCQ，可以从 S2 明确的源引用提取原始 key，交给已有 Mizar 来源规则解析，不限制成“旧训练使用过的行才可训练”。AudioCaps 核对 CSV 的 YouTube ID/起始秒，MusicCaps 使用 `audio_mapping.s2.jsonl` 精确 key/真实文件名，SpeechCraft 保持指定 split/目录与既有 LibriTTS/LibriTTS-R 混合版本。不会全盘模糊搜索音频。
4. AVQA 按原标注整数 ID 连接，核对选项顺序、零基 gold、Sound/Both、大小写敏感 YouTube ID 和起始秒；在四个 VGG 目录内只接受唯一 WAV。缺原 ID 时，只有已验证封存 S3 的同原录音引用和另一个当前标注可靠的 anchor 才可恢复；标签矛盾、视觉题、错起始秒或重名歧义不走回退。
5. 每份唯一文件先用 SoundFile 分块完整解码，检查空音频、实际帧数、NaN/Inf，记录原生采样率/声道/时长/峰值/RMS/静音/波形哈希。再实际调用既有 `samsone_stage1.audio.load_audio` 和原生 `ToMono` / `CropOrPad(480000)`，核验 CPU FP32 `[1,480000]`、validity mask 和两份16k输入指纹。音频被多条 QA 引用时复用此审计结果，不按 QA 重复处理。

完整解码审计使用分块读取；第二次 native input 检查沿用现有入口，会将一份完整录音读入 RAM 后重采样，不同时驻留整个音频库。会读取每份成功文件两遍，不写入预处理音频。超30秒取开头，短音频右补零，顺序是各声道重采样后转mono；不套 Mizar 32k/中心20秒，也不依赖 TorchCodec/FFmpeg。

坏/空/非有限/不可解码音频按题记录排除原因；短音频、全零音频、MP3 header与实际帧数差异只审计，不凭这些条件删除。权限、明确的系统I/O错误、缺少依赖/必需格式支持、输入在审计过程中改变等情况整体失败，避免伪装成大量坏样本。源 metadata 的结构/身份/计数矛盾也整体失败。

不会抽样、补抽、添加 CoT、重标选项、换答案、生成裸字母目标、截断文本或新增 train/probe 划分。记录原文含非 ASCII、原生文本规范化后的空串/选项碰撞，但不改原文；实际 tokenizer、答案 EOS/mask、可训练参数及优化器留给后续训练实现。

## 同步与执行

本地仓库根目录由用户提交、推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_data_prepare/sync_files.txt
git commit -m "Add CPU Samsone S2 audio audit and filtered manifest preparation"
git push
```

远程登录节点执行，不需要 GPU 作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/prepare_samsone_s2_data.sh --check-args
bash code/RSmol/prepare_samsone_s2_data.sh
```

wrapper 激活已有 `mellow_c8204d8`，清空 `CUDA_VISIBLE_DEVICES`，依赖 NumPy、SoundFile/libsndfile、Torch 和 torchaudio 的实际导入与 tensor resampling。不会按上游最低版本声明拒绝现有环境，也不自动安装依赖。`RSMOL_CONDA_BASE` / `MELLOW_CONDA_BASE` 可覆盖 Miniconda 根目录。

需要保留完整日志时：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
set -o pipefail
bash code/RSmol/prepare_samsone_s2_data.sh 2>&1 | tee /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_prepare.log
```

按实际位置覆盖输入/新输出目录：

```bash
bash code/RSmol/prepare_samsone_s2_data.sh \
  --source /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2.json \
  --s3-dataset /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s3_full_filtered_v1 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_filtered_v1 \
  --progress-every 10000
```

默认 S3 目录完全不存在时可以继续用原标注/历史映射；缺 ID AVQA 不会无依据恢复。显式 `--no-s3-dataset` 可禁用旧 S3 证据。指定目录存在但不完整则拒绝。若默认已有完整 S3，直接使用常规命令即可。

先打印依赖检查、输入摘要、metadata和历史索引阶段，再每200份唯一音频和每10,000行报告进度。全文件解码和现有CPU重采样会读取全部被映射的音频，耗时以远程I/O和录音长度为准。

## 产物与训练读取

```text
s2_samsone_filtered_v1/
  train.json            保留原S2对象的JSON数组
  audio_path_map.json   sample_key -> 原路径溯源/单原录音模式/真实文件绝对路径
  resolved_paths.tsv    按原序逐题列出原chunk路径、实际原录音路径及映射模式
  selection.jsonl      源行号/原记录摘要/选择序号/配对证据
  excluded.jsonl       排除行的完整原metadata及原因
  audio_audit.jsonl    每份唯一原录音的完整解码及Samsone波形输入检查
  dataset_report.json  各来源保留/排除、音频和文本审计统计
  manifest.json        PASS、数据合同、输入及输出摘要、seal
```

只有最终 `S2_DATASET_PASS` 和有效 `manifest.json` 表示数据集发布成功。成功不表示训练或模型推理已通过。

后续训练先核验整个产物，再同时使用 metadata 和映射：

```python
import json
from pathlib import Path
from mizar_s3_data_prepare.io_utils import iter_rows
from samsone_s2_data_prepare.prepare import verify_dataset, resolve_audio

root = Path('/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_filtered_v1')
verify_dataset(root)
path_map = json.loads((root / 'audio_path_map.json').read_text(encoding='utf-8'))
for row in iter_rows(root / 'train.json'):
    original_audio = resolve_audio(row, path_map)
    # row['input']/row['answer'] 是S2监督；old filepath1/2不能直接用来读文件。
```

此接口不会重新加载历史模型或要求 checkpoint 训练源码 SHA。摘要用于本次数据来源、配对证据、产物完整性和重复执行身份检查。

## 重复执行、失败和核验

同一准备命令对完整同身份产物只读核验复用：检查输入/代码身份、全部输出内容和保留音频 stat，不重新解码、不增补样本。`S2_DATASET_REUSED` 明确标记 `audio_redecoded=false`。新增/修复音频、需要重新解码或修改映射规则时，选择新的 `--output-dir`，保留旧集合。

```bash
bash code/RSmol/prepare_samsone_s2_data.sh --verify-only
python -c 'import json; p="/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_filtered_v1/dataset_report.json"; d=json.load(open(p)); print(json.dumps({k:d[k] for k in ("input_rows","kept_rows","kept_by_source","excluded_rows","excluded_by_reason","unique_retained_audio","retained_text_audit")},ensure_ascii=False,indent=2))'
```

`--verify-only` 检查目标已保存的输入绑定/产物/保留音频stat，不重新解码、不构造 Torch 模型。音频stat检查不证明文件在相同size/mtime下从未被替换；需要重新检查内容时用新目录完整审计。

新产物在同级 `.building-*` 内构建；验证保留/排除恰好覆盖原输入、所有映射都对应通过审计的文件后，原子 no-replace 发布，包含原有 CloudStor 兼容。失败保留决策与 `failure.json`；环境/输入等早期失败打印完整诊断。已有产物不覆盖。排他锁防止并发写入；异常正常退出释放自己的锁，外部强杀遗留锁需确认没有进程持有后人工处理。

未完成的 building 目录用于诊断，不提供中途逐音频恢复；修正问题后重新运行完整准备。原始metadata、音频、旧S3/S1产物均只读。

## 本地验证

普通兼容环境：

```bash
python -B tests/validate_samsone_s2_data_prepare.py
```

本地已有Torch2.15/Torchaudio2.9 CPU依赖组合的专用验收命令：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_data_prepare.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --test-only-audio-extension-adapter
```

显式 adapter 仅用于本地测试进程绕过未调用的 torchaudio native extension ABI 差异；实际 SoundFile、Torch 重采样、原生 mono/crop 均执行。生产入口没有此适配。

回归使用真实合成 WAV/FLAC/MP3 与 metadata/TSV，覆盖真实完整prepare/verify/reuse、封存S3复用、缺ID恢复/冲突拒绝、旧映射和来源规则、坏音频/系统错误、完整分母和原文保持、真实Bash参数链。Bash测试中的conda/python为明确接口夹具。可选 `--reference-s2 <本地参考s2.json> --reference-s3 <本地参考s3_candidates.json>` 仅做全量参考metadata核对。

验收报告见 `audit_reports/samsone_s2_data_prepare_validation.json`；不以本地合成检查冒充远程生产音频已准备或GPU训练通过。

本次最终50/50项CPU回归通过，无跳过（新路线31项、原S3回归19项）。本地完整S2参考289,952条结构/来源计数检查通过，并逐条核对与S3的身份、选项顺序、gold位置及规范化文本；60条含非ASCII，未发现规范化空串或选项碰撞。这不包含远程真实音频检查。8份Python3.10语法、入口和README五块Bash命令语法、25项同步清单存在性/Git未忽略检查通过。
