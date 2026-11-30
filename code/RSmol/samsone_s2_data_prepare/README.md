# Samsone S2：CPU 配对、路径检查与训练 manifest

以远程 `data/Mizar/s2.json` 为唯一监督来源，保留所有能够可靠配对、实际存在且为非空普通文件的 AudioMCQ/AVQA 样本。按用户要求不逐文件解码，产物明确记录 `decode_status=NOT_CHECKED`。代码在 Windows 本地维护，经 GitHub 同步后在 Linux 运行；正式音频和生成的 manifest 留在远程。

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
| `--output-dir` | `data/Mizar/s2_samsone_paths_filtered_v2` |

`--mapping-json` 默认使用仓库中已有 `scripts/mizar_s1_audio_mapping_s2_hybrid.json`。

CLI 核对 S2 schema、四选项/gold/完整直接答案、唯一 ID 和原发布来源计数：总计 289,952，AudioMCQ 256,077、AVQA 33,875。AudioMCQ 各来源为 AudioCaps 49,687、Clotho 1,992、CompA-R 48,045、LP-MusicCaps-MTT 7,871、MusicCaps 637、SpeechCraft 123,529、TACOS 24,316。这是未过滤输入规模，最终 N 由远程实际审计决定。

S2 全部 AVQA 的 `filepath1/2` 是历史 chunk1/chunk2。本路线明确选择 **核实同一原录音后使用单份原录音**。后续训练按 Samsone 的 16 kHz/mono/首30秒/短音频右补零读取；本准备脚本不执行这些处理，也不复现旧 Mizar S2 的 exact20 chunk-pair。不拼接、重建或打开作者服务器的两个 chunk，也不把它们当两条独立录音。

`train.json` 的原始 S2 对象、字段、大小写、题面、完整答案、选项顺序和相对行序保持不变，包括旧 chunk 路径、旧 `audio_identity` / `formal_exact20_audio_hash`。真实文件读取由单独的 sample-key 映射完成。旧32k/exact20哈希只作血缘记录，本次不计算音频内容或波形哈希。

## 配对和过滤

1. 已有 S3 数据集存在时，先验证其 seal、文件清单和全部产物内容，再按 `sample_key` 核对 S2 的 ID/source/source_sample_key、原选项顺序、gold 位置，以及仅大小写/空白规范化后的题面和答案。只取旧配对证据，不取 S3 文本作为监督。存在但损坏的 S3 明确报错，不静默忽略。
2. AudioMCQ 优先采用与 S2 身份一致的封存 S3 路径，再采用旧实际训练 strong-direct 身份和成功 audit 路径。源录音名、SpeechCraft split、历史路径冲突都检查；历史答案差异不覆盖 S2。先前成功但现在缺失/空的文件明确排除，不悄悄换副本。
3. 未被旧数据覆盖或没有成功 audit 的 AudioMCQ，可以从 S2 明确的源引用提取原始 key，交给已有 Mizar 来源规则解析，不限制成“旧训练使用过的行才可训练”。AudioCaps 核对 CSV 的 YouTube ID/起始秒，MusicCaps 使用 `audio_mapping.s2.jsonl` 精确 key/真实文件名，SpeechCraft 保持指定 split/目录与既有 LibriTTS/LibriTTS-R 混合版本。不会全盘模糊搜索音频。
4. AVQA 按原标注整数 ID 连接，核对选项顺序、零基 gold、Sound/Both、大小写敏感 YouTube ID 和起始秒；在四个 VGG 目录内只接受唯一 WAV。缺原 ID 时，只有已验证封存 S3 的同原录音引用和另一个当前标注可靠的 anchor 才可恢复；标签矛盾、视觉题、错起始秒或重名歧义不走回退。
5. 每份唯一路径仅检查文件存在、为普通文件且字节数大于零，记录解析后的绝对路径、大小、mtime、device 和 inode。音频被多条 QA 引用时复用检查结果。同次准备进程发布前检查完整stat；已发布产物跨节点核验/复用时检查大小与纳秒mtime，device/inode仅作原挂载溯源，不作为跨节点相等条件。

**不打开音频内容，不读取文件头，不做解码、格式支持检查、重采样、转mono、裁剪、补零或波形哈希。** 不检查时长、采样率、声道、静音、NaN/Inf 或可解码性。非空但损坏的音频会保留，实际解码由后续训练读取阶段执行。输入 metadata、已有 S3 产物、代码和新 manifest 的内容摘要仍保留。

找不到、零字节或非普通文件按题记录排除原因；权限、明确的系统I/O错误、输入在检查过程中改变等情况整体失败。源 metadata 的结构/身份/计数矛盾也整体失败。

不会抽样、补抽、添加 CoT、重标选项、换答案、生成裸字母目标、截断文本或新增 train/probe 划分。记录原文含非 ASCII、原生文本规范化后的空串/选项碰撞，但不改原文；实际 tokenizer、答案 EOS/mask、可训练参数及优化器留给后续训练实现。

## 同步与执行

本地仓库根目录由用户提交、推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_data_prepare/sync_files.txt
git commit -m "Use stat-only checks for Samsone S2 manifest preparation"
git push
```

远程登录节点执行，不需要 GPU 作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/prepare_samsone_s2_data.sh --check-args
bash code/RSmol/prepare_samsone_s2_data.sh
```

wrapper 激活已有 `mellow_c8204d8`，清空 `CUDA_VISIBLE_DEVICES`。本准备流程只使用 Python 3.10+ 标准库，不导入 NumPy、SoundFile、Torch、torchaudio 或模型库，不安装依赖。`RSMOL_CONDA_BASE` / `MELLOW_CONDA_BASE` 可覆盖 Miniconda 根目录。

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
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2 \
  --progress-every 10000
```

默认 S3 目录完全不存在时可以继续用原标注/历史映射；缺 ID AVQA 不会无依据恢复。显式 `--no-s3-dataset` 可禁用旧 S3 证据。指定目录存在但不完整则拒绝。若默认已有完整 S3，直接使用常规命令即可。

先打印 stat-only 模式、输入摘要、metadata和历史索引阶段，再每1,000份唯一文件和每10,000行报告进度。不读取音频内容；耗时主要由 metadata 核验、目录索引和远程文件系统的 stat 响应决定。

## 产物与训练读取

```text
s2_samsone_paths_filtered_v2/
  train.json            保留原S2对象的JSON数组
  audio_path_map.json   sample_key -> 原路径溯源/单原录音模式/真实文件绝对路径
  resolved_paths.tsv    按原序逐题列出原chunk路径、实际原录音路径及映射模式
  selection.jsonl      源行号/原记录摘要/选择序号/配对证据
  excluded.jsonl       排除行的完整原metadata及原因
  audio_audit.jsonl    每份唯一原录音的stat、NOT_CHECKED、audio_content_read=false
  dataset_report.json  各来源保留/排除、文件大小、文本检查及未解码状态
  manifest.json        PASS、数据合同、输入及输出摘要、seal
```

只有最终 `S2_DATASET_PASS` 和有效 `manifest.json` 表示配对与文件检查完成、数据集发布成功。manifest/report/日志均标注未解码；PASS 不表示音频可解码、训练或模型推理已通过。

后续训练先核验整个产物，再同时使用 metadata 和映射：

```python
import json
from pathlib import Path
from mizar_s3_data_prepare.io_utils import iter_rows
from samsone_s2_data_prepare.prepare import verify_dataset, resolve_audio

root = Path('/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2')
verify_dataset(root)
path_map = json.loads((root / 'audio_path_map.json').read_text(encoding='utf-8'))
for row in iter_rows(root / 'train.json'):
    original_audio = resolve_audio(row, path_map)
    # row['input']/row['answer'] 是S2监督；old filepath1/2不能直接用来读文件。
```

此接口不会重新加载历史模型或要求 checkpoint 训练源码 SHA。摘要用于本次数据来源、配对证据、产物完整性和重复执行身份检查。

## 重复执行、失败和核验

同一准备命令对完整同身份产物只读核验复用：检查输入/代码身份、全部输出内容和保留音频 stat，不增补样本。`S2_DATASET_REUSED` 明确标记 `decode_status=NOT_CHECKED` 和 `audio_content_read=false`。新增/修复音频或修改映射规则时，选择新的 `--output-dir`，保留旧集合。

本版 format 为 `samsone_s2_original_recording_paths_filtered_v2`，默认新目录隔离旧解码版 `s2_samsone_filtered_v1`；旧产物不会覆盖，也不会被当作新版复用。若旧进程正在运行，需先停止旧进程，同步代码后重新执行；同步文件不会改变已启动进程的逻辑。旧 `.building-*` 目录可保留作诊断。

```bash
bash code/RSmol/prepare_samsone_s2_data.sh --verify-only
python -c 'import json; p="/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2/dataset_report.json"; d=json.load(open(p)); print(json.dumps({k:d[k] for k in ("input_rows","kept_rows","kept_by_source","excluded_rows","excluded_by_reason","unique_retained_audio","decode_status","audio_content_read","retained_text_audit")},ensure_ascii=False,indent=2))'
```

`--verify-only` 检查目标已保存的输入绑定/产物/保留音频stat，不读取音频内容。stat 无法识别保持相同文件属性的内容替换，也不能证明可解码性；新目录重跑仍仅执行本版 stat-only 检查。

CloudStor在登录节点和GPU容器可能返回不同device/inode。核验已发布音频使用存在/普通非空文件及精确bytes/mtime_ns检查；真正大小或mtime不符时列出changed_fields、expected和actual，不静默放行。原v2 seal、metadata和全部产物SHA检查保持，已发布272,824条manifest无需重建或重封；可直接使用更新代码执行--verify-only或训练入口。此调整没有增加任何解码或音频内容hash读取。

新产物在同级 `.building-*` 内构建；验证保留/排除恰好覆盖原输入、所有映射都对应通过审计的文件后，原子 no-replace 发布，包含原有 CloudStor 兼容。失败保留决策与 `failure.json`；环境/输入等早期失败打印完整诊断。已有产物不覆盖。排他锁防止并发写入；异常正常退出释放自己的锁，外部强杀遗留锁需确认没有进程持有后人工处理。

未完成的 building 目录用于诊断，不提供中途逐音频恢复；修正问题后重新运行完整准备。原始metadata、音频、旧S3/S1产物均只读。

## 本地验证

只需 Python 标准库：

```bash
python -B tests/validate_samsone_s2_data_prepare.py
```

回归使用合成 metadata/TSV 和普通非空文件，覆盖完整prepare/verify/reuse、封存S3配对证据导入、缺ID恢复/冲突拒绝、七来源规则、缺失/零字节文件过滤、系统错误、完整分母和原文保持、真实Bash参数链。专门禁止打开源音频内容及导入音频/模型依赖，并验证非空损坏内容仍保留。已有 S3 为显式合成的历史封存证据夹具，不执行旧 S3 解码流程；Bash测试中的conda/python为明确接口夹具。可选 `--reference-s2 <本地参考s2.json> --reference-s3 <本地参考s3_candidates.json>` 仅做全量参考metadata核对。

验收报告见 `audit_reports/samsone_s2_data_prepare_validation.json`；不以本地合成检查冒充远程生产音频已准备或GPU训练通过。

当前验收结果和历史解码版结果分别保存在报告中；旧版的解码测试不能作为本版的可解码性证明。本版只验收配对和 stat-only 行为，不读取远程生产音频。

stat-only首版32/32项回归通过。跨挂载修复后35/35项回归通过，无跳过，未导入音频/模型依赖；新增已发布manifest跨device/inode核验与只读复用、大小/mtime差异诊断、同次准备本地完整stat变化仍拒绝。此前完整本地参考S2的289,952条结构/计数及与S3逐条配对核对通过；本次不重复无变化的文本核对。8份Python3.10语法、入口及README五块Bash语法、21项同步清单检查通过。远程用户已回传272,824条S2_DATASET_PASS。
