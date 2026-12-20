# MMAU-Pro 纯 MCQ 清单准备（CPU-only）

本工具只准备两份 Stage2 checkpoint 将来共用的输入清单。本地 Windows 修改代码，经用户 GitHub 同步后，在远程 Linux 的 `mellow_c8204d8` 环境读取现有数据。此阶段不读取 checkpoint，不运行模型生成或评分。

## 固定筛选口径

沿用 [MMAU-Pro 官方代码](https://github.com/sonalkum/MMAUPro/blob/main/evaluate_mmau_pro_comprehensive.py) 对 MCQ 的划分：

```python
category not in ["open", "instruction following"]
choices is not None
len(choices) > 1
```

保留原 Parquet 物理顺序，记录连续的 `row_index` 和原始 `source_row_index`；保留完整原始记录、ID、类别、问题、答案、每个选项槽（含空字符串和重复选项）及有序多音频路径。不会依据 GT 是否能唯一映射、模型输出或音频是否容易处理而缩小分母。入选行元数据非法、缺音频、音频为空或与 ZIP 中大小不符时整体失败，保留诊断，不发布最终清单。

清单中的 `model_input` 只有 `prompt` 和有序 `audio_paths`。prompt 沿现有 MMAU/MMAR reader 的拼法：`question.strip()` 后接按原槽生成的 `a) ... b) ...`；原始题选仍单独保留。当前不做 tokenizer、lowercase/ASCII 转换或音频拼接、裁剪、重采样，多音频如何进入模型留到生成阶段落实。

将来的评分口径是用户选择的 MMAU/MMAR `string_match` 迁移版本。[官方 MMAU-Pro MCQ 使用 NV-Embed-v2 相似度评分](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro)，因此未来结果应标为 **MMAU-Pro MCQ / transferred text-match**，不能称为官方 MMAU-Pro 总分。本轮尚未实现该评分器。

## 本地同步

在本地仓库根审阅本次精确文件列表后自行执行：

```powershell
Get-Content code/RSmol/mmau_pro_mcq_prepare/sync_files.txt
git add --pathspec-from-file=code/RSmol/mmau_pro_mcq_prepare/sync_files.txt
git diff --cached --stat
git commit -m "Add CPU-only MMAU-Pro MCQ manifest preparation"
git push
```

同步列表只含本工具、测试、验证报告和 RM，不包含数据、权重或其他历史删除。`io_utils.py` 是独立复制的标准库 I/O 帮助文件，无旧模型依赖树。`parent_sources.json` 记录本地修改前 17 份旧 evaluator/I/O 文件的原字节 SHA256，仅用于本地来源保护，不是远程运行依赖。

## 远程解压与执行

下面都是远程 Linux 命令。从仓库根执行；无需 GPU、vc 作业或 NV-Embed/Qwen 权重。运行时仅需现有 Python 3.10+ 和 PyArrow，不需要 datasets/pandas/Torch。程序不会自动安装依赖。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8

DATA_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAUpro

# 保留 ZIP 内原始目录结构；-n 不覆盖已经存在的文件。
unzip -n "$DATA_DIR/data.zip" -d "$DATA_DIR"

# 可先预览：不访问数据、不导入 PyArrow/模型、不创建输出。
python -B -u code/RSmol/prepare_mmau_pro_mcq_manifest.py prepare \
  --dataset-dir "$DATA_DIR" --check-args

# 正式生成：检查原 metadata 和入选音频，再原子发布完整清单。
CUDA_VISIBLE_DEVICES='' python -B -u code/RSmol/prepare_mmau_pro_mcq_manifest.py prepare \
  --dataset-dir "$DATA_DIR"

# 独立复核：重读源 Parquet，重算筛选/题序/prompt/音频文件大小与清单摘要。
CUDA_VISIBLE_DEVICES='' python -B -u code/RSmol/prepare_mmau_pro_mcq_manifest.py verify \
  --dataset-dir "$DATA_DIR"

cat "$DATA_DIR/manifests/mcq_textmatch_v1/prepare_report.json"
```

默认源 `test.parquet`，音频根 `DATA_DIR`，输出 `DATA_DIR/manifests/mcq_textmatch_v1`。例如原路径为 `data/abc.wav`，解压后必须是 `$DATA_DIR/data/abc.wav`，不要扁平化文件名，也不要额外套一层 `data`。如果此前已解压且文件不完整，`unzip -n` 会跳过它；工具将报告对应路径/大小错误，应先修复该文件再重跑 prepare。

CLI 自动使用存在的 `$DATA_DIR/data.zip`；也可在 prepare/verify 两条命令中同时指定 `--audio-zip /absolute/path/data.zip`。只有 ZIP 中央目录被读取，不解压成员，不扫描整包内容 SHA。工具将入选音频完整相对路径及大小与 ZIP 比对并记录 ZIP CRC 元数据，**不重新计算已解压音频的 CRC 或内容 SHA，不保证同大小文件的内容相同，也不保证音频可解码**。解压命令本身会进行 unzip 的解压/CRC 检查。没有默认 ZIP 时允许仅文件存在/类型/非空/大小检查，该模式写入清单；使用 ZIP 生成的清单在 verify 时仍需提供同一 ZIP 身份。

可覆盖 `--parquet`、`--audio-root`、`--output-dir`。`--audio-root` 必须是包含原 `data/...` 路径的根。清单语义不绑定绝对挂载路径，相同内容可以换挂载根验证；原始 Parquet 和所选 ZIP 身份必须保持。输出清单绑定工具代码身份，生成后应保留同版本代码。

## 输出与验收

| 文件 | 用途 |
| --- | --- |
| `manifest.jsonl` | 纯 MCQ 输入、原始记录、源索引和逐条摘要；GT/转写不在 `model_input` 中 |
| `excluded.jsonl` | 所有排除行的源索引、ID、类别、原因和原记录摘要 |
| `audio_inventory.jsonl` | 按完整相对路径去重、按首次引用排序的音频文件及大小；逐题多音频不去重 |
| `errors.jsonl` | 成功时为空；失败时暂存目录中保留诊断 |
| `manifest.json` | 权威封存：筛选策略、代码/源/输出 SHA256、ZIP 信息、统计和 seal |
| `prepare_report.json` | 便于回传的统计、seal、耗时和信息性绝对路径 |

实际 MCQ 数量以远程 `prepare_report.json` 的 `statistics.selected_rows` 为准，不硬编码配额。成功时 `selected_rows + excluded_rows == source_rows`，`invalid_rows == 0`；prepare 末行为 `MCQ_MANIFEST_READY`，verify 末行为 `MCQ_MANIFEST_VERIFIED`。请回传报告和 verify 末行，再开展两模型生成/评分。

输出先在同级 `.mcq_textmatch_v1.building-*` 暂存，完整检查后才发布，已有目录不覆盖。完成后重复 prepare 会验证并只读复用。失败退出码为 2，暂存目录及 `failure_report.json` 保留；修复源文件后可以重新 prepare，旧诊断不会被覆盖。存在锁 `manifests/.mcq_textmatch_v1.lock` 时拒绝并发，不自动接管残留锁；先确认旧进程已经结束再处理锁。不要把 `.building-*` 当作可评测清单。

音频内容不被修改、解码或哈希；不加载模型、scorer、tokenizer，不创建 GPU 作业。当前未在本地生成真实生产清单，本地没有远程数据。

## 本地 CPU 验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B validate_mmau_pro_mcq_prepare.py
```

验证使用真实 PyArrow Parquet、临时 WAV/ZIP 文件和真实 CLI，包含 5305 行合成混合题型、多音频/重复空槽、缺文件与非空部分文件拒绝、源/清单变更拒绝、完成复用和挂载根迁移。验证报告明确区分合成流程与远程生产数据；不宣称实际生产题数、音频有效性、模型输出或准确率已验证。
