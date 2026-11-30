# 全部历史 AudioMCQ＋已过滤 Stage 2：CPU manifest 准备

本地 Windows 维护代码，经 GitHub 同步至远程 Linux；全部生产 metadata、音频和 tokenizer 留在远程。此工具只准备新数据，不申请 GPU、不加载模型权重、不创建 optimizer、不安装依赖，不修改现有训练/评测代码或原数据。

默认输入：

- S1：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1_stage1_hybrid_filtered.json`。核对完整1,477,492行的七来源计数，提取全部720,524条AudioMCQ，排除756,968条ReasonAQA；strong/weak、直接答案/CoT和其它已有视图原样保留。
- S1历史映射：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv`。按原始`audio_path`精确查询唯一成功记录；不重新搜索文件或从原始未过滤S1补回样本。
- S2：`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`。只读核验现有seal和全部产物，使用已封存的原录音映射；AVQA继续使用核实后的单原录音，历史chunk路径只溯源。
- Tokenizer：`/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2/tokenizer.json`和仓库内原Samsone prune map/词表合同。不读该目录的模型权重。

## 合并、重复和冲突规则

先保留S2全部行及原序，然后追加S1未覆盖的AudioMCQ视图。每行保留原始`input`/`answer`及完整`original_metadata`，以`s2:<原sample_key>`或`s1:audiomcq:<原行号>`提供独立身份；来源stage、原行号及原对象摘要保留。

只有来源dataset、原sample ID、规范化真实音频路径、视图类型、原序选项、Samsone精确规范化后的完整input和answer均相同，才把S1行记为重复并指向已保留行。S2直接答案与S1的`audiomcq_mcq`视图可严格匹配。不会只按音频、题目相似或sample ID去重；不同问题、不同prompt、直接答案与CoT均保留。S1内部完全重复视图也保留别名溯源，S2内部原行不删除。

同dataset/原sample ID/原序选项/规范化问题出现不同gold或不同原录音路径时，报告冲突并拒绝发布；不以S1覆盖S2答案，也不猜测哪个版本正确。跨阶段不能严格证明相同的问答保留为独立视图。原始追加总量如仍为720,524＋272,824，则为993,348条候选；最终合并行数依严格去重结果，不预设747,033等数量。

原录音逐唯一文件检查存在、普通文件及非零大小，记录bytes/mtime_ns/device/inode；发布前同进程重查，跨节点验证只比较bytes/mtime_ns。不会打开音频文件内容、解码、做特征、复制音频或创建完整波形缓存。`decode_status=NOT_CHECKED`明确表示可解码性尚未验证，不能将映射PASS作为训练/GPU PASS。

## 原生文本全量检查

默认需要已有环境中的`tokenizers`，不导入Torch/Transformers/音频库。以完整官方49152词表/特殊ID摘要校验backend，对照原Samsone流程：lowercase→至少四空白压缩→移除非ASCII→合并重复`-`/`#`；空system，不加题面EOS，题面精确追加` answer: `，答案单独编码并追加EOS，再映射34111词表，最后加52个audio/SEP位置。小样本已同真实原生HF QATextDataset逐token摘要对照。

默认总序列上限500，覆盖每个映射和metadata正常的候选（含重复视图）。任何嵌入EOS、空规范化文本、词表映射错误、超长、坏metadata、缺失/冲突映射均写入诊断；保留完整原答案，绝不截断或静默排除后发布。所有候选accounting必须满足`候选=保留+重复+阻断`。

若有超长CoT，正式输出目录不会发布；完整候选与报告留在相邻`ac_full_avqa_merged_v1.building-*/`。先检查`token_length_report.json`和`issues.jsonl`再确定后续长序列训练方案。`--max-sequence-tokens N`只改变本新数据集检查合同，不会改变现有500-token训练器；不同设置使用新的输出目录。

## 执行命令

本地同步（用户执行commit/push）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_ac_avqa_data_prepare/sync_files.txt
git diff --cached --stat
git commit -m "Add CPU preparation for full AudioMCQ and filtered S2 union"
git push
```

远程仓库根先同步及预览，预览不访问生产资产：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/prepare_samsone_ac_avqa_data.sh --check-args
```

正式CPU准备，默认独立新目录`data/Mizar/ac_full_avqa_merged_v1`，不调用vc：

```bash
bash code/RSmol/prepare_samsone_ac_avqa_data.sh
```

成功后再次只读核验，包括原metadata和tokenizer资产摘要、全部新产物、逐行来源、重复视图和音频stat；verify-only不需要tokenizers/模型/解码器：

```bash
bash code/RSmol/prepare_samsone_ac_avqa_data.sh --verify-only
```

需要明确覆盖时：

```bash
bash code/RSmol/prepare_samsone_ac_avqa_data.sh \
  --s1-manifest /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1_stage1_hybrid_filtered.json \
  --historical-audit /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv \
  --s2-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2 \
  --text-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1 \
  --progress-every 10000
```

成功打印`MERGED_MANIFEST_PASS`，核验打印`MERGED_MANIFEST_VERIFIED`。同完整输入和代码重复执行只读复用；非空未知目录、不同输入/代码/长度合同拒绝覆盖。失败返回2并保留building诊断；busy锁不删除，异常退出后不会自动续写半成品。修复后同命令从头生成新的building目录，不覆盖旧诊断。

## 产物与后续训练接口

- `manifest.json`：新格式`samsone_full_ac_filtered_s2_union_v1`、输入/代码绑定、产物hash和seal。
- `train.jsonl`：新训练metadata，原input/answer、原对象、来源、唯一sample_key、真实路径和原生token统计。
- `audio_path_map.jsonl`、`resolved_paths.tsv`：与train逐行对齐的原录音映射；采用JSONL以支持流式核验。
- `provenance.jsonl`：所有候选的完整原记录和保留/重复指向；`duplicates.jsonl`记录严格重复。不同视图不丢。
- `audio_audit.jsonl`：逐唯一文件stat；`issues.jsonl`在成功数据集中必须为空。
- `token_length_report.json`、`dataset_report.json`：输入/保留/重复/阻断、来源/视图、唯一音频/字节、长度直方图和最大值。

用SQLite临时磁盘索引处理合并和核验，避免把百万条原对象全部放入内存。SQLite临时文件成功后不进入最终产物；metadata及溯源会占用磁盘，音频不会复制。完整S2封存核验仍复用已有工具及其内存行为。

`verify.verify_dataset(root)`和`verify.iter_training_records(root)`是独立新格式的读取/核验边界。**现有S2-only训练器不能仅换`--data-dir`直接使用本格式**；后续指定训练版本须接入新接口，并按最终行数重算步数/warmup/保存点。本交付不修改模型、训练器、数据长度策略或已有S2目录。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_ac_avqa_data_prepare.py
```

测试使用合成JSON/TSV/WAV及已有官方完整tokenizer，不读取远程生产音频或模型权重。Bash conda/python为明确接口夹具；独立子进程用原HF QATextDataset校验backend原生分词，只有该测试子进程导入Torch/Transformers。生成工具进程只使用标准库和已有tokenizers，verify/check-args只使用标准库。实际结果见`audit_reports/samsone_ac_avqa_data_prepare_validation.json`。

2026-11-30最终24/24本地CPU验收通过、0跳过；此前21项与22项通过记录保留其范围。新增检查包括原S2产物重新核验（不是只看manifest文件）、失败诊断I/O不覆盖原异常；实际完整官方tokenizer与原HF QATextDataset的三种文本逐token摘要相同。8份Python3.10语法、1个Bash入口与本README四块Bash命令、39项同步清单存在/Git未忽略/空白核验通过。生产数据量、重复数、冲突数、长度分布以服务器报告为准，本地夹具不登记生产数据PASS。
