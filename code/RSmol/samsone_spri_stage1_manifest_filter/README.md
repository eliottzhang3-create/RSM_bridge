# SPRI Stage 1：从封存 v2 剔除全部 AudioMCQ CoT 来源记录

本地 Windows 修改代码，经用户 GitHub 同步，在远程 Linux 的原环境执行。
本工具独立于原 v2 producer；不修改原 producer、v2 数据或训练器。
只依赖 Python 3.10+ 标准库及仓库已有的纯标准库 metadata helpers。

## 固定筛选与预期构成

输入已通过的 `samsone134m_spri_stage1_mcq_single_v2`，共 1,075,473 行。
仅按 `original_view == audiomcq_cot` 剔除 149,877 行，同时检查原 metadata 的
`stageE_variant`、`source=audiomcq` 和 CoT 答案化标记一致。
不按 answer 中的 because、reasoning 等关键词筛选。

输出 `samsone134m_spri_stage1_mcq_single_no_cot_v3`，共 **925,596** 行：

|训练视图|记录数|
|---|---:|
|AudioMCQ 原直接答案|570,560|
|ReasonAQA MCQ|348,411|
|ReasonAQA yes/no|6,625|

这是剔除来源视图，不进行额外去重。其他记录的原顺序和完整 train 行字节保持；
sample_key、原 source_row_index、input、answer、choices、gold、ReasonAQA 重排结果、
text_audit 和 original_metadata 都保持。
包括原直接答案 prompt 中的推理措辞，本次按“保留其他数据”的要求不改写。
重新分词、训练 token 数组及训练器适配不属于本工具。

## 执行

在远程仓库根同步代码后：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/filter_samsone_spri_stage1_manifest.sh
```

完整路径等价于：

```bash
bash code/RSmol/filter_samsone_spri_stage1_manifest.sh \
  --input-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v2 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3
```

wrapper 沿用 `mellow_c8204d8`，隐藏 CUDA，不安装依赖、不加载模型、不申请 GPU。
也可直接使用原环境的 Python：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/code/RSmol${PYTHONPATH:+:$PYTHONPATH}" \
/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/mellow_c8204d8/bin/python \
  -B -u -m samsone_spri_stage1_manifest_filter
```

只预览参数（不读取数据）：

```bash
bash code/RSmol/filter_samsone_spri_stage1_manifest.sh --check-args
```

完成输出 `SPRI_S1_FILTER_PASS`，必须为 `rows=925596, removed=149877`。
默认强制核验输入 1,075,473 / 剔除 149,877；计数不符阻断发布，不静默改变数据。
`--expected-input-rows` / `--expected-removed-rows` 仅供明确使用其他已封存输入的情形与测试。

独立完整复核（可选，会再次顺序读取 metadata，不读取音频）：

```bash
bash code/RSmol/filter_samsone_spri_stage1_manifest.sh --verify-only
```

原命令在已成功目录上重跑会完整只读复核并输出 `SPRI_S1_FILTER_REUSED`。
不覆盖未知目录、不同输入/计数/实现的产物。中断不续写半成品；失败诊断留在
同级 `.building-*`，原命令可重新生成。独占 `.filter.lock` 防止同时写同一目标。
已知 `/mnt/cloudstorfs/sjtu_home/jinwei.zhang` 与 `/hpc_stor03/sjtu_home/jinwei.zhang`
挂载可使用显式 `--input-dir/--output-dir`；父身份按 seal 内容而非目录字符串比较。

## 验证边界与产物

核父 manifest seal 和十个封存 metadata 文件的 SHA，再流式处理其 train/map/TSV，
核三者逐行对应及来源标记、实际计数。不会重扫历史 147 万候选、旧映射审计或权重。
不导入 tokenizer/Torch/NumPy/音频库。**音频不 open、不 stat、不 hash、不解码、不复制**；
映射及唯一音频文件 bytes/stat 使用父产物已经保存的信息，不能视为本轮重新验证音频可访问或可解码。
耗时主要来自 metadata 的顺序读取、JSON/SHA、输出写入，不再有原录音的逐文件 stat 或分词。

新目录包含：

- `manifest.json`：独立外层格式 `samsone134m_spri_stage1_mcq_single_recording_no_cot_v3`，
  父 seal/原 binding、过滤策略、实现身份和全部输出摘要。train 行仍保持原 v2 schema。
- `train.jsonl`：保留行，字节/顺序均与父集合对应行一致。
- `train.offsets.u64`：N+1 个 little-endian uint64 字节偏移，最后一个为 EOF。
- `audio_path_map.jsonl` / `resolved_paths.tsv`：只保留训练行对应映射。
- `audio_audit.jsonl`：只保留仍被引用的唯一音频的旧 stat metadata，重算唯一文件数和字节总量。
- `provenance.jsonl`：对父 train 的 1,075,473 行各记一次保留/剔除决定；
  `parent_train_row_index` 从 0 连续，`source_row_index` 保留原历史行号，不重新编号。
- `excluded.jsonl`：本轮 149,877 条被剔除行的完整对象、原因和溯源；`issues.jsonl` 成功为空。
- `dataset_report.json` / `choice_distribution.json` / `token_length_report.json`：按本轮候选/保留集合重算。
  本轮 excluded_rows=149877；旧 v2 的 402019 排除单列 inherited_parent_excluded_rows。
  旧跨记录标注警告留在 parent_warnings_not_reaudited，不宣称本轮重新审计。

外层是新格式，不能用旧 v2 的 verify 或旧训练器直接读取。
新接口为 `samsone_spri_stage1_manifest_filter.filter.verify_dataset` 与 `iter_training_records`；
后续新训练器应显式适配。校验按父集合重放准确筛选，可检出输出重排、删错行、
映射/偏移变化及重封后的虚假报告。

本地同步清单：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_stage1_manifest_filter/sync_files.txt
git diff --cached --stat
```

本地 CPU 验证：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1_manifest_filter.py
```

测试父数据由原 v2 producer 和真实官方 tokenizer 构造；过滤/复核分支禁止访问音频或重新分词。
本地测试不等于远程生产过滤已执行，真实数量以远程 `SPRI_S1_FILTER_PASS` 为准。
