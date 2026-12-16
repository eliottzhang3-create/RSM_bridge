# 完整 ReasonAQA＋AudioMCQ 合并 manifest v4

本工具只合并已封存 metadata，使用 Python3.10+ 标准库；不修改旧 producer、旧 manifest 或训练器。
本地 Windows 修改代码，用户经 GitHub 同步到远程 Linux 执行；权重和生产数据在远程。

## 本次确定的内容

以 v2 的完整原始行溯源为覆盖基准，逐行取用 v3 中已准备好的记录：

- v3 原有925596行全部保留，ReasonAQA普通选择题保持既有重排、gold/答案对应；yes/no和位置依赖题保持原处理。
- 补回 ReasonAQA 开放问答、caption，保留完整原始 `input/answer`。
- AudioMCQ 全部原视图保留：原直接答案保持原答案，CoT恢复 `original_metadata.answer` 完整原正文。
  v2中的CoT曾被答案化，不能将其当前`answer`当完整CoT，也不能复用该直接答案的token摘要。
- 原来通用双音频规则排除的AudioMCQ也恢复；只有ReasonAQA继续应用原双音频判定。
  不因历史`filepath1/2`是同一录音的chunk而当作两个原录音。
- 同一原始行（`source_row_index`＋原文SHA）只写一次，按历史原始行号排序，禁止直接拼接重叠全集。
  AudioMCQ同题直接答案/CoT分别保留；同音频不同题和历史本来就存在的不同原始记录不按音频ID或内容去重。
- 不新增选项重排，不改写prompt/答案，不做答案化、截断、长度过滤或额外采样。

按此前生产报告预期：输入1477492行，只排除108条ReasonAQA，输出 **1477384** 行。

|操作|预期条数|
|---|---:|
|保留v3|925596|
|补回ReasonAQA开放问答/caption|401824|
|恢复v2已保留的CoT完整监督|149877|
|补回旧通用双音频规则排除的AudioMCQ|87|
|只排除双音频ReasonAQA|108|

AudioMCQ最终720524行，ReasonAQA最终756860行。实际直接答案/CoT视图细分以最终报告为准。
计数不符会停止发布，不静默删行凑数。`--expected-*` 可用于明确的其他输入和测试，不改变筛选规则。

## 不进行的审计

**不读取或stat音频、不解码、不检查音频时长、不计算特征、不拷贝音频、不调用tokenizer、不做文本token长度审计。**
长开放回答/长CoT原样保留，不应用旧500 token上限。
已有v3中未变化文本的`text_audit`仅原样继承；恢复的完整CoT清除不匹配的旧直接答案审计。
manifest中训练文本保留原大小写，原Samsone规范化/小写/answer cue及token索引由后续训练适配处理。

输入只需要：

1. 已封存 v2 目录，包括train/excluded/provenance，里面保存了全部历史原始metadata。
2. 已封存 v3 目录，用于保留现成的重排及监督。
3. 原成功路径映射 `resolved_paths.tsv`，默认从v2 binding读取原位置。

不需要重新读取原147万行历史JSON。新增记录路径从原成功映射TSV精确取出，沿用成功status语义，
不猜目录/文件名，不检查音频文件是否仍在线。缺失/冲突映射会给出原始行号并停止，而不是丢掉该行。
仅对metadata产物校验SHA和原始行覆盖，以确保合并不重复、不漏行。

## 同步和执行

本地仓库根由用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_stage1_manifest_merge/sync_files.txt
git diff --cached --stat
git commit -m "Merge full ReasonAQA and AudioMCQ SPRI manifest with original CoT"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/merge_samsone_spri_stage1_manifest.sh
```

默认输入：

```text
data/Mizar/samsone134m_spri_stage1_mcq_single_v2
data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3
```

默认输出独立新目录：

```text
data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4
```

完成事件 `SPRI_S1_MERGE_PASS` 应为 `rows=1477384, excluded=108, duplicate_merge_rows=0`。
wrapper沿用`mellow_c8204d8`、隐藏CUDA，不安装依赖或申请GPU。

若使用已知的 `/mnt/cloudstorfs` 挂载，或希望显式传参：

```bash
bash code/RSmol/merge_samsone_spri_stage1_manifest.sh \
  --v2-dir /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v2 \
  --v3-dir /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3 \
  --output-dir /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4
```

原历史映射TSV如果已移动，可显式传`--historical-audit /实际位置/resolved_paths.tsv`，内容SHA必须与v2封存输入相同。
不要求两种挂载路径字符串相同；已知同一home挂载的音频路径在纯metadata层统一表达。

只预览参数，不读取数据：

```bash
bash code/RSmol/merge_samsone_spri_stage1_manifest.sh --check-args
```

可选完整复核（会重读metadata、重放合并，不访问音频或分词；生成成功后无需强制再跑）：

```bash
bash code/RSmol/merge_samsone_spri_stage1_manifest.sh --verify-only
```

同一命令重跑已成功输出会只读复核并输出`SPRI_S1_MERGE_REUSED`，不会重复追加数据。
未知非空目录、不同输入/规则/计数/代码拒绝覆盖；独占`.merge.lock`。
失败留同级`.building-*`诊断，正式目录不发布；失败后原命令重新生成，不续写半成品。
耗时来自metadata SHA、JSON合并与写盘，不包含逐音频stat、长度审计或分词。

## 输出接口

- `manifest.json`：独立格式`samsone134m_spri_stage1_full_single_reasonaqa_original_cot_v4`、父seal/TSV身份、合并规则、文件SHA。
- `train.jsonl`：全部保留记录，`input/answer/view/sample_key/origin/original_metadata/audio_reference/resolved_path`；
  既有choice/gold/shuffle信息保持，`merge_operation`标明来源；CoT的`answer_mode=original_full_cot`。
- `train.offsets.u64`：N+1个little-endian uint64字节偏移，最后一个为EOF。
- `audio_path_map.jsonl` / `resolved_paths.tsv`：每条训练记录对应原录音路径，不访问录音。
- `audio_inventory.jsonl`：唯一原录音路径，旧v2能提供stat则标`INHERITED_V2_NOT_RECHECKED`；
  新增路径没有旧stat则标`NOT_CHECKED_METADATA_MAPPING_ONLY`，saved_stat=null，不为补大小而访问音频。
  若有未记录大小的路径，report的`unique_audio_bytes=null`，避免把部分已知字节当完整staging预算。
- `provenance.jsonl`：全部1477492个原始行各一次retained/excluded决定。
- `excluded.jsonl`：仅双音频ReasonAQA，保留原metadata和原因；`issues.jsonl`成功为空。
- `dataset_report.json`：输入/保留/排除、视图/来源/合并操作、继承与缺失stat数量、零合并重复等。

本工具**只准备manifest**。现有MoE训练器仍锁旧v3/925596行/MCQ-only及旧步数，不能直接换路径运行；
本轮不修改训练合同或辅助损失系数。后续训练需显式适配完整回答/CoT与新数据量。

## 本地离线验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1_manifest_merge.py
```

合成封存v2/v3夹具由原producer构造；合并部分禁止音频open/stat及ML/tokenizer导入。
包括大于旧500 token容量的长文本原样保留、CoT恢复、已重排choices/gold不变、原始行去重、
父子/映射/offset完整性、重封重复及伪造报告检测、原输入与音频不可用情况下的metadata合并、真实CLI。
本地验收不等于已执行远程生产合并。
