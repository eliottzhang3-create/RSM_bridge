# Samsone134M SPRI Stage 1：独立 MCQ manifest v2（修正 AudioMCQ 答案监督）

只准备 CPU metadata，不实现 MoE/训练、不申请 GPU、不安装依赖。
本地 Windows 修改核心代码，经 GitHub 同步；生产 metadata、原音频和最终 manifest 在远程 Linux。

## 本次确定的规则

- 候选是历史实际使用的 `data/Mizar/s1_stage1_hybrid_filtered.json`，不是本地原始参考 S1，也不从未过滤集合补行。
  核验全部 1,477,492 行及八个来源标签计数：ReasonAQA756968、AudioCaps113844、Clotho4798、CompA-R249161、LP-MusicCaps-MTT19632、MusicCaps3221、SpeechCraft287727、TACOS42141。
- ReasonAQA 删除开放问答和 caption，只保留单原录音选择题。保留 ClothoAQA 明确要求 yes/no 的原生二选一题（无 a/b 标签）；不把它们当作开放题。
- ReasonAQA 的 yes/no 题保持原题、答案和选项顺序。
- 用户补充确认：含 `All/None of the above`、显式选项字母引用等位置依赖的选项/题面保持原顺序，不改写正文。
- 其他 ReasonAQA 选择题按固定 seed1234 和原题身份生成 SHA256 Fisher-Yates 重排。所有原选项完整保留，正确答案原槽位通过双向索引映射到新标签，答案仅改标签，正确选项正文不变。大小写标签按原风格保留。
- 同一道原题重复视图使用同一 permutation；不依赖扫描行号或 Python 随机版本。随机结果允许恰好保持原序，不强行换序；不保证标签恰好各占25%。
- AudioMCQ 保留 `audiomcq_mcq` 与 `audiomcq_cot` 全部原记录，strong/weak均保留，不去重。直接答案行的监督不变；CoT行使用原结构化 `gold_letter + choices[gold]` 构造直接答案监督，原CoT仅在 original_metadata 保留，绝不进入目标token。input/choices顺序和正文不改，报告单列保留的CoT原视图数量。若CoT开头标签与结构化gold矛盾则报告阻断，不猜答案。
- 过滤原始第二音频引用、第二原音频 caption 或明确要求两条录音的题目。历史 `filepath1/2` 的 chunk1/chunk2 可能来自同一原录音，不据此误删；训练映射使用原录音，不读旧 chunk。
- 同音频不同题、重复原行均保留；不去重、重采样、补齐配额或引入 Stage2/AVQA。原始同题跨记录的标注分歧（尤其ClothoAQA yes/no）保留各自监督，只记警告；每条记录自身的gold/选项仍须一致，不投票改标签、不将它归为路径失败。
- 重复选项正文保留，并按原正确槽位维持监督，报告数量；不凭正文猜另一个 gold。

## 音频检查边界

精确读取旧 `resolved_paths.tsv` 的 `(field,raw_path)`：ReasonAQA 用 `filepath1_original`，AudioMCQ用 `audio_path`。
按旧实际训练的规则只使用唯一成功的 `status=exists` 映射；历史失败观测不覆盖成功映射，多个成功路径仍阻断。原引用去首尾空白，与旧 raw_references 保持一致。不搜索目录、拼文件名、回退 processed chunks 或猜音频。旧版本的映射/stat混合错误还错误包含跨记录gold分歧，本身不足以证明音频丢失；诊断按具体错误拆分。
只调用路径解析和 stat，要求普通非空文件；记录 bytes/mtime_ns/device/inode。
初遍每个实际路径只stat一次，后续题目复用；发布前再按唯一文件重查完整stat。跨节点 verify 仅比较 bytes/mtime，device/inode仅溯源，避免共享存储挂载误判。
元数据/代码/tokenizer及输出产物有内容摘要；**音频不打开、不读内容、不hash、不解码、不复制、不计算波形/特征**。
所有报告显式 `audio_content_read=false / decode_status=NOT_CHECKED / waveform_processing=NOT_RUN`。
非空坏音频也可能通过 stat，本工具不声称音频可解码或 GPU训练通过。

## 文本与发布

生成需要现有 `tokenizers`，只使用官方完整 tokenizer.json 与原 Samsone prune map；不导入 Torch/Transformers/NumPy/音频库或加载权重。
按原生小写→至少四空白压缩→非ASCII移除→重复-/#合并处理；题面精确追加 ` answer: `，完整答案单独编码并加一次 EOS0，映射34111词表，计52音频/SEP位置。
默认总长上限500；嵌入EOS、空文本、缺映射、答案/选项矛盾、token错误和超长均进入 `issues.jsonl`，不截断、不静默过滤。
只有开放题/caption/双音频的正常排除写入 `excluded.jsonl`。AudioMCQ CoT原记录保留，改用直接答案监督。
只有原候选数=保留+排除、阻断0且全部复核通过，才原子发布独立新目录。
失败返回2，所有可得诊断保留在相邻 `.building-*`；正式目录不发布。修复后从头准备，不自动续写半成品或覆盖旧产物。
同输入/规则/seed/代码可只读复用；未知非空目录、锁、不同seed或身份拒绝覆盖。
`--max-sequence-tokens` 仅改变新数据审计上限，不会修改任何现有训练器；更换合同需新输出目录。

## 同步与执行

本地仓库根按新增文件清单同步，用户自行 commit/push：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_stage1_data_prepare/sync_files.txt
git diff --cached --stat
git commit -m "Add CPU-only Samsone SPRI stage-one MCQ manifest preparation"
git push
```

远程仓库根先同步与预览（不读取生产输入）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/prepare_samsone_spri_stage1_data.sh --check-args
```

正式 CPU 准备，wrapper 隐藏 CUDA，激活原 `mellow_c8204d8`，无 vc submit：

```bash
bash code/RSmol/prepare_samsone_spri_stage1_data.sh
```

成功事件 `SPRI_S1_MANIFEST_PASS`。再次核验全产物、原始候选逐行覆盖、排除/重排/监督、旧映射与音频stat（无 tokenizer/模型/音频内容读取）：

```bash
bash code/RSmol/prepare_samsone_spri_stage1_data.sh --verify-only
```

成功事件 `SPRI_S1_MANIFEST_VERIFIED`。默认完整路径等价于：

```bash
bash code/RSmol/prepare_samsone_spri_stage1_data.sh \
  --s1-manifest /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1_stage1_hybrid_filtered.json \
  --historical-audit /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv \
  --text-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v2 \
  --seed 1234 --max-sequence-tokens 500 --progress-every 10000
```

如直接用已有环境的 Python（不经 conda wrapper）：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
PYTHONPATH="$PWD/code/RSmol${PYTHONPATH:+:$PYTHONPATH}" \
/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/mellow_c8204d8/bin/python \
  -B -u -m samsone_spri_stage1_data_prepare
```


## 已失败 v1 的快速诊断与结果复用

v1 曾错误删除 AudioMCQ CoT视图；v2修正为保留记录、只监督答案。v1失败目录不改、不删除。
先仅重放旧issues中的失败引用，输出具体错误分类和前12条样例；不扫描全部候选、不分词、不解码：

```bash
bash code/RSmol/prepare_samsone_spri_stage1_data.sh \
  --diagnose-issues /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v1.building-_yvg9ivf/issues.jsonl
```

只有看到实际error和映射后才能区分跨记录标注分歧、旧TSV缺项、多个成功路径、当前挂载路径缺失、权限或空文件。若 old_error_kinds 为 cross_record_gold_or_recording_check，且 current_results 全部 resolved_stat_ok，说明原阻断不是路径/stat失效。不能仅凭blocked计数宣称1940条音频损坏或已修复。本地参考中已复现ClothoAQA跨原记录标注分歧，生产这1940条仍以诊断输出为准。
映射诊断明确后，重新生成时可复用旧目录中监督未变化的token审计，减少重复分词：

```bash
bash code/RSmol/prepare_samsone_spri_stage1_data.sh \
  --reuse-building /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v1.building-_yvg9ivf \
  --work-dir /tmp
```

只接受扫描已完整结束、failure/report存在、原输入/tokenizer相同、旧进程锁已释放的building；逐行核旧原metadata、train/map摘要与数量。
仍读取并核对原候选、重新应用v2规则、生成独立v2输出；复用的是相同input/answer的token长度/ID摘要，不沿用旧音频路径或排除决定。
旧CoT排除记录会从原候选重新保留并生成直接答案，旧失败映射重新检查；不需要重新跑音频解码。
旧缓存不完整、身份漂移或仍运行则拒绝复用。此参数不会自动解决任何仍存在的映射问题。

## 产物及后续接口

默认输出 `data/Mizar/samsone134m_spri_stage1_mcq_single_v2/`：

- `manifest.json`：独立格式 `samsone134m_spri_stage1_mcq_single_recording_v2`、规则/输入/代码、文件摘要及seal。
- `train.jsonl`：保留行、完整原metadata、稳定原行身份、新旧选项/双向映射/gold、完整input/answer、原生token长度及ID摘要、原录音路径。
- `audio_path_map.jsonl` / `resolved_paths.tsv` / `audio_audit.jsonl`：逐行原录音映射和唯一文件stat。
- `provenance.jsonl`：每条原候选的 retained/excluded 及摘要/目标身份，完整覆盖输入顺序。
- `excluded.jsonl`：正常排除原因和完整原记录；`issues.jsonl`：异常阻断详情和完整原记录，成功时为空。
- `dataset_report.json` / `choice_distribution.json` / `token_length_report.json`：实际数量、来源/视图/例外、标签前后分布和长度。

提供 `verify.verify_dataset(root)` / `verify.iter_training_records(root)`，后续新训练器需显式适配本格式。
本次不修改旧Samsone/Mizar训练、评测、S2产物、旧manifest或 RM.md。
读取百万行使用流式JSON/JSONL，题目冲突SQLite工作库放系统临时目录（可 --work-dir /tmp 指定节点本地目录），不放共享输出目录；成功不发布SQLite工作库。进度显示秒数、行/秒、各阶段累计耗时、stat缓存和分词复用计数。
来源metadata和完整排除溯源会占磁盘，但没有任何音频副本。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1_data_prepare.py
```

可选 `--reference-manifest C:/Xlance/assets/Mizar/data/manifests/s1.json` 对本地未过滤参考全集仅运行选择/重排解析检查；它不是远程候选，不验证生产映射，不生成可训练manifest，不宣称远程PASS。
实际验收结果保存在 `audit_reports/samsone_spri_stage1_data_prepare_validation.json`。
测试包括真实完整官方tokenizer、合成JSON/TSV、故意非音频的非空stat夹具、禁音频open/禁ML导入、错gold/重封tamper/缺映射/超长/源变/锁/复用、真实CLI；Bash的conda/python是明确接口夹具。
