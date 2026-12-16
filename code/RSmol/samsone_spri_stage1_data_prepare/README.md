# Samsone134M SPRI Stage 1：独立 MCQ manifest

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
- AudioMCQ 只保留 `stageE_variant=audiomcq_mcq` 的直接答案行；strong/weak均保留。删除额外 `audiomcq_cot` 视图，不从 CoT 文本抽取伪直接答案，不加入其他 CoT库。AudioMCQ 的 input/answer/choices 顺序和原文均不改。
- 过滤原始第二音频引用、第二原音频 caption 或明确要求两条录音的题目。历史 `filepath1/2` 的 chunk1/chunk2 可能来自同一原录音，不据此误删；训练映射使用原录音，不读旧 chunk。
- 同音频不同题、重复原行均保留；不去重、重采样、补齐配额或引入 Stage2/AVQA。
- 重复选项正文保留，并按原正确槽位维持监督，报告数量；不凭正文猜另一个 gold。

## 音频检查边界

精确读取旧 `resolved_paths.tsv` 的 `(field,raw_path)`：ReasonAQA 用 `filepath1_original`，AudioMCQ用 `audio_path`。
只接受唯一 `status=exists` 映射；不搜索目录、拼文件名、回退 processed chunks 或猜音频。
只调用路径解析和 stat，要求普通非空文件；记录 bytes/mtime_ns/device/inode。
同进程发布前重查完整 stat，跨节点 verify 仅比较 bytes/mtime，device/inode仅溯源，避免共享存储挂载误判。
元数据/代码/tokenizer及输出产物有内容摘要；**音频不打开、不读内容、不hash、不解码、不复制、不计算波形/特征**。
所有报告显式 `audio_content_read=false / decode_status=NOT_CHECKED / waveform_processing=NOT_RUN`。
非空坏音频也可能通过 stat，本工具不声称音频可解码或 GPU训练通过。

## 文本与发布

生成需要现有 `tokenizers`，只使用官方完整 tokenizer.json 与原 Samsone prune map；不导入 Torch/Transformers/NumPy/音频库或加载权重。
按原生小写→至少四空白压缩→非ASCII移除→重复-/#合并处理；题面精确追加 ` answer: `，完整答案单独编码并加一次 EOS0，映射34111词表，计52音频/SEP位置。
默认总长上限500；嵌入EOS、空文本、缺映射、答案/选项矛盾、token错误和超长均进入 `issues.jsonl`，不截断、不静默过滤。
仅用户明确的任务类型/双音频/CoT属于正常排除，写入 `excluded.jsonl`。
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
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_mcq_single_v1 \
  --seed 1234 --max-sequence-tokens 500 --progress-every 10000
```

如直接用已有环境的 Python（不经 conda wrapper）：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
PYTHONPATH="$PWD/code/RSmol${PYTHONPATH:+:$PYTHONPATH}" \
/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/mellow_c8204d8/bin/python \
  -B -u -m samsone_spri_stage1_data_prepare
```

## 产物及后续接口

默认输出 `data/Mizar/samsone134m_spri_stage1_mcq_single_v1/`：

- `manifest.json`：独立格式 `samsone134m_spri_stage1_mcq_single_recording_v1`、规则/输入/代码、文件摘要及seal。
- `train.jsonl`：保留行、完整原metadata、稳定原行身份、新旧选项/双向映射/gold、完整input/answer、原生token长度及ID摘要、原录音路径。
- `audio_path_map.jsonl` / `resolved_paths.tsv` / `audio_audit.jsonl`：逐行原录音映射和唯一文件stat。
- `provenance.jsonl`：每条原候选的 retained/excluded 及摘要/目标身份，完整覆盖输入顺序。
- `excluded.jsonl`：正常排除原因和完整原记录；`issues.jsonl`：异常阻断详情和完整原记录，成功时为空。
- `dataset_report.json` / `choice_distribution.json` / `token_length_report.json`：实际数量、来源/视图/例外、标签前后分布和长度。

提供 `verify.verify_dataset(root)` / `verify.iter_training_records(root)`，后续新训练器需显式适配本格式。
本次不修改旧Samsone/Mizar训练、评测、S2产物、旧manifest或 RM.md。
读取百万行使用流式JSON/JSONL，题目冲突用SQLite临时索引；成功不发布SQLite工作库。
来源metadata和完整排除溯源会占磁盘，但没有任何音频副本。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1_data_prepare.py
```

可选 `--reference-manifest C:/Xlance/assets/Mizar/data/manifests/s1.json` 对本地未过滤参考全集仅运行选择/重排解析检查；它不是远程候选，不验证生产映射，不生成可训练manifest，不宣称远程PASS。
实际验收结果保存在 `audit_reports/samsone_spri_stage1_data_prepare_validation.json`。
测试包括真实完整官方tokenizer、合成JSON/TSV、故意非音频的非空stat夹具、禁音频open/禁ML导入、错gold/重封tamper/缺映射/超长/源变/锁/复用、真实CLI；Bash的conda/python是明确接口夹具。
