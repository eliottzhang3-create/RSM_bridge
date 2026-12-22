# Samsone Stage2：独立 ADQA1000 / AVQA1000 替换清单

本地 Windows 维护代码，经用户审阅后通过 GitHub 同步；生产 S2、ADQA、AVQA metadata 和最终输出都在远程 Linux。本工具仅使用 Python 3.10+ 标准库，在 CPU/登录节点直接执行，不加载模型、不导入 ML/音频库、不申请 GPU、不调用 vc、不安装依赖。

## 固定规则

- 只读母本 `data/Mizar/s2_samsone_paths_filtered_v2`。先调用原 verifier 的 `check_audio=False`，核 seal、全部 metadata 产物、完整覆盖和映射；不重跑原准备、不补回排除行、不重新 stat/打开旧音频。
- 新输出固定默认 `data/Mizar/s2_samsone_adqa1000_replace_avqa_v3`，独立 format 同名；不伪装成原 S2 v2，不修改旧 verifier、训练或评测代码。
- 从完整 ADQA eval3000 中无放回随机选1000；从当前保留 AVQA 中无放回随机移除1000，总训练行数不变。StrongAC 逐字段、原行位置、音频映射保持；其余 AVQA 同样保持。
- `question_relation` 优先取每题封存 evidence，存在原 AVQA metadata 时也以整数原 ID 关联核对选项和 gold。Sound/Both 分别为音频/视听依赖；有标签体系时仅 Both 入候选池，未知不入池。原标注缺失 ID 的同录音 anchor 不能用来推断该题标签。
- 两处都没有任何标签体系才从全部保留 AVQA 抽取。部分缺失、已知 Both 不足1000、冲突/非音频/未知标签、重复原标注 ID、选项或 gold 矛盾均失败；不以 Sound 补足、不静默改抽样池。
- 原 AVQA metadata 默认 `data/AVQA/train_r1aqa_line.json`。文件不存在可仅用封存证据，已有但损坏的文件明确失败。报告记录该文件是否存在、内容身份、标签数量和替换模式。
- 默认 seed1234。使用标准库 SHA256 对 `[seed, 独立流名, 原稳定ID]` 排序，平局按 ID；两独立流为 `adqa_add` 和 `avqa_remove`。这是确定性伪随机无放回抽样，不随输入遍历顺序或 Python PRNG 版本变化。先抽取，再各自按原行号排序配对。
- ADQA1000 填入选中 AVQA 的原行位置，不打乱全集。每题新 sample_key 为 `adqa_eval_` 加原完整 ID；不会继承被替换 AVQA 身份。

历史已发布母本为272824行（StrongAC246315、AVQA26509），对应新组成246315 / 25509 / ADQA1000；程序从实际 seal 推导，不把历史计数当筛选配额。

## ADQA 原题和音频边界

完整读取 `data/ADQA/eval.jsonl`，要求3000行、唯一 ID、合法 `audio_path/question_text/answer/multi_choice`。不限定四选题，不按模型输出或题型筛选。保留2～5个原槽、原序、空槽、重复正文、Unicode及所有额外 metadata。

新增行保存 `original_metadata`、原行号、原 metadata 摘要、原问题/选项，构造直接答案目标 `<原槽小写字母>) <原答案正文>`。先原文精确匹配选项，若无精确匹配则 casefold+空白归一匹配；记录全部等价 `gold_option_indices`，精确匹配中最前槽（或归一匹配中最前槽）为目标代表。匹配只用于槽位关联，不改写原文、不去重选项、不凭空生成唯一 gold。`option_valid_mask` 按原槽长度保存，不硬编码 abcd。

音频路径相对于 ADQA 根，例如 `eval_audios/eval_0001.wav`，不重复拼 `eval_audios`。仅对选中1000题做存在/普通/非空文件 stat，并在发布和复用时核 bytes/mtime；device/inode 仅记录挂载溯源，不跨节点比较。拒绝绝对/越界/逃逸 symlink 路径。选中题缺文件直接失败，不换抽别题。

不打开音频内容、不读 WAV 头、不算 encoded/波形 SHA、不解码、不检查时长/声道/采样率、不重采样/裁剪/补零、不复制或打包音频。非空坏音频可能通过 stat，因此 PASS 不证明可解码或训练通过。原 S2 的32k/exact20哈希仅随未变旧记录保留；ADQA 不伪造该历史哈希。所有音频仅引用原文件，移除 QA 不代表删除对应录音。

限定 `/mnt/cloudstorfs/sjtu_home/jinwei.zhang` 与 `/hpc_stor03/sjtu_home/jinwei.zhang` 的已知挂载别名可规范化；内容身份仍核 bytes/SHA，ADQA 路径保留根相对引用。不按 basename 或跨节点 inode 匹配。

## 同步与远程执行

本地仓库根审阅同步清单后自行提交推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_adqa_upgrade/sync_files.txt
git commit -m "Add isolated CPU-only ADQA1000 S2 manifest upgrade"
git push
```

远程仓库根，使用已有 Python 3.10+；`base` 若已满足版本即可，无需安装或模型环境：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
python -B -u code/RSmol/prepare_samsone_s2_adqa_upgrade.py --check-args
python -B -u code/RSmol/prepare_samsone_s2_adqa_upgrade.py
```

成功最后打印 `S2_ADQA_UPGRADE_READY`，包含 rows、added_adqa1000、removed_avqa1000 和 label_mode。再次相同命令只读完整核验后打印 `S2_ADQA_UPGRADE_REUSED`，不重新随机、不写成品、不重复加入1000条。需要单独核验可执行：

```bash
python -B -u code/RSmol/prepare_samsone_s2_adqa_upgrade.py --verify-only
```

成功 `S2_ADQA_UPGRADE_VERIFIED`。首次生成已自动完整验收，不要求再执行一次 verify 才能使用完成标记。也可用 `bash code/RSmol/prepare_samsone_s2_adqa_upgrade.sh`；wrapper 仅清空 CUDA 并调用当前 Python，无 conda、vc 或后台进程。

显式路径与默认值等效：

```bash
python -B -u code/RSmol/prepare_samsone_s2_adqa_upgrade.py \
  --source-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2 \
  --adqa-root /hpc_stor03/sjtu_home/jinwei.zhang/data/ADQA \
  --avqa-metadata /hpc_stor03/sjtu_home/jinwei.zhang/data/AVQA/train_r1aqa_line.json \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_adqa1000_replace_avqa_v3 \
  --seed 1234
```

只需回传 READY/VERIFIED 末行和新目录 `dataset_report.json`。生成过程有 VERIFY_PARENT_METADATA、REPLACEMENT_PLAN 和每50000训练行进度。I/O 主要为原封存 metadata 回读；不重新扫描 AVQA 四个音频目录或旧全库音频。

## 产物和验收

| 文件 | 内容 |
|---|---|
| train.json | 同母本行数的 JSON 数组，旧行保持，新增 ADQA 独立 schema |
| audio_path_map.json / audio_audit.jsonl | 最终使用的原录音映射及唯一音频 stat；排除不再使用的旧映射但不删音频 |
| selection.jsonl / resolved_paths.tsv | 每最终行的新旧来源行号、身份、内容摘要和路径 |
| avqa_candidate_pool.jsonl | 实际合格替换池及逐题标签证据来源 |
| replacement_pairs.jsonl | 1000组替换位置、旧 AVQA 完整记录和新 ADQA ID/摘要 |
| adqa_selected.jsonl | 入训1000题完整原始 ADQA metadata |
| adqa_reference_remaining.jsonl | 未选中2000题完整原 metadata；与选中集精确覆盖原3000 |
| dataset_report.json | 新旧组成、标签分布、StrongAC位置内容摘要、未解码状态和训练接入状态 |
| manifest.json | 独立 format/政策/源码/输入身份、全部产物大小SHA及最终 seal |

发布前独立重新推导随机池/抽样，按原母本逐行重建预期新行、映射、溯源、1000替换及1000/2000划分；不只相信报告或重封的 checksum。重核原母本 seal/metadata 内容、新输入与源码未变化。总题数不变、StrongAC保持、其余 AVQA保持、仅1000 Both替换和全部产物完整才同级 no-replace 原子发布。

输出不得与源 S2、ADQA、metadata 文件及任何源音频目录重叠。进程排他锁为输出同级 `.lock`；普通退出释放，外部强杀留下的锁需确认进程已结束后人工处理，不自动抢锁。构建失败退出2且不发布目标，保留同级 `.building-*` 和 failure.json（若已进入构建）。修正问题后原命令重新构建，不复用半成品；已有未知/损坏/不同 seed/来源/源码身份输出拒绝覆盖。无需删除或恢复原 v2。

## 后续训练与评测

本次只交付数据准备。旧训练 verifier 严格锁 v2、四个非空选项和旧来源，不能只把路径替换成新 v3。后续另行隔离适配 loader、ADQA view、2～5槽和 Choice CE 的候选掩码/多 gold 规则，并建立新训练身份；不改本次原文清单或旧训练合同。

按用户定位，使用本集合训练后的 ADQA 全3000结果仅为参考，明确其中1000已入训；未选2000可另报参考，不据此宣称其录音/来源与其他训练全集完全去重。原 ADQA eval文件、评分器和历史结果保持。

本地验收用真实旧 producer/validator 生成的合成封存 S2、完整3000行 ADQA/1000替换、不可解码非空音频文件和独立禁 ML/audio 导入的 CLI。报告如实区分本地 CPU 与远程生产执行；不读取生产权重、不进行 GPU/音频解码验证。
