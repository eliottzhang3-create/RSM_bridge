# Stage 1 SWBD 短音频物化与最终音频映射

输入为已经 `STAGE1_MANIFEST_VERIFIED` 的 `stage1_400k_v3`，输出到新的 `stage1_audio_v1`。CPU-only，Python 3.10+ 标准库即可运行；不需要 PyArrow、tokenizers、Torch、音频解码器或 GPU。此前 audit/build/repair 代码及已封存的 token、监督、小写文本、抽样顺序保持原样。

## 远程执行

先将本目录及依赖通过 GitHub 同步到远程 RSLAM checkout。完整同步路径见本目录 `sync_files.txt`；它包含原 Stage 1 依赖、测试及本次新增文件，未要求重新运行旧 audit。

在远程 RSLAM 仓库根目录运行：

```bash
git pull --ff-only
python -B code/RSmol/samsone_speech_stage1_audio/materialize.py \
  --input-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1 \
  --workers 4
```

可使用已有的 `mellow_c8204d8` 环境，不需安装新包。请在站点允许的 CPU 执行环境运行，不必申请 GPU。`--workers` 是并发 I/O 线程数，默认 4；`--progress-every` 默认 50000，按类别输出精简 JSON，不逐文件打印。参数预览可追加 `--check-args`，不创建输出目录。

依次出现 `CHECK_SOURCE_MANIFEST`、`PCM_PLAN`、`AUDIO_PROGRESS`、`AUDIO_KIND_DONE`；成功末行是 `STAGE1_AUDIO_READY`。失败输出 `FAILED` 并返回 2，保留中间结果，不写通过 manifest。把末行 `STAGE1_AUDIO_READY` 回传即可查看三类文件数、总字节数、GB 与 GiB。

## 处理与统计口径

- SWBD：按原通话 WAV 分组读取，复制 `audio_plan.jsonl` 指定的 `[start_frame,end_frame)` 原生整数 PCM 字节，写规范 WAV 头。保持原采样率、位深、单声道与完整片段，不浮点解码、不重采样、不重编码。每段检查精确帧数、范围、30 秒上限、载荷 SHA256、完整输出文件 SHA256，并重新读取文件核验。不能用整通电话代替片段。
- ParaSpeechCaps：复用已选的 120000 个 Emilia 原 MP3，读取全部文件字节生成 SHA256，不复制音频。
- DailyTalk：复用原 WAV。同一输入音频出现多次只生成一条 staging 文件记录；40K 训练曝光不等于 40K 音频文件。
- 开始检查已封存训练产物/审计绑定/roots SHA；音频原文件检查保存的大小和 mtime，SWBD 另核 WAV 头。完成前重核训练产物，保留原始 Stage 1 清单。原审计没有音频全量 SHA，因而此处首次为要 staging 的音频建立完整文件 SHA。

根据用户回传的 v3 清单，预期独立音频为 SWBD 240000 + Para 120000 + DailyTalk 21227 = **381227 个文件**，对应 400000 条训练曝光。实际数量会从清单重算并检查引用覆盖，不硬编码。

`staging_total_bytes` 为 **所有最终要 staging 的唯一音频文件 `st_size` 之和**：SWBD 短 WAV（含 WAV 头和必要 padding）+ Para 原 MP3 + Daily 原 WAV。重复曝光不重复计算，SWBD 整通原录音不再计入。报告同时按任务列出 `files/training_rows/bytes/GB/GiB`。GB=10^9 字节，GiB=2^30 字节；不含映射/数据库、文件系统分配块与 inode 开销。旧的 `44204727780` 字节是切片前原文件合计，不能当作最终 staging 大小；最终数值以本次远程报告为准。

新持久空间主要为 SWBD 短 WAV 与映射；Para/Daily 不生成第二份。脚本先估算 WAV 字节，并为映射、临时 SQLite 和目录保留空间预算；支持 `statvfs` 时也检查 inode。实际节点 staging 尚未执行，也不生成任何 `.tar` 包。

## 输出与训练时的路径解析

```text
stage1_audio_v1/
  swbd/<audio_id前2位>/<audio_id>.wav
  roots.json
  audio_map.jsonl
  staging_files.jsonl
  train_audio.jsonl
  train_audio.offsets.u64
  summary.json
  manifest.json
  .state.json
```

`manifest.json` 最后写入，是完成标记，绑定原 v3 manifest/train SHA、实现和策略，并保存所有输出元数据的大小/SHA。`.state.json` 与目录旁的 `.lock` 是所有权与并发锁，保留即可。

| 文件 | 用途 |
| --- | --- |
| `audio_map.jsonl` | 每个唯一 `audio_id` → `file_id`、任务、staging 路径、原始片段描述、引用次数。 |
| `staging_files.jsonl` | 每个唯一物理文件一行：原位置、节点目标相对路径、实际字节数、SHA256、引用次数及音频几何信息。未来 staging 按此表复制，避免重复文件。 |
| `train_audio.jsonl` | 与原 `train.jsonl` 逐行对齐：`row_index/draw_id/candidate_key/audio_id/file_id/staging_relative_path`。不替换原 token/监督字段。 |
| `train_audio.offsets.u64` | little-endian uint64，共训练行数+1个字节偏移，最后一个为 JSONL 总长度。 |
| `roots.json` | 原公共 Emilia/Daily 根目录提示；`materialized` 为当前输出目录 `.`。挂载别名可解析为 `/mnt/cloudstorfs/...`，不要求显示成 `/hpc_stor03/...`。 |
| `summary.json` | 通过状态、来源绑定、全部 staging 文件大小统计。 |

未来 staging 的源文件位置：`source_root=materialized` 时为 `stage1_audio_v1 / relative_path`；否则为 `roots[source_root] / relative_path`。节点目标统一为 `节点staging根目录 / staging_relative_path`。例如 SWBD 的相对路径是 `swbd/ab/<audio_id>.wav`，另外两类用各自任务名和稳定 `file_id` 分目录，避免同名文件冲突。

未来训练器同时读取原 `train.jsonl` 与本次对齐映射，在相同 `row_index/draw_id/audio_id` 上关联，再以最终音频路径读取；原 `train.jsonl` 内的 SWBD 整通源路径仅供溯源。训练器和计算节点 staging 尚待后续实现，本入口不启动训练。

## 续跑与独立复核

中断后原命令重跑即可：在同一输入/代码/策略绑定下重建临时索引，保留已完成短 WAV，重新和原始 PCM 区间比较完整 SHA；已完成但损坏的 WAV 明确报错，绝不静默覆盖。未完成 `.wav.partial` 可重写；只清理本工具已拥有目录内确切命名的临时 SQLite 及其 journal/WAL/shm，不删除原数据。未知非空输出或合同不匹配时拒绝，需选择新的输出目录。

已完成目录原命令重跑会进行完整只读音频核验，不重新切片或改写封存文件。可选的独立核验同样会读取全部唯一音频字节，核对 SHA、映射/索引/引用数/分任务统计及 SWBD 无额外文件：

```bash
python -B code/RSmol/samsone_speech_stage1_audio/materialize.py \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1 \
  --verify-only
```

成功末行 `STAGE1_AUDIO_VERIFIED`。首次物化本身已核验每段输出和所有复用音频，无需为查看大小再完整重读。之后只打印保存的大小报告：

```bash
python -c 'import json; from pathlib import Path; p=Path("/hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1/summary.json"); r=json.loads(p.read_text()); print(json.dumps(r["summary"], ensure_ascii=False))'
```

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests\validate_samsone_speech_stage1_audio.py
```

合成资产由真实 Stage 1 audit/build 产生封存清单；验证非零 PCM 精确切片、8/24bit 奇数 padding、原采样格式、逐行映射/offset、去重字节数、只读复用、异常中断与残留 SQLite sidecar 续跑、损坏/原文件变化/锁/路径/绑定拒绝。生产 CLI 子进程禁止导入 PyArrow/tokenizers/NumPy/所有 ML 和音频解码包；仅测试夹具需要现有 PyArrow/tokenizers。验收不访问远程生产音频、不声称已经完成远程物化；结果见 `audit_reports/samsone_speech_stage1_audio_validation.json`。
