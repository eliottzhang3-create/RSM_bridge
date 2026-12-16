# AURAL 三份数据：CPU 原样导出独立 FLAC

本地 Windows 维护代码，经用户 GitHub 同步后在远程 Linux 执行。只依赖 Python 3.10+ 和已有 PyArrow；不安装依赖、不加载模型、不申请 GPU、不解码音频、不生成 tar、不改原始 Parquet 或已有训练代码。

默认输入 `/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL` 下的 EmotionCOT、HumanSpeech_en、LIME。递归寻找各库唯一的 Parquet 目录，兼容 LIME 的 `data/LIME_en` 层级。默认锁定已由用户回传 PASS 的 72 文件、165,396 行、13,548,073,850 字节及三份完整 SHA-256 清单摘要；不同快照明确失败，不静默混入新文件。

## 执行

先把本目录的 `prepare.py` 同步到远程仓库；建议按 `sync_files.txt` 一并同步说明、测试和报告。用户审阅后执行 Git 提交和 push，工具不会自动提交。

```powershell
git add --pathspec-from-file=code/RSmol/aural_data_prepare/sync_files.txt
git diff --cached --stat
git commit -m "Add CPU lossless AURAL FLAC extraction and verification"
git push
```

服务器仓库根运行，直接使用已经确认有 PyArrow 的环境，不经过 vc：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8
python -B code/RSmol/aural_data_prepare/prepare.py
```

默认新输出 `/hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1`。可显式指定：

```bash
python -B code/RSmol/aural_data_prepare/prepare.py \
  --source-root /hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1 \
  --batch-size 64 --progress-every 50000
```

`--check-args` 只预览，不读数据或创建产物。进度按数据集和每 50,000 条输出 JSON，无逐文件刷屏。首次会完整校验输入 SHA，结束前再次完整校验输入；这是一次性 CPU 准备，不在 GPU 训练期间执行。

导出后可再次只读检查，verify-only 不需要 PyArrow、原 Parquet、模型或音频解码库：

```bash
python -B code/RSmol/aural_data_prepare/prepare.py --verify-only
```

## 数据与验收

- `audio/ab/<SHA256>.flac`：直接写出 `audio.bytes`，保持编码字节完全一致。按哈希分桶，不使用原始 ID 或 `audio.path` 创建文件名。只检查 FLAC STREAMINFO，不调用解码器。
- `metadata.jsonl`：每条原始记录一行。七个文本字段逐值原样保留，包括大小写、Unicode、换行、空 instruction；新增 dataset、sample_key、audio 文件描述及 origin。origin 保存原 Parquet 相对路径、文件内从 0 开始的行位置、原始 audio.path。每行保留原始 metadata 的 SHA-256。
- `audio_manifest.jsonl`：每份唯一编码音频的相对路径、SHA-256、bytes、16kHz/mono/16bit、样本数、头信息时长、引用次数；适合后续 staging 按唯一文件复制。
- `source_inventory.json`：三份完整输入清单、footer 行数、文件 SHA、原 Arrow schema metadata 的 Base64 原字节记录。
- `audit_report.json`：行数、来源、语言、重复音频引用、编码字节数、时长、保留的 CJK 回复诊断和验证范围。
- `.prepare_state.json`：输入与本工具代码的绑定，用于确认半成品归属。
- `manifest.json`：全部产物和摘要的完成标记，完整验收通过后最后写入。缺失此文件或核验失败均不可视为准备完成。

保留全部 165,396 条监督记录；按本地审计预期只物理存储 165,277 个不同 SHA 的音频文件，同字节音频共享文件，不删除不同问题/CoT/答案。音频正文约 12.6 GiB，另需文件系统及 metadata 空间。相同波形但不同编码不作语义去重。

HumanSpeech_en 的 `humanspeech_82824` 虽标为 en，回复实际是日语：本工具原样保留并计入 `cjk_response_rows_preserved`，不翻译、不清空、不删除。英文语言字段、非空 reasoning/response、唯一 sample_key 和已审计的 16kHz/mono/16bit FLAC 头是检查条件；异常会失败，不靠过滤完成。

正式验收会重新读取全部输出音频核对 bytes/SHA，核对所有 metadata 原序及 footer 位置覆盖、逐行 metadata 校验和、音频引用次数、无缺失/额外音频，再重新计算全部输入 Parquet SHA。成功打印 `AURAL_AUDIO_READY`；只读核验成功打印 `AURAL_AUDIO_VERIFIED`。任何失败返回 2；不生成成功完成标记。

## 中断与复用

中断后原命令可直接重跑：重新扫描 Parquet、重建轻量 metadata，校验并复用已完成音频；不依赖可能截断的进度行。`.partial` 音频只在绑定一致的本输出目录内重写。已完成但损坏的 FLAC 不覆盖，明确失败，需检查或改用新的输出目录。

完整数据集重复运行只读核验复用，不重写产物。输入快照或导出代码改变时，已有目录拒绝复用，应使用新的输出版本。未知非空目录、源与输出重叠、符号链接和并发写入拒绝；旁边的 `v1.lock` 是很小的内核锁文件，进程退出自动释放锁，不需要手动删除锁文件。

完整目录可以移动到计算节点，所有音频引用都是相对路径，之后 `--verify-only --output-dir <节点目录>` 可独立核验。此工具不执行 staging、不生成训练 tokens、不应用 `answer:`/CoT 模板；这部分由后续独立训练入口落实。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_aural_data_prepare.py
```

覆盖真实 Parquet 分批读取、完整原文/音频对应、重复音频不同监督保留、中断续跑、源与输出损坏、未知目录保护、锁、跨目录搬移、无 PyArrow 的 verify CLI 等。合成 FLAC 只有有效 STREAMINFO 和不透明测试载荷，不冒充波形可解码性；验收另导出三份本地真实数据的少量内嵌 FLAC。报告明确区分本地 CPU 验证与远程全量完成，均不进行音频解码。

本轮 Python 3.10/PyArrow 24 与 Python 3.13/PyArrow 26 两环境分别 14/14 通过、0 跳过，均另有三份真实数据各 3 条（合计 9 条）导出后全字段与音频字节完全一致；72 份实际输入 footer/schema 均满足本工具的严格格式检查。Windows 沙箱阻止测试临时目录访问，获准在沙箱外离线复验后通过；历史结果保留在 validation 报告。远程全量导出尚未执行。

## 后续：完整 CoT 训练文本视图和总长 1024 过滤

用户随后回传远程 `AURAL_AUDIO_READY`，165396 行/165277 唯一 FLAC 已全量准备成功。无需再次导出音频。新增独立 `text_view.py` 只读已完成资产的 metadata，不打开 FLAC、不依赖 PyArrow、不进行 staging 或 GPU 提交；需要当前训练环境已有的 `tokenizers`。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8
python -B code/RSmol/aural_data_prepare/text_view.py
```

默认从 `AURAL_prepared/v1` 生成旁边新目录 `AURAL_prepared/samsone356m_cot_text_1024_v1`。不会改动原 metadata、FLAC、已封存导出结果或旧训练入口。

规范化只用于派生训练字符串：弯引号转直引号、长破折号转带空格的 ` - `、省略号转 `...`，拉丁重音字母以 NFKD 去组合重音（例如 é→e、ñ→n），显式 ł→l；保留换行，将水平连续空白合为一个空格，去首尾空白、小写化。已发现的单个装饰 emoji 🎉 转为空格并在原文中保留；其它未处理的非 ASCII/控制字符明确失败，绝不任意删除后继续。原始所有字段保存在每行 `original`，可核对规范化前后内容。

response 含 CJK 的完整记录从本训练视图排除，写入 `excluded.jsonl`，原因 `non_english_response_cjk`；当前只有已核实的 `HumanSpeech_en:humanspeech_82824`。不翻译、不将日语删空后用剩余 CoT 训练，不删除原资产。空 instruction 合法，transcript 不作为输入或目标。

输入为原生音频50位置及两SEP＋规范化 instruction＋精确 ` answer: `；模型完整生成 `<think>{reasoning}</think><answer>{response}</answer>` 加一次 EOS0。标签为普通文本、不扩词表，全部 token 严格映射原34111词表。prompt 与 target 分别 tokenize，再拼接，保持原生边界；只有完整 target（含起止标签及EOS）对应 response_mask=1。

过滤长度 = **52＋prompt实际tokens＋完整target实际tokens（含EOS）**。严格大于1024排除，1024恰好保留；padding不计数，不截断任何字段或CoT。库内重复音频对应的不同监督行仍保留。本地当前全量文本实测预计仅排除上述1条，长度超限0条，最终165395行；远程结果以 `AURAL_TEXT_READY` 为准。

产物为 `train.jsonl`（原文、规范化文本、原生token IDs、loss mask、长度、相对音频引用）、`offsets.u64`（每行随机读取起止偏移）、`excluded.jsonl`、`staging_audio.jsonl`（保留行实际引用的唯一音频与引用数）、report及最后发布的manifest。后续训练直接消费已保存token IDs，不能再套旧ASCII规范化或旧500token上限；新训练forward和生成协议也须显式采用本视图合同。

构建前后只校验小型资产metadata文件与manifest的摘要，不重复读13GiB音频；原始音频完整性已由独立导出阶段验证。重复运行同命令会只读校验并复用已完成视图；中断可重跑重新构建文本，已有音频无任何复制或写入。新规则/1024上限/tokenizer代码与输入摘要均绑定进manifest，改变规则需新目录。
