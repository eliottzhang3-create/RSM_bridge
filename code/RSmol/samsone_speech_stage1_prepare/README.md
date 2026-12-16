# Samsone356M Speech Stage 1：CPU 准入统计与固定训练清单

本地 Windows 维护代码，经用户 GitHub 同步，远程 Linux 持有生产数据并运行。本工具只审计和生成数据清单：不安装依赖、不联网、不解码波形、不复制/切音频、不生成 tar、不加载模型、不提交 GPU，不修改原数据或旧训练代码。使用已有 PyArrow 和 tokenizers。

## 同步和执行

本地用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_speech_stage1_prepare/sync_files.txt
git diff --cached --stat
git commit -m "Add CPU speech Stage 1 admission and fixed training manifests"
git push
```

服务器仓库根先执行审计：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py audit
```

默认输入均来自前次已盘点资产：

| 参数 | 默认路径 |
|---|---|
| `--swbd-root` | `/hpc_stor03/public/shared/data/asr/rawdata/SWBD1` |
| `--para-metadata` | `/hpc_stor03/sjtu_home/jinwei.zhang/data/Para/data` |
| `--emilia-root` | `/hpc_stor03/public/shared/data/tts/Emilia_Dataset/raw` |
| `--daily-root` | `/hpc_stor03/public/shared/data/tts/dailytalk` |
| `--output-dir` | `/hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v1` |

若各库合格池足额且没有未处理标记/字符，结束打印 `STAGE1_AUDIT_READY`，退出0。随后生成固定训练清单：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py build
```

成功打印 `STAGE1_MANIFEST_READY`。完整检查产物摘要：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py verify
```

已有审计遇到样本不足/未知转写标记时打印 `STAGE1_AUDIT_REVIEW`，退出3，报告仍完整保留，build会拒绝。其它异常打印FAILED，退出2。此时先回传最终事件及report诊断，不默认放宽规则、重复补SWBD或降低配额。不同输入/规则/源码需新输出目录。中断可原命令重跑，重新构建本目录候选SQLite/partial文件，不修改任何输入；完成后重复同命令只读校验复用。内核锁随退出释放，不需手动删锁。

需要精简诊断时运行以下命令，只输出汇总和最多6条blocking样例，不打印全量排除记录：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py report
```

输出简洁：每任务汇总、每10万条metadata进度、每1万份被检查的Para音频进度及最终事件，不逐文件打印。磁盘需为SQLite候选库、原文/token清单和临时文件预留空间，建议至少20GiB；本阶段没有独立音频副本。

## 固定样本语义

SWBD：音频片段→25个用户ASR_PROMPTS随机固定一个→完整转写＋EOS。ParaSpeechCaps：音频→25个用户PARALINGUISTIC_PROMPTS随机固定一个→第一条有效text_description＋EOS。DailyTalk：**audio_t＋`respond. answer: `→同对话text_t+1＋EOS**，不加入任何历史、当前轮转写、目标音频或情绪标签。

模板在prompts.py逐字保存，已含` answer: `，不重复追加，不加入CoT/answer标签。prompt_id由SHA256(seed,task,candidate_key)%25固定；默认seed1234，不依赖Python哈希或运行时随机选择，build/resume不改变。文本采用既有english_ascii_surface_v1，原文和规范化文本同时保存；原49152 tokenizer/config与34111 prune map LF SHA严格核对，不扩词表、不截文本。输入与目标分别分词，target＋一次EOS0 mask1，输入/音频/padding不监督。

所有模型输入prompt和监督target都在本CPU准备阶段强制小写，再做分词、prune映射和长度检查，并显式断言小写。保留的`original`/`original_target`可以含大写，仅用于溯源，禁止作为训练标签重新读取；训练直接用已保存token IDs，不再在线清洗或分词。

长度=**52（两SEP＋audio50）＋prompt tokens＋完整答案tokens含EOS**；恰好1024保留，超过排除。字符/特殊分隔符/裁剪词表异常作为blocking排除写诊断，不靠删掉异常后悄悄填配额。

## 各来源准入与采样

**SWBD**：读取`transcriptions/swb_ms98_transcriptions/**/*-trans.text`，不把word级文件当segment。ID精确映射`audio/swb1/swNNNN_a/b.wav`分声道WAV，核mono、PCM头、数据字节范围、合法起止区间。秒数按Decimal×原采样率ROUND_HALF_UP转帧，末帧不包含。超过30秒排除，不裁前30秒保留整句；已知sw2289/4361/4379排除，其它缺失同样报告。保留uh-huh、um等正常词汇；删除独立silence/noise/vocalized-noise/laughter及aside标记，`[laughter-word]→word`，嵌在词里的未说出片段括注删除，原转写完整保留。无法解释的独立方括号/替代词标记不猜测，写blocking排除等待复核。纯非词汇片段排除。最终合格池固定SHA随机顺序无放回取240000。

**ParaSpeechCaps**：全量扫描train_scaled两份Parquet的metadata与文本，不读取dev/holdout/test/train_base。只接受Emilia英文路径和0<duration≤30，原list描述保留、第一条非空描述作target。全量候选文本检查后，按固定SHA随机顺序访问音频，直到120000条通过音频准入；音频缺失/超长/头异常等明确排除并取下一候选，原quota不足则停止build。报告区分metadata合格数、实际音频检查数和音频合格数，不冒充全部92万音频已检查。MP3只解析ID3/MPEG/Xing帧信息及可用编码delay/padding，不能确定时长则排除，不用文件大小/估计码率代替真实时长；无delay信息时采用包含编码padding的保守时长。与metadata时长差>0.25秒也单列排除，不默认为正确。支持普通MPEG Layer III；未知容器/编码不强行通过。

**DailyTalk**：读公共库metadata.json，按对话键和实际轮次数字排序，忽略声明turn；每段最后一轮不能作输入，第一轮不能作target。不跨对话、不接受轮次缺口/同一说话人直接相接或非法speaker/dialog_idx。输入WAV头≤30秒，使用**目标回复**的情绪分组；no emotion/noemotion统一neutral。所有happiness及其它明确情绪合法pair各4次，neutral补齐40000。neutral按固定随机完整轮遍历再补余数，无限循环只发生在预算明确需要重复的neutral，不重复补SWBD/Para。回复pair变少后情绪数量重算，不能继续硬编码3856/951或neutral20772。

最终为240000+120000+40000=400000次训练抽样。每个重复有唯一draw_id与occurrence，保留candidate_key和原始对齐；全局固定SHA打乱三任务后编号。数据集只生成一次固定抽样清单，训练1epoch遍历清单一次；GBS128时3125更新，ceil5%warmup157更新。

## 输出和后续接口

- `audit_manifest.json`、`audit_report.json`：审计绑定/是否可build/合格池/原因/时长/长度/情绪分布。
- `candidates.sqlite`：磁盘候选库，避免将92万条完整对象驻留内存。每行保存固定prompt、真实tokens/mask、original、音频或待查元数据。
- `excluded.jsonl`：所有明确排除及blocking状态，原文/文件/行/原因保留。
- `audio_headers.jsonl`：实际访问过的音频源stat及头信息。未计算音频正文全文件SHA，不声称已验证解码可用性。
- `roots.json`：源根路径提示；训练数据中使用root标签＋relative_path，避免挂载别名造成身份误判。
- `train.jsonl`、`offsets.u64`：400000次固定抽样、随机行索引、原文/规范化target/prompt_id/tokens/mask、音频对应。
- `audio_plan.jsonl`：逐唯一音频输入；SWBD为原录音＋精确start_frame/end_frame，不是整通电话。
- `staging_sources.jsonl`：逐唯一源文件及stat和引用数。当前byte预算为切SWBD前源录音，不应冒充切片后缓存大小。
- `sampling_report.json`、`manifest.json`：最终计数、模板和回复情绪分布、源唯一数；完成manifest最后写入。

本轮不切SWBD、不复制音频、不训练。下步才依据audio_plan物化SWBD短音频/准备节点staging，训练器必须处理segment边界或使用物化后的短音频，禁止整通录音配一句转写。新的Stage1训练器还需接1024上限/GBS128/新LR日程/AdamW betas/dropout0/梯度clip1，旧S2-only训练入口不能仅换data-dir。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_speech_stage1_prepare.py
```

用真实PCM WAV、MPEG头及不透明合成payload、真实Parquet/SQLite/完整tokenizer跑生产audit/build/verify；合成MPEG不冒充真实可解码音频。测试覆盖固定配额/重复身份/无历史相邻轮/1024和30秒边界/缺失损坏/恢复锁/原数据保持，另读本地真实Para metadata样例。不访问远程资产，生产合格池和400000清单以用户回传为准。

本次最终14/14 CPU测试通过、0skip，约12.3秒；另有50条本地真实Para metadata及完整tokenizer检查通过。Windows沙箱对测试临时目录的已知访问限制下，经授权沙箱外离线验收；未安装依赖、未解码或使用GPU。报告为 `audit_reports/samsone_speech_stage1_prepare_validation.json`，含源码身份、既有AURAL/训练代码保持检查及历史结果。

## 已完成v1审计出现790条blocking：增量修复到新v2目录

用户真实远程审计结果：SWBD合格248591、Para metadata924651/检查音频120000/合格120000、DailyTalk合法文本pair21220（neutral16728/emotional4492）。预算足额，但SWBD未知标记778、DailyTalk连续`---`词表错误6/中文句号1/同speaker配对5，最终REVIEW，不能直接build。

新增 `repair.py` **不修改上述旧prepare.py或v1审计**。锁定其完整历史producer代码SHA及tokenizer，先核对旧审计产物与原metadata摘要，SQLite backup复制磁盘候选库到独立 `stage1_400k_v2`，仅重放旧excluded中的blocking行。复用既有120000个MP3头结果，不重开MP3、不重读全部Para行或解码音频；已有候选的原tokens/mask/prompt/音频选择逐值保持。会读取/复制大候选数据库并重核metadata摘要，所以仍有CPU/磁盘I/O，但不重做原5334秒的全库审计。需预留另一份候选数据库空间。

明确规则：`{coinage}`保留词；`[spoken/intended]`保留斜杠左侧实际发音及restart短横线；先解开可嵌套`[laughter-...]`再去掉未发音片段；`becau[se_1]-→becau-`、`401[K]-→401-`。剩余不明标记仍blocking。仅对原被阻断的目标，连续3个及更多ASCII短横线变` - `，中文句号U+3002变`.`，然后按原规则小写/规范化/编码；不改变原始文本。5条同speaker配对明确排除，原因`dailytalk_same_speaker_reply_reviewed_excluded`，不猜speaker/不强行改标签或配音频。新来源规则及父审计seal写入binding，修复恢复与保留排除逐条记录于repair_log.jsonl。

同步本包新sync清单后，只运行下面的修复命令，**不用再次audit**：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8
python -B code/RSmol/samsone_speech_stage1_prepare/repair.py
```

默认读取 `data/SamsoneSpeech/stage1_400k_v1`，新输出 `data/SamsoneSpeech/stage1_400k_v2`，可用`--source-dir`/`--output-dir`覆盖。成功事件STAGE1_AUDIT_READY后，**对v2目录**build/verify：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py build \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v2
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py verify \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v2
```

如仍REVIEW，读取新目录精简原因即可；此时不能强制build：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py report \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v2
```

修复输出不覆盖旧v1；未知producer、原metadata变化、旧审计产物篡改、恢复记录涉及的WAV stat改变均拒绝。重复同修复命令只读验证复用，半成品可重跑。build仍会核对最终选中源文件stat，继承MP3头检查不意味着跳过训练前源身份验证。新manifest与旧不兼容，不能在v1目录直接build或重新audit，也不能跳过修复的来源绑定。

本地最终21/21 CPU测试通过、零skip（31.603秒）：原14项回归＋7项增量修复，含原token逐值保持、MP3读取禁止、原审计字节/mtime保持、SQLite拷贝/中断恢复、未知producer/剩余未知标记拒绝、真实repair→build→verify CLI（禁止PyArrow和解码器导入）。另将用户回传的6条SWBD剩余样例与7条DailyTalk文字原文实际执行修复/分词全部通过，并确认5条同speaker。报告 `audit_reports/samsone_speech_stage1_repair_validation.json` 明确生产全量修复未运行；首次集成测试发现SQLite连接context未关闭导致Windows夹具清理失败，现已显式关闭并通过复验，历史说明保留。

## v2剩余12条：撇号/短横线边界补充，继续增量到v3（当前命令）

用户回传v2修复790条中恢复773（SWBD766、DailyTalk7）、明确排除5、剩余SWBD blocking12，MP3重新打开0，耗时171.62秒。此时仍REVIEW，不能build。12条实际均为合法部分词，其未发音括号紧邻撇号或restart短横线：`don'[t]-`、`-[it]'s`、`pro-[choice]-` 等。现在只移除未发音括号片段，保留已说出的内容和restart标记：`don'[t]-→don'-`、`-[it]'s→-'s`、`pro-[choice]-→pro-`、`-[pro-]choice→-choice`。不按意图补全成完整单词，不任意纠正原文中粘连词或词典索引；其它未知独立标记仍阻断。

当前repair.py额外接受已知v2 producer的精确SHA `d9311674c94cf31e05f9e04d69c0a5c947df317caf8c09e10316344f56bc8419`，同时校验其嵌入的v1祖先manifest，拒绝未知同形版本。v2候选库原样复制，**只重放剩余12条**；不重跑初次audit、不重放此前已恢复773条、不重扫MP3。旧v1/v2审计不写入。新的默认source/output已改为v2→v3，以上历史章节v1→v2仅说明前次流程。

同步后当前执行命令：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8
python -B code/RSmol/samsone_speech_stage1_prepare/repair.py \
  --source-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v2 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3
```

若最终STAGE1_AUDIT_READY，清单生成和核验均指向新v3目录：

```bash
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py build \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3
python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py verify \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3
```

12条用户原始转写保存为明确回归夹具 `tests/fixtures/speech_stage1_swbd_remaining12.json`，全部使用实际原tokenizer验证小写、精确未说出片段去除、完整目标/EOS和1024边界。额外v2→v3链测试验证只补剩余行、旧候选record字节保持、DailyTalk计数保持和后续生产build成功。远程全量v3结果仍待用户运行，不将本地文本测试写成生产审计完成。

当前最终23/23离线CPU测试通过、零skip（30.756秒），包含原14项及9项修复回归；用户12条实际文本全部映射通过，最大总长度117。原prepare/prompts/audio_info/AURAL等历史producer源码保持。v2→v3来源链测试的旧manifest为明确合成身份夹具，使用真实SQLite/生产函数；不冒充已经在服务器跑完v3。
