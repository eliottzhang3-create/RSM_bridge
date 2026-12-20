# Speech Stage2 / SD-Eval test-emo generation

独立生成路线，仅评测已经完成的两个 Speech Stage2 最终模型。本地 Windows 只改核心代码，经 GitHub 同步；权重、封存音频及 GPU 执行均在远程 Linux。本入口不训练、不调用 API、不产生 SD-Eval judge 分数。已有音频准备实现与训练实现保持不变。

## 固定目标与输入

| selector | 最终 checkpoint（前缀 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/`） | 恢复 |
| --- | --- | --- |
| `cot` | `samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt` | schema203，原生32层单遍 |
| `token_gate` | `samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_20261218_003639208904676/formal/checkpoints/model--step-3879.ckpt` | schema204，32物理/47逻辑，L14–28共两遍，各遍末共享标量门控 |

共用 `/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/prepared/test_emo_audio_v1`，只读封存清单及选中的 SoundFile 可读文件，不再解 TAR/Parquet，不运行 FFmpeg 或重新转换。RAVDESS80/JL384/MEAD825，共1289题，保留原顺序和全部ID。

固定音频 seal：`aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e`；metadata SHA：`feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac`。继续披露 metadata 独立官方来源尚未核实、镜像与原发布逐字节等价 `NOT_PROVEN`。`/hpc_stor03` 与 `/mnt/cloudstorfs` 是挂载别名，绑定根相对路径与内容SHA，不绑定跨节点inode；需要时给入口传 `--root /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/SDeval`。

发布参考固定为 `models/Samsone/samsone_356m_model_bf16.ckpt`，SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。仅用它构造模型及核冻结参数，随后 strict 覆盖最终 Stage2 全模型。先安装循环结构，再恢复已学 gate；不重置 gate，不重新加载 Stage1，不读训练 AURAL，不构造/恢复 optimizer、scheduler、训练 RNG 或游标。检查 route/schema、3879/[3,0]/3epochs、完整 recipe/165395行 geometry、合同摘要、完成 scheduler 元数据、全键shape/FP32有限值、冻结参照/摘要、具名参数库存、绑定head别名及加载后逐值相等。`torch.load(weights_only=True,mmap=True)` 仍需解析完整训练快照，SHA 仍读取整文件；不是只读取一个小权重文件。

## 生成协议

两个模型均 FP32、eval、inference_mode、batch1、seed1234、greedy argmax、无AMP/TF32/KV cache。精确 prompt 为 `think and respond. answer: `（结尾一个空格），原生 pruned BPE 为7tokens；完整 prefix 为 `[SEP][audio50][SEP][prompt7]`，共59位置。1024序列界限减去59得到最多965个新token，包含 think/answer正文、标签及EOS。仅首次 EOS0 或965预算终止，不在 `</answer>` 提前停止、不截取前100/256/512tokens、不因坏格式重新生成。

SoundFile FP32 → 每声道原生 Torchaudio sinc重采样16k → mono → 右补480000 → Whisper50/projector。超过30秒拒绝。生成函数仅接收音频路径，固定prompt在函数内部；transcript/info/五条reference不传模型。每题每模型只音频编码/投影一次，然后每个token重算完整LM前缀。无KV方案可能较慢，实际3090速度和显存尚待远程运行；不会自动缩短budget、降精度或跳题。

每次完整前向观察32/47层轨迹、0/2次gate融合、1次FinalNorm、无缓存和FP32有限logits。首题在同一正式作业内做独立三步公式参考、有/无观察器完整token/text一致和权重不变验证，复用同一音频prefix；不额外提交GPU smoke。跨模型比较 waveform/features/prompt token 指纹；两模型学习后的音频编码/投影嵌入允许不同。

固定解析规则：唯一、闭合且非空的 `<answer>…</answer>` 只取内部 `.strip()` 内容；缺失/重复/未闭合/空answer输出空字符串并保留分母。think/answer完整格式、EOS、预算耗尽另记。预算耗尽但已有合法闭合answer仍保留该reply。不修复、不从参考补写、不将think交给后续judge。

输出 `predictions_for_judge.json` 为 `{utt_id: final_reply}`，与[官方 llm_eval.py 的预测字典输入](https://github.com/AmphionTeam/SD-Eval/blob/main/llm_eval.py)一致。API中转站、密钥、CPU judge重试/评分是下一阶段，本实现无需 `openai` 或API key。

## 本地同步

在仓库根 PowerShell 执行。同步清单列出本次新增文件与运行必需的已有源代码/本地配置；不会暂存其他路径的删除。先审阅暂存差异再commit，不要顺手提交其他会话未完成内容。

```powershell
Set-Location C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git add --pathspec-from-file=code/RSmol/samsone_speech_sdeval_generation/sync_files.txt
git diff --cached --stat
git diff --cached --check
git commit -m "Add sealed SD-Eval emotion generation for final speech Stage2 models"
git push
```

## 远程检查与提交

原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、conda `mellow_c8204d8`、Transformers4.54.1。每个目标独立 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`。默认两条checkpoint、音频和输出已配置，无需复制长路径或手动改Python。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash -n code/RSmol/run_samsone_speech_sdeval_generation_3090.sh
bash -n code/RSmol/samsone_speech_sdeval_generation/run.sh
bash code/RSmol/run_samsone_speech_sdeval_generation_3090.sh all --check-args
```

`--check-args` 的 Python 路径只导入标准库，不读取权重/音频、不加载模型、不创建输出、不提交作业；Shell会激活已有conda。

正式提交两条命令，各提交一个单卡作业：

```bash
bash code/RSmol/run_samsone_speech_sdeval_generation_3090.sh cot
bash code/RSmol/run_samsone_speech_sdeval_generation_3090.sh token_gate
```

或者，用以下一条代替上述两条。不要同时重复提交：

```bash
bash code/RSmol/run_samsone_speech_sdeval_generation_3090.sh all
```

正式提交自动先在独立CPU子进程审计音频、严格加载对应模型并检查prompt；全部CPU子进程结束、释放模型后才调用vc。`all` 中某目标预检或提交失败不阻止另一目标，总返回码非零；失败详情在submission报告。CPU节点需能读取发布和目标checkpoint并具有足够内存。提交命令成功仅表示vc接收，作业结果看生成report。

仅CPU预检、不提交GPU：

```bash
bash code/RSmol/run_samsone_speech_sdeval_generation_3090.sh all --preflight-only
```

节点开始时优先保留 `CUDA_VISIBLE_DEVICES`，缺失时可使用调度器 `GPU_DEVICE_ORDINAL`；这一步在导入Torch前完成。两者都没有时保留容器已有的GPU隔离，不要求调度器一定设置这两个变量，也不将宿主 `NVIDIA_VISIBLE_DEVICES` 编号复制为容器CUDA编号。随后在加载模型前检查真实 `torch.cuda.is_available()` 和 `device_count()==1`，使用容器内逻辑设备 `cuda:0`；零卡或多卡会带环境/设备数量诊断失败，不猜宿主卡号。日志先输出 `GPU_SELECTION`、通过后输出 `GPU_BINDING`，绑定信息写入 `model_audit.json`。节点重新校验CPU封存的checkpoint/代码/资产/环境/数据身份，避免排队期间代码变化。运行期间不要更新这一checkout里的代码；需要继续其他开发请用独立checkout。

若旧版作业报 `expected exactly one scheduler allocated GPU in CUDA_VISIBLE_DEVICES or GPU_DEVICE_ORDINAL`，该错误发生在加载配置、模型和创建生成输出之前，无需重新转换音频或删除输出。同步本修复后，从上面的 `cot` / `token_gate`（或 `all`）提交入口重新提交，以生成绑定当前代码的新CPU配置；不要直接复用旧日志中的worker配置，否则会被源码身份校验拒绝。

## 输出与续跑

默认输出根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone_speech_sdeval_generation_fp32_step3879_v1`。

每模型在 `<cot或token_gate>/<各自formal源run>/step-3879/test-emo/` 下生成：

- `run_config.json`：模型/data/code/protocol/assets/environment绑定。
- `model_audit.json`：最终权重恢复和架构审计。
- `raw_generations.jsonl`：每题校验和记录，完整CoT文本、pruned及原始tokenIDs、stop/格式状态、输入指纹和耗时。
- `progress.json`：完成数量；`failure.json` 仅失败时存在。
- `predictions_for_judge.json`：完整1289条最终reply，异常为空值仍保留ID。
- `generation_report.json`：完整执行/覆盖报告。`GENERATION_PASS` 不表示回答质量合格或已完成judge。

提交报告和JOB日志在远程 `code/RSmol/log/samsone_speech_sdeval_generation/`；跨模型公共输入指纹在输出根 `shared_inputs/<seal>/`。两条目标共2578次正式逐题生成，首题另有观察器控制计算。

中断后重复相同目标命令即可：持进程锁、逐行append/flush/fsync/checksum，恢复时备份并移除没有换行提交标志的尾部；完整行损坏、换模型/数据/代码/参数/环境均拒绝混写。只补缺失的连续后缀，不重跑坏格式答案。已完成目录重新运行会核验并重导出，新增生成数为0（仍会做数据及模型准入）。需要新协议实验请用新的 `--output-root`，保留旧结果。

## 本地验证范围

`tests/validate_samsone_speech_sdeval_generation.py` 使用已有依赖做离线CPU验证。真实小native32/47门控模型、独立逐遍公式/eager/SDPA、已更新权重的producer模型载荷、完整BPE、965-token边界和真实native组合函数；最终3879元数据、发布构造、音频IO/features以及全2578题生成/提交接口均为明确夹具，不冒称远程生产实测。已有SoundFile文件本机权限拒绝，未改原前端来绕过；Bash是否可启动以validation报告为准。

```powershell
python -B tests/validate_samsone_speech_sdeval_generation.py --dependency-dir .hrm_test_runtime/Lib/site-packages
```

本机缺少生产checkpoint/数据及CUDA，因此最终显存、耗时、真实回答和SD-Eval分数均需远程作业完成后确认。
