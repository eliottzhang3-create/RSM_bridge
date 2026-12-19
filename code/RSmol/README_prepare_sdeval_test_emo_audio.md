# SD-Eval test-emo：CPU 音频准备

本阶段只准备音频，供两个模型共用同一份输入。无Torch/CUDA导入、模型加载、GPU提交、联网或API调用。

固定的后续评测目标（本工具不读取这些checkpoint）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_20261218_003639208904676/formal/checkpoints/model--step-3879.ckpt
```

## 复用已经完成的审计

默认直接读取用户回传的成功审计：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/audit_reports/test_emo_20261219_225704
```

该审计已实际完成1289/1289，RAVDESS80、JL-Corpus384、MEAD825，无错误；音频1.0667～10.4107秒。原编码采样率48k/44.1k，MEAD为双声道。无需重新审计、下载或扫描全部镜像目录。

准入固定原审计脚本SHA256：
`eeba4cc9ebf8367fd8d3ab0f3a780734daed6da9819ffb01d813f846b037a874`。
固定本次metadata SHA256：
`feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac`。

检查完整AUDIT_READY状态/配额、summary绑定的records SHA、每行原metadata摘要/顺序、录音locator及容器size/mtime；提取时再查指定录音encoded SHA。hpc_stor03/cloudstorfs挂载路径通过原root下相对路径重新定位，不比较跨节点inode/device。实际内容/容器stat变化仍拒绝。

旧审计的`metadata_origin_verified=false`和第三方镜像与原发布字节等价`NOT_PROVEN`原样保留。此工具绑定用户已经审计的固定metadata；本轮不联网冒称额外官方验证。

## 音频处理

| 来源 | 操作 | 预期数量 |
| --- | --- | ---: |
| RAVDESS | 直接引用`1/audios/`原WAV，原文件只读 | 80 |
| JL-Corpus | 按审计的Parquet row/index取audio.bytes，原编码逐字节提取，不重新编码 | 384 |
| MEAD | 只读指定演员TAR成员，以原审计相同FFmpeg命令解码，写入FLOAT FP32 WAV | 825 |

MEAD输出保留48k采样率和双声道；不先转16k/mono，不裁剪/补零/归一化/降噪，不写PCM16，也不以FLAC量化浮点样本。每条WAV回读后必须与旧审计的FP32解码hash、帧数、采样率、声道完全一致。JL原编码与RAVDESS原文件也复核这些指标。原M4A只有一份临时副本，用后删除，不整体解包TAR。

16k逐声道重采样→mono→原生30秒右补零，留给未来Samsone前端`audio.py`统一执行。该顺序与训练/既有评测保持。

## 本地同步

在Windows本地仓库根，由用户审阅执行：

```powershell
git add -- code/RSmol/audit_sdeval_test_emo.py code/RSmol/prepare_sdeval_test_emo_audio.py code/RSmol/README_prepare_sdeval_test_emo_audio.md tests/test_sdeval_test_emo_audio_prepare.py audit_reports/sdeval_test_emo_audio_prepare_validation.json
git add -p -- RM.md
git diff --cached --stat
git commit -m "Prepare audited SD-Eval test-emo audio on CPU"
git push
```

RM只选择本次新增记录，其余会话修改保持；以上命令未由助手代为执行。

## 远程执行

直接在已具备CPU解码依赖的远程终端运行，无需vc/GPU，也无需API Key。沿用已完成审计的`mellow_c8204d8`和FFmpeg/ffprobe 4.2.9。依赖不足会明确失败，不自动安装/升级共享环境。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
conda activate mellow_c8204d8

python -B -u code/RSmol/prepare_sdeval_test_emo_audio.py prepare \
  --root /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval \
  --audit-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/audit_reports/test_emo_20261219_225704 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/prepared/test_emo_audio_v1
```

随后独立复核（仅NumPy/SoundFile读取最终音频与已封存provenance，不读Parquet/TAR、不调用FFmpeg）：

```bash
python -B -u code/RSmol/prepare_sdeval_test_emo_audio.py verify \
  --root /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/prepared/test_emo_audio_v1

cat /hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/prepared/test_emo_audio_v1/prepare_report.json
```

纯预览不读取资产、不导入音频依赖：

```bash
python -B code/RSmol/prepare_sdeval_test_emo_audio.py --check-args
```

`--ffmpeg`/`--ffprobe`可显式指定原审计所用二进制路径；首行版本必须与旧审计一致，且每条实际解码样本hash仍须一致，不允许放宽误差来通过。

## 输出、恢复和完成标准

默认新目录`data/SDeval/prepared/test_emo_audio_v1/`，不覆盖`1/2/3`或审计目录。包含：

- `audio/JL-Corpus/`：384份原编码音频；按实际WAV或FLAC类型保留扩展名。
- `audio/MEAD/`：825份FLOAT WAV。
- `inputs.jsonl`：原始1289条顺序，含原ID/转写/info/五参考/官方路径、来源定位和最终音频相对路径及SHA。后续模型输入不得读取转写/标签/参考答案。
- `manifest.json`：AUDIO_READY、计数、来源/metadata/代码binding、inputs SHA及seal。
- `prepare_report.json`：完成统计、1289条独立回读结果、源数据保持和下一步说明。
- `provenance/`：原始metadata与审计summary/records字节副本。
- `.state.json`/`progress.jsonl`：同身份恢复；锁防止并发写。

**AUDIO_READY + rows1289 + counts80/384/825 + verify的AUDIO_VERIFIED** 才表示音频准备完成。RAVDESS原目录仍需保留。该结果不能记作任何checkpoint推理或SD-Eval评分成功。

中断后保留原目录，重跑同一`prepare`命令。逐条先发布音频、回读验证，再fsync journal。已完成行复核后复用；未完成末尾journal先备份再恢复，完整坏行/错身份/坏音频拒绝。崩溃留下的已发布孤儿文件只验证复用，不盲目覆盖；`.partial`先备份。已完整完成时重跑只核验结果，零新转换。源码变化后使用新输出目录，不能混写已有输出。

仅核输入容器size/mtime与被提取的编码SHA，不声称对所有大TAR做全字节哈希。音频准备不需要权重、训练数据、训练staging或API联网。

## 本地验证边界

测试执行真实PyArrow Parquet读写、TAR成员定位和磁盘WAV往返，并覆盖完整1289条合成控制流、样本/顺序/字节保持、中断恢复、进程锁、坏记录/路径/来源/音频/版本拒绝、挂载根搬迁。SoundFile接口使用独立PCM16/FLOAT RIFF测试读写器，FFmpeg/ffprobe使用显式M4A→双声道FP32样本夹具；没有把替身当成生产AAC或libsndfile验证。本机权限阻挡原音频依赖，未改共享环境/安装依赖。

在具备NumPy/PyArrow的环境可手动运行测试（不是转换前置条件）：

```bash
python -B tests/test_sdeval_test_emo_audio_prepare.py
```

最终本地 **24/24通过、0跳过**，稳定源码下43.209秒（测试主体42.672秒），Python3.10语法与三个实际CLI预览/help通过。实际服务器M4A→FLOAT WAV结果须由上述prepare/verify给出。具体本地验收与限制记录于`audit_reports/sdeval_test_emo_audio_prepare_validation.json`。
