本工具只审计 SD-Eval 的 test-emo，不做模型推理或 LLM 评分。

输入为远程 `/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/` 下：

- `test-emo.json`：完整1289条官方清单；不使用镜像自带split或标签替换。
- `1/`：RAVDESS WAV，按完整原始文件名精确匹配。
- `2/`：JL-Corpus Parquet，按原始index匹配并读取内嵌audio.bytes。
- `3/MEAD/<actor>/audio.tar`：按actor/emotion/level/clip匹配M4A成员。

审计脚本已位于本地仓库 `code/RSmol/audit_sdeval_test_emo.py`，运行说明为 `code/RSmol/README_audit_sdeval_test_emo.md`。按原有GitHub流程审阅并同步这两个文件；本次未自动暂存、commit或push。

本地仓库根的精确同步命令（由用户执行）：

```powershell
git add -- code/RSmol/audit_sdeval_test_emo.py code/RSmol/README_audit_sdeval_test_emo.md
git diff --cached --stat
git commit -m "Add standalone SD-Eval test-emo audio audit"
git push
```

远程在RSLAM仓库根运行：

```bash
git pull --ff-only
conda activate mellow_c8204d8
python -c 'import numpy, soundfile, pyarrow; print("Python audio/Parquet dependencies OK")'
command -v ffmpeg
command -v ffprobe
```

以上三类依赖均正常后，执行：

```bash
audit_dir="/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval/audit_reports/test_emo_$(date +%Y%m%d_%H%M%S)"
python -B -u code/RSmol/audit_sdeval_test_emo.py --output-dir "$audit_dir"
cat "$audit_dir/summary.json"
```

请回传summary.json全文。缺依赖时先回传错误，不需要自行升级共享训练环境。FFmpeg已存在但不在PATH时可传 `--ffmpeg /absolute/path/ffmpeg --ffprobe /absolute/path/ffprobe`。

报告目录必须全新，已有目录拒绝覆盖。原始metadata/WAV/Parquet/TAR只读；临时M4A副本仅在本次报告目录中创建，解码后删除，不整体解包TAR、不生成持久WAV、不下载或联网、不加载模型、不提交作业、不调用API。

输出：

- `summary.json`：状态、来源数量、采样率/声道/时长统计、依赖版本、metadata SHA256、问题摘要。
- `records.jsonl`：按原metadata顺序的完整逐条匹配位置与解码审计；成功录音有原编码SHA和解码FP32 SHA。
- `issues.jsonl`：缺失、重复、损坏、全零、超过30秒等问题。

`AUDIT_READY` 要求全部1289条都通过；`REVIEW_REQUIRED` 或 `FAILED` 时先解决具体问题。音频超过30秒会报错，不在审计中静默裁短。`AUDIT_READY` 仍不等于模型评测完成，MEAD后续还需按已验证映射转换成模型可读音频。

工具校验本地metadata结构、样本数和路径并记录SHA；默认不联网独立核对官方metadata字节。可用 `--expected-metadata-sha256` 提供独立核实的官方SHA。也不声称第三方镜像与原发布录音字节相等。记录的容器身份为size/mtime及指定录音的编码SHA，未完整哈希每个大TAR。

本地验证：Python3.10语法、CLI help和16项合成流程检查通过。实际使用了stdlib WAV/TAR和NumPy PCM；SoundFile、PyArrow、FFmpeg接口为明确测试夹具。未验证服务器上的真实媒体解码或生产模型。

后续模型目标固定为Stage2 CoT step3879：

`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt`
