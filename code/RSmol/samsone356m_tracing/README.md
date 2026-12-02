# Samsone-356M：32层文本基座静音恢复 tracing

从 `samsone_analysis` 复制隔离，只提供 MMAR、MMAU、ReasonAQA 三项 tracing。
完整模型使用远程 `models/Samsone/samsone_356m_model_bf16.ckpt`；32个文本block均执行，
不训练、不改循环结构。原134M训练、评测、分析入口及其输出保持独立。

## 模型和离线资产

- 原生 Samsone356M / SmolLM2-360M：32层、hidden960、MLP2560、15 attention heads / 5 KV heads、
  RoPE100000、原epsilon、tied embedding/head；Whisper-tiny及pooler、384→960→960 projector、学习SEP全部从完整checkpoint严格恢复。
- 先在CPU核对全部keys/shape/浮点类型/finite/绑定别名和加载值，再转全模型BF16驻留与前向。
  eval / inference_mode、无AMP、TF32关闭、seed1234；不创建optimizer或训练状态。
- `assets/smollm2-360m/` 随Git提供官方配置值及完整tokenizer，不需要另下载360M基础权重。
  两个tokenizer文件的原始Git blob ID与官方360M资产目录一致；来源、字节数和SHA见 `upstream_assets.json`。
  自定义 `--text-model-dir` 仍需32层/960维配置、完整BPE/normalizer/pre-tokenizer和49152词表/特殊ID一致。
  逐项重建并核对原34111裁剪映射。Whisper两个配置复用现有 `samsone_stage1/assets/whisper-tiny/`。
- 使用已有 `mellow_c8204d8`，无自动安装/升级依赖；音频继续明确使用SoundFile和torchaudio tensor resample，无TorchCodec/FFmpeg。

## 输入、筛选和干预

原音频各声道重采样16k后mono，首30秒或右补零至480000，Whisper输出50个音频token。
公开原生API实际prefix为 `[SEP][audio50][SEP][动态文本]`，文本从位置52开始。
完整原问题和原序选项经过原生lowercase/ASCII/空白/重复符号规范化，精确追加 ` answer: `。
不使用Mizar的旧token IDs、PAD17、prompt256或题面EOT。

三个原题池只作为原题面/选项/GT/音频引用来源，重新使用356M分词和推理：

| 任务 | 默认source manifest | 选择 |
|---|---|---|
| MMAR | `data/mizar_mmar1000_letters_eot_v1/manifest.json` | 全1000题筛选，全部合格题 |
| MMAU | `data/mizar_mmau1000_letters_eot_v1/manifest.json` | 全1000题筛选，全部合格题 |
| ReasonAQA | `data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json` | 原固定5000池，seed1234全局打乱顺序前500合格题，再按原池顺序排列 |

上述路径相对于 `/hpc_stor03/sjtu_home/jinwei.zhang/`。可用 `--source-manifest` 覆盖实际路径。
ReasonAQA不能传已筛选的500题清单，不重抽另一个5000池。
356M重新筛选，不读取134M筛选分数或隐藏状态；两模型的合格子集可能不同。
MMAU保留perception331/semantic230/reasoning439；MMAR保留Signal43/Perception404/Semantic412/Cultural141。
原空选项保留null槽且不参与argmax，原未映射GT保留完整分母并在筛选中记unmapped_gold。

读取 `answer: ` 后裸小写字母，ReasonAQA yes/no保留原yes/no候选；每个候选必须为一个保留的普通token。
完整34111词表FP32 log_softmax后取值，FP64 exp得到概率，不在候选间重新归一化。
合格条件：clean正确、静音错误、正确答案Pclean>Psilence。
ReasonAQA不足500时保留证据并以 `INSUFFICIENT_QUALIFYING` 非零退出；MMAU/MMAR零合格题为 `NO_QUALIFYING`。

静音由480000个零样本经过同一frontend/Whisper/projector得到，只替换prefix的50个音频位置，
SEP和文本保持。不是直接把音频embedding置零。
每题保存全部 `[32,T_i,960]` 原始BF16 post-block文本状态（最终norm前、无池化）。
对每层1～32，从同一个静音prefix独立重跑完整32层，只将目标block输出的全部文本位置换成clean状态，
其余位置保留corrupted运行结果，不累计patch、不跳层、不生成答案。

每rank同作业内检查无cache和原生cache prefill logits相等、capture不改logits、重复capture一致、
layer0等于静音、最后一层恢复等于clean；每个已选题的layer32再检查完整词表raw logits逐值相同。
派生FP64 exp比较沿用8ULP，raw logits/状态不放宽。

RR逐题计算 `(Ppatched-Psilence)/(Pclean-Psilence)`，不加epsilon、不clip，等题权平均。
保存中位数/分位数、2000次按题bootstrap95%CI、总体和原分组、负值/>1计数、多个gap阈值敏感性。
最后一层恢复是readout正对照；条件子集曲线不能代替完整benchmark准确率。

## 本地Git同步

在本地仓库根PowerShell执行，审阅暂存清单后由用户提交推送：

```powershell
git add -A --pathspec-from-file=code/RSmol/samsone356m_tracing/git_add_paths.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M 32-layer tracing"
git push
```

清单包含实际共享依赖、三个新入口、测试、报告和RM；不包含权重、数据、环境或输出。

## 远程提交

在远程仓库根执行。每条入口仅提交一个4×3090作业，CPU环境/模型配置/分词/原题池准入通过后才调用vc；
完整生产checkpoint加载与真实BF16控制在分配到的节点执行。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_mmar_tracing_4gpu_3090.sh
bash code/RSmol/run_samsone356m_mmau_tracing_4gpu_3090.sh
bash code/RSmol/run_samsone356m_reasonaqa_tracing500_4gpu_3090.sh
```

资源均为 `pdgpu-3090 / 4GPU / 32CPU / 128G / 1node`，复用原镜像及已有环境。
四个独立进程各看一张scheduler可见GPU、各加载完整模型，Gloo仅用于阶段/结果同步，不包装训练DDP。
每层四rank全部完成后再切下一层，无独立GPU smoke作业。

仅预览参数和vc资源，不读取资产或提交：

```bash
bash code/RSmol/run_samsone356m_mmar_tracing_4gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_mmau_tracing_4gpu_3090.sh --check-args
bash code/RSmol/run_samsone356m_reasonaqa_tracing500_4gpu_3090.sh --check-args
```

可先只筛选，再沿用同样的manifest/output继续32层patch：

```bash
bash code/RSmol/run_samsone356m_reasonaqa_tracing500_4gpu_3090.sh --stage select
# 上个作业完成后，去掉stage参数续跑
bash code/RSmol/run_samsone356m_reasonaqa_tracing500_4gpu_3090.sh
```

`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--source-manifest`、`--manifest`、`--output-dir` 支持明确覆盖。
输入manifest必须位于输出目录外。`SAMSONE_CONDA_ENV` 可选择已有环境；不自动改共享训练环境。
如果原manifest已在默认路径，无须重新准备原Mizar题池。

## 输出和续跑

默认输出根为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/` 下：

```text
samsone356m_tracing_mmar_native_bf16_32layers_4gpu3090_v1/
samsone356m_tracing_mmau_native_bf16_32layers_4gpu3090_v1/
samsone356m_tracing_reasonaqa_native_bf16_32layers_4gpu3090_v1/
```

四卡版本使用独立manifest及输出身份；旧八卡输出不能直接作为四卡续跑目录。

对应native manifest在 `/hpc_stor03/sjtu_home/jinwei.zhang/data/<同名目录>/manifest.json`。
提交日志及submission report在远程仓库 `code/RSmol/log/samsone356m_tracing/`；各实验的 `torchrun.log` 保存模型运行日志。

主要产物：`analysis_report.json`、`run_config.json`、`screening.jsonl`、`selection.json`、
每rank原始journal/模型审计/controls/progress、32份 `patch_XX.jsonl` 和 `rr_XX.jsonl`、
`restoration.csv`、`probabilities.csv`、`gap_sensitivity.csv`、`rr_matrix.npy (N×32)`、`row_map.json`，
以及总体/分组RR曲线、逐题热图、概率图各PNG+SVG。
matplotlib缺失时数值仍完整保存，报告明确plots.UNAVAILABLE，不自动安装；之后可在已有绘图环境重画。

```bash
bash code/RSmol/samsone356m_tracing/run.sh plot --method tracing --task mmar
bash code/RSmol/samsone356m_tracing/run.sh plot --method tracing --task mmau
bash code/RSmol/samsone356m_tracing/run.sh plot --method tracing --task reasonaqa
```

中断后在旧作业已停止的前提下，重提同一命令、同一参数与目录即可补剩余逐题行；
不重新生成已完成screening/patch行，但各rank仍加载模型并执行必要controls/缓存复核。
逐题fsync、原子tensor写入、SHA身份、输出锁、partial尾先备份后恢复、完整坏行/重复/错分片/
进度超前/缓存损坏/不同模型代码环境混用拒绝，均沿用母本。
不要用新权重或新配置写入旧输出目录；新的独立重复实验同时指定新的manifest及output。

每题原始状态占用 `32*T_i*960*2` bytes，同T约为134M的1.78倍。
T=256时每题15MiB，500题7.32GiB，1000题14.65GiB；不含prefix、序列化和其它文件。
ReasonAQA筛选保存全部合格题状态，可能多于最终500题。CPU一次读入本rank已选状态，跨32层复用。

## 验证边界

本地验收入口 `tests/validate_samsone356m_tracing.py`，结果在
`audit_reports/samsone356m_tracing_validation.json`。
测试包含真实CPU BF16 32层小Llama、独立patch参考、实际960维15:5 GQA/projector短前向、
完整生产32层配置meta库存、原生完整模型小夹具strict保存重载、真实完整官方tokenizer、
实际四进程Gloo筛选/32层patch/中断及恢复/空rank、三个真实Bash入口和原stage1/完整eval回归。
模型测试中的tiny encoder/features/tokenizer及四进程模型/CUDA为明确夹具；原stage1另测真实音频前端。
现有本地torchaudio未用native扩展的ABI适配仅测试进程，生产入口没有适配。
CPU通过不代表远程生产checkpoint、3090 CUDA BF16或真实曲线已PASS。
最终以远程 `analysis_report.json` 的完整覆盖和状态为依据，`SUBMITTED`仅表示提交成功。
