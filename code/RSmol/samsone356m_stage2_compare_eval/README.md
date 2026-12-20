# Samsone356M Stage 2：MeSH 与原生 baseline 的三项评测

本目录是独立评测实现。两个 Stage 2 最终 checkpoint 各运行 MMAR1000、MMAU test-mini1000、ADQA eval3000，共六个单3090任务。训练代码与旧评测目录保持不变。本地仅修改核心代码，用户通过 GitHub 同步，权重、数据与实际执行均在远程 Linux。

## 固定模型

MeSH（schema454 / MESH_STAGE2）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184/formal/checkpoints/model--step-4264.ckpt
```

Baseline（schema455 / NONLOOP_STAGE2）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/formal_20261219_185111308657375/formal/checkpoints/model--step-4264.ckpt
```

MeSH 使用训练包的原 `MeshDecoder`：L1–13 → 共享L14–28两遍 → L29–32 → FinalNorm/head，32物理层/47次执行。五槽每次完整前向重新建立，m0为原多模态嵌入，其余为零；全部槽加性可写，六个独立路由器沿用训练时 query/value 定义。Baseline 使用原生32层单遍。两者保持960维、2560 FFN、15:5 GQA、34111裁剪绑定词表。

先用原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 构造并核冻结参照（SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`），安装相应结构，然后 strict 覆盖目标 Stage 2 完整 state。Projector/LM/FinalNorm/MeSH六路由器weight和bias均继承已学值。检查源路由/schema/stage/step4264/cursor[2,0]/两轮终点、实际rows重算geometry、recipe、scheduler完成元数据、合同自身校验、完整模型键/形状/FP32有限值、冻结checksum和逐值参照、绑定head别名、五组或四组具名库存。`base_initialization` 对应发布参照；`initialization` 是各自 Stage 1 内容身份，只记录而不重新打开 Stage 1 文件。不扫描训练manifest，不构造/安装optimizer、训练scheduler、moments或RNG。读取checkpoint载荷仍有I/O成本。

## 输入、生成和计分

| 项目 | 默认远程数据 | 原始顺序 | 计分 |
|---|---|---|---|
| MMAR | `data/MMAR/MMAR-meta.json`，`mmar-audio` | metadata1000 | 原 `code/evaluation.py` |
| MMAU | `data/MMAU_test_mini/test_mini.parquet`，`mmau-test-mini.json` | Parquet物理1000 | 原 `evaluation.py` |
| ADQA | `data/ADQA/eval.jsonl`，记录内相对audio_path | JSONL3000 | 既有 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top-1 |

保留原题/全部原选项位置（含重复与空槽）、固定选项顺序和 native lowercase/ASCII 处理，末尾精确 ` answer: `；不给模型gold、不添加CoT或强制选项字母指令。SoundFile FP32 → 各声道16k → mono → 首30秒/右补480000 → 原Whisper50/SEP/projector。每题音频编码投影一次。MMAU优先原官方音频文件，否则保留Parquet原编码bytes。

两个模型均FP32、batch1、seed1234、eval/inference_mode、noAMP/noTF32，显式 greedy/单beam/最多100个新token/EOS0。每个token完整重算原多模态前缀和已生成token；无KV cache，MeSH记忆不跨前向或跨题保留。8192 context，预检完整prompt+100，禁止截断或旧500上限。原生音频处理、prompt和pruned→original decode/strip仍走发布API，替换的只有LM生成入口。

此执行方式与旧缓存生成不同，可能较慢，报告明确记录 `explicit_greedy_full_prefix`、`use_cache=False`、0缓存槽。MMAR/MMAU仍核对既有成功原始134M FP32参考的完整输入/prompt/音频内容/scorer；默认参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmar,mmau}`，可用 `--reference-root` 指向已有成功356M参考。不能宣称新旧生成执行设置完全相同。首题使用原生无缓存前向/独立五槽公式核对3步logits与argmax，并校验开关观察hook的完整输出一致；每个生成前向核32/47层轨迹、MeSH六路由器、一次final norm和无缓存。

MMAR/MMAU原始生成字符串直接交官方脚本，不预抽字母、不改正文；官方必须报告完整1000题。ADQA为本地v3计分，非官方脚本：优先完整选项正文，保留唯一别名/标签与正文一致性/Unicode音乐语义；解析不读GT，空答/非法答计错，分母完整3000，不删题或补猜。ADQA不依赖MMAR/MMAU参考。

## 同步与提交

在本地仓库根审阅 `sync_files.txt` 后执行；这些命令由用户运行，本实现不会自动Git提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_stage2_compare_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Stage2 MeSH and baseline MMAR MMAU ADQA evaluation"
git push
```

远程仓库根（原环境 `mellow_c8204d8`，Transformers4.54.1，无安装/下载）先同步并预览六项：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh all --check-args
```

正式提交六项：

```bash
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh all
```

可选只做CPU完整准入（零vc；后续正式入口会重新核验）：

```bash
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh all --preflight-only
```

也可分模型、分数据集或只重提一项：

```bash
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh mesh
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh baseline
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh mesh-mmar
bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh baseline-adqa
```

以上是选择不同任务的替代用法，不要同时重复提交同一项。每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`。`all`逐个CPU加载两个不同模型，每个模型只加载一次；三份catalog复用，同一数据集两模型prompt token身份一致。释放全部CPU模型之后才提交GPU。模型准入失败阻止该模型三项；数据集或参考失败阻止对应两项；独立任务失败记录在submission报告，已通过项仍可提交。两模型均失败则零提交。

`--check-args`只需标准库、不读模型或数据；`--checkpoint`/数据路径/`--output-dir`覆盖只允许单个 `model-task` 目标，避免把一个模型误用于另一模型。发布参照可用 `--initial-checkpoint` 指定同内容挂载路径。`--output-root`和`--reference-root`支持组任务覆盖。

## 输出与恢复

默认根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_stage2_compare_eval_fp32_step4264_v1`，各项位于 `<mesh或baseline>/<各自formal时间戳>/step-4264/{mmar,mmau,adqa}`。日志与提交报告：`code/RSmol/log/samsone356m_stage2_compare_eval/`。

各项保留 `run_config.json`、`input_catalog.json`、`raw_generations.jsonl`、`progress.jsonl`、`evaluation_report.json`，以及官方预测/日志或ADQA预测/CSV/scoring报告。逐题fsync/checksum；未完成尾行先备份，合法完成行严格核对后复用，完整成功项重提不重新生成。文件锁拒绝同输出并发，checkpoint/数据/prompt/scorer/源代码身份冲突拒绝续跑。挂载别名按根相对完整路径和encoded-content SHA比较，不用basename或跨节点inode匹配。中断恢复直接重提相同单项及相同参数。

六项完成后CPU汇总（无模型、音频解码或GPU）：

```bash
bash code/RSmol/samsone356m_stage2_compare_eval/run.sh summarize
```

在根目录输出 `comparison_summary.json` 和 `.csv`，包含两模型三项分数与MeSH减baseline的百分点差；核对六份PASS/完整原始记录和跨模型输入、prompt、scorer/source身份，缺项或失败则拒绝汇总。不将fixture分数当生产结果，不据此宣称相同FLOPs或架构因果效果。

已完成ADQA可仅CPU重评分：

```bash
bash code/RSmol/samsone356m_stage2_compare_eval/run.sh score --source-output-dir /absolute/path/to/completed/adqa
```

本地验证入口 `tests/validate_samsone356m_stage2_compare_eval.py` 可用 `--dependency-dir` 引用已有离线依赖，不安装环境。验证报告位于 `audit_reports/samsone356m_stage2_compare_eval_validation.json`，测试使用真实小型32层/47次执行模型、显式合成完成元数据和构造/encoder/提交夹具；远程生产checkpoint、数据、CUDA显存/吞吐与真实准确率需远程实际执行后确认。
