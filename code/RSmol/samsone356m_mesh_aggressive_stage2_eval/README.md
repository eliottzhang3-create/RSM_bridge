# Samsone356M 激进版MeSH Stage2 最终4264：MMAR / MMAU / ADQA评测

从 `samsone356m_stage2_compare_eval` 复制隔离，适配一个schema456 checkpoint及三个完整benchmark；旧训练、Stage1/Stage2评测和共享评分脚本保持原样。本地Windows只维护核心代码，用户通过GitHub同步，生产权重、音频和GPU执行在远程Linux。

## 固定模型与严格加载

默认checkpoint已注册，不自动发现latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261220_165625893521365/formal/checkpoints/model--step-4264.ckpt
```

模型身份为schema456 / `MESH_AGGRESSIVE_STAGE2`，调用训练包 `samsone356m_mesh_l14_28x2_aggressive_init_stage2` 的decoder和契约。32物理层/47次执行：L1–13 → 共享L14–28两遍 → L29–32 → FinalNorm/head一次；五槽每完整前向重建，m0为Prelude前原多模态embedding，其余零，全部槽加性可写，六router的query/value定义保持。960维、FF2560、15:5 GQA、34111裁剪绑定词表、28830个router参数不变。

校验route/schema/stage/final4264/cursor[2,0]/2epochs、实际rows重算geometry、原Stage2 recipe及完成scheduler元数据、context8192、合同自身checksum。发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 仅用于原生构造和冻结参照（SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`），安装同MeSH结构后strict覆盖目标完整state。

Projector、全部LM32/FinalNorm及六个router的weight/bias完整继承已学值，**不清零router或重新施加激进初始bias**。完整state键/shape/FP32有限值、冻结checksum与逐值参照、embedding/head别名、五组具名训练库存及加载后逐tensor一致全部检查。Stage2 `base_initialization` 核发布身份，`initialization` 只记录激进Stage1来源身份。评测不打开旧23086 checkpoint或训练manifest，不构造/恢复optimizer、moments、训练scheduler、RNG或游标；完整torch.load和SHA仍有I/O成本。

## 协议与此前保持一致

| 项目 | 默认远程数据 | 题数及顺序 | 评分 |
|---|---|---|---|
| MMAR | `data/MMAR/MMAR-meta.json` / `mmar-audio` | 1000，原metadata序 | 原 `code/evaluation.py` |
| MMAU test-mini | `data/MMAU_test_mini/test_mini.parquet` / `mmau-test-mini.json` | 1000，Parquet物理序 | 原 `evaluation.py` |
| ADQA eval | `data/ADQA/eval.jsonl` / 记录内相对audio_path | 3000，JSONL物理序 | 既有本地v3 Top-1 |

用户本次“AVQA”已确认指ADQA eval3000。完整保留题目/原选项顺序/重复与空槽、编号、native lowercase/ASCII和精确末尾 ` answer: `。不添加CoT或只答字母指令，gold不传生成。MMAU优先原官方音频文件，否则使用Parquet原编码bytes。

原生SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50/SEP/projector。音频编码及投影每题一次。FP32、batch1、seed1234、eval/inference_mode、关闭AMP/TF32；无缓存完整前缀greedy、单beam、最多100个新token、EOS0。每个token重算原多模态前缀和已生成token，MeSH记忆不跨前向或跨题保留；完整prompt+100按8192 context准入，禁止截断或旧500上限。音频/prompt/pruned→original decode/strip仍走原生公开API，只替换LM生成入口。

生成函数除私有运行属性名称外与此前Stage2评测实现一致，三项protocol字典相同。首题三步logits/argmax核对独立五槽公式，并检查有无观察器完整生成ID/text/prompt/prefix一致；每token核47层、六router、一次final norm和零KV缓存。

MMAR/MMAU原始生成文字直接交原官方脚本，完整1000分母，不抽字母或改正文。仍核已有成功原134M FP32参考的run_config/input_catalog/evaluation_report及官方PASS/完整1000、metadata/scorer/题选prompt/encoded音频。默认参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmar,mmau}`，可用 `--reference-root` 指向已有成功原356M参考；记录参考HF缓存执行和当前无缓存完整前缀的区别，不声称仅模型不同。

ADQA沿用 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top-1，**非官方脚本**；全文优先/唯一别名/标签正文一致、音乐Unicode/重复空槽语义保持，解析不读GT。空答和非法回答计错，分母3000，不补猜/删题，ADQA不依赖另外两项参考。

## 同步及提交

本地仓库根审阅清单后由用户运行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_aggressive_stage2_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add aggressive MeSH Stage2 final4264 evaluation"
git push
```

远程RSLAM根预览与正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh all
```

CPU完整加载模型一次，核三份catalog与native prompts，释放模型后提交 **3个独立单3090任务**。每项pdgpu-3090 / 1GPU / 8CPU / 32G / 1node，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境mellow_c8204d8/Transformers4.54.1，不安装下载。

`all --check-args`仅标准库、不读资产；以下只做CPU完整准入，零vc（正式提交时会重新检查）：

```bash
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh all --preflight-only
```

需要单项或失败恢复时：

```bash
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh adqa
```

单项与all按需选择，避免并发重复提交同一输出。单benchmark支持checkpoint/数据/output-dir覆盖，仍严格检查schema456来源；all/mesh组仅支持output-root/reference-root等共同覆盖，禁止含混checkpoint或数据覆盖。`--initial-checkpoint`可指定相同发布内容的挂载路径。模型CPU准入失败则零提交；单数据/参考失败只阻对应项；vc失败继续其他项，最终报告整体非零。

## 输出、恢复与汇总

默认根 `outputs/RSmol/samsone356m_mesh_aggressive_stage2_eval_fp32_step4264_v1`，各项位于 `mesh/formal_20261220_165625893521365/step-4264/{mmar,mmau,adqa}`。日志/提交报告在 `code/RSmol/log/samsone356m_mesh_aggressive_stage2_eval/`。输出不覆盖训练、baseline或此前评测结果。

保存run_config/input_catalog/raw_generations/progress/evaluation_report、官方预测/日志或ADQA预测/CSV/scoring。输出锁、逐题fsync/checksum、partial尾备份与恢复、同身份只补缺，完整项重提不重生成；checkpoint/source/assets/catalog/native_prompt五类SHA在CPU与节点间绑定，冲突拒绝混写。挂载别名按完整根相对路径和encoded内容SHA，不用basename或跨节点inode匹配。

三项完成后纯CPU汇总，无需baseline：

```bash
bash code/RSmol/samsone356m_mesh_aggressive_stage2_eval/run.sh summarize
```

根目录输出 `evaluation_summary.json` 和 `.csv`，列三项分数，不计算模型间差值。必须三项PASS、正确schema456/route/stage/run/step、完整1000/1000/3000 raw与首题验证、合法分数及相同checkpoint/source身份；缺项、损坏、旧schema454或混合权重记录拒绝汇总。

ADQA完成后可只用CPU重新计分：

```bash
bash code/RSmol/samsone356m_mesh_aggressive_stage2_eval/run.sh score --source-output-dir /absolute/path/to/completed/adqa
```

本地验证入口 `tests/validate_samsone356m_mesh_aggressive_stage2_eval.py` 支持 `--dependency-dir` / `--dll-dir` 引用已有离线依赖；报告为 `audit_reports/samsone356m_mesh_aggressive_stage2_eval_validation.json` 与delivery.json。测试采用实际schema456 producer、小模型真实FP32更新及明确合成完成4264元数据，原producer validator通过后测试完整模型恢复；发布构造、小encoder/features、全题生成/生产metadata准入和vc为明确夹具。测试不能证明远程生产checkpoint加载、CUDA显存/吞吐或真实准确率；这些由远程执行确认。本实现不自动Git提交或提交真实GPU。

本轮最终 **15/15通过，零跳过**，完整入口149.334秒，受测源码稳定、298份旧来源保护通过、323条同步路径存在且未被忽略，Python3.10 AST/Bash/README命令检查通过。schema456 producer小模型经过真实FP32更新，明确合成final4264完成元数据先经原checkpoint validator后再验证评测恢复；三项完整5000题与13行中断续2987的reader/scorer/journal/汇总流程使用明确生成夹具。

本地已验证命令（既有环境目录不上传）：

```powershell
python -B tests/validate_samsone356m_mesh_aggressive_stage2_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```
