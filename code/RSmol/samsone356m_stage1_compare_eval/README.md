# Samsone356M Stage 1 最终23086：MeSH与原生baseline三项评测

本包复制隔离 `samsone356m_stage2_compare_eval`，复用数据、生成、原始文本计分、逐题恢复和六任务提交流程，适配原Stage1 schema451/452与23086步契约。旧训练和Stage2评测保持原样。本地Windows维护核心代码，用户通过GitHub同步，生产权重、音频和GPU执行在远程Linux。

## 固定两个checkpoint

MeSH，schema451 / MESH：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt
```

原生baseline，schema452 / NONLOOP：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt
```

MeSH采用Stage1自身训练decoder，32物理层/47次执行：`layers[0:13] → layers[13:28] ×2共享 → layers[28:32] → FinalNorm/head一次`。五槽每个完整前向重新建立，m0为原多模态embedding，其余为零；六独立Linear960→5，query/value与加性读写保持。Baseline为原生32层单遍。两者960维、FF2560、15:5 GQA、34111裁剪绑定词表。

严格核验route/schema/stage、最终23086/cursor[2,0]/2epochs、各自Stage1 recipe与1477384行完整v4 geometry、完成scheduler元数据、context8192、合同checksum。Stage1的 `initialization` 直接对应发布356M（SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`），与Stage2的初始化字段含义不同。仅修改旧入口checkpoint路径会被阶段校验拒绝。

默认发布参照 `models/Samsone/samsone_356m_model_bf16.ckpt` 仅用于构造和冻结参数核对，随后strict加载目标Stage1完整state。Projector、LM32/FinalNorm与MeSH六router weight/bias均继承已学值，不重置routers。校验完整键/shape/FP32有限值、冻结checksum和逐值参照、embedding/head别名、五组或四组具名训练库存及加载后逐值一致。训练LR仅作为来源recipe/scheduler元数据校验，不用于评测。

不调用训练build、不创建optimizer或恢复moments/scheduler/RNG/游标，不扫描Stage1训练manifest或staging，也不需要S2数据或4264 checkpoint。完整torch.load及checkpoint哈希仍有I/O成本。audit记录为 `s1_restore`，Stage1与Stage2契约及输出互相拒绝混用。

## 三项共同协议

| 项目 | 默认远程输入 | 题数/顺序 | 计分 |
|---|---|---|---|
| MMAU test-mini | `data/MMAU_test_mini/test_mini.parquet` 与 `mmau-test-mini.json` | 1000，Parquet物理序 | 原 `evaluation.py` |
| MMAR | `data/MMAR/MMAR-meta.json` 与 `mmar-audio` | 1000，原metadata序 | 原 `code/evaluation.py` |
| ADQA eval | `data/ADQA/eval.jsonl` 与记录内相对audio_path | 3000，JSONL物理序 | 既有本地v3 Top-1 |

原题、全部原选项位置（重复/空槽）、编号与顺序保持。native lowercase/ASCII处理、完整题选prompt和末尾精确 ` answer: `，无CoT或强制选字母指令，gold不入生成。Stage1含CoT训练目标也不改变评测prompt或token预算。

SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50/SEP/projector，音频每题编码投影一次；MMAU优先原官方音频文件，否则使用Parquet原编码bytes。两模型都FP32、batch1、seed1234、eval/inference_mode、noAMP/noTF32，显式完整前缀greedy、单beam、最多100个新token、EOS0。每步重算原完整多模态前缀和已生成token，无KV cache；MeSH记忆不跨前向/题保留。context8192，完整prompt+100预检，无500上限或截断。

以上生成与评分协议与现有Stage2比较评测一致，便于后续比较两个训练阶段。首题三步logits/argmax对原生无缓存或独立五槽公式，开关观察器时完整ID/text/prompt/prefix一致；每token核32/47层、六router调用、一次FinalNorm及无缓存。

MMAU/MMAR原始生成文字直接交原官方脚本，不预抽字母或改写正文，必须完整1000分母；继续对既有成功原始134M FP32参考核完整输入/prompt/选项/GT metadata/encoded音频和scorer。默认参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，可用 `--reference-root` 指定已有成功原356M参考。参考原生HF缓存执行与当前完整前缀执行不同，报告明确保留该区别。

ADQA沿 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top-1，非官方脚本；完整正文优先、唯一别名/标签正文一致、音乐Unicode/重复/空槽语义保持，解析不读GT，空答和非法回答计错，分母3000，不补猜或删题。ADQA不依赖MMAU/MMAR参考。

## 同步与提交

本地仓库根审阅清单后由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_stage1_compare_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Stage1 MeSH and baseline final23086 evaluation"
git push
```

远程仓库根预览六项并正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh all
```

每项 `pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，共六个独立作业；原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境mellow_c8204d8/Transformers4.54.1，不安装或下载依赖/权重。

`all`顺序CPU加载两个不同模型，各一次；三份catalog复用，两模型native prompt SHA一致；最多一份CPU模型存活。所有CPU检查和释放后才调用vc，按模型分组而不因同为23086混用。模型失败阻该模型三项；数据/参考失败隔离对应任务；vc失败继续其他任务并报告整体非零。两模型都失败则零提交。

`--check-args`仅标准库、不读资产。可只做CPU完整准入（正式提交时重新核验）：

```bash
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh all --preflight-only
```

分模型或单项重提用法如下，与all按需选择，避免重复提交同一项：

```bash
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh mesh
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh baseline
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh mesh-mmau
bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh baseline-adqa
```

也支持 `mmau/mmar/adqa` 各选择两个模型。checkpoint/数据路径/output-dir覆盖只允许单个model-task，仍严格校验正确Stage1来源。`--output-root`与`--reference-root`支持组任务；`--initial-checkpoint`可指定相同发布内容的挂载路径。

## 输出、恢复与汇总

默认根 `outputs/RSmol/samsone356m_stage1_compare_eval_fp32_step23086_v1`，各项位于 `<mesh或baseline>/<各自formal源run>/step-23086/{mmar,mmau,adqa}`。日志/提交报告位于 `code/RSmol/log/samsone356m_stage1_compare_eval/`，不写入训练checkpoint、数据或旧评测目录。

保留run_config/input_catalog/raw_generations/progress/evaluation_report，以及官方预测/日志或ADQA预测/CSV/scoring报告。逐题fsync/checksum、输出锁、未完成尾行备份后恢复；同身份只补缺，完整项重提不再生成。checkpoint/source/assets/catalog/native_prompt五类SHA在CPU与节点间绑定；跨模型/阶段/权重/数据/源码冲突拒绝。挂载别名按完整根相对路径＋encoded内容SHA，不用basename或跨节点inode匹配。中断后使用原参数重提相同单项。

六项完成后纯CPU汇总：

```bash
bash code/RSmol/samsone356m_stage1_compare_eval/run.sh summarize
```

输出根下生成comparison_summary.json/csv和MeSH减baseline百分点。必须六项PASS、正确451/452模型合同、完整1000/1000/3000 raw记录、首题验证及合法分数；核同模型三任务checkpoint一致和跨模型数据/prompt/scorer/source一致，缺项或旧Stage2记录拒绝汇总。

已完成ADQA可无模型/音频/ML库重评分：

```bash
bash code/RSmol/samsone356m_stage1_compare_eval/run.sh score --source-output-dir /absolute/path/to/completed/adqa
```

验证入口为 `tests/validate_samsone356m_stage1_compare_eval.py`，支持引用现有离线依赖；报告为 `audit_reports/samsone356m_stage1_compare_eval_validation.json` 与delivery.json。测试使用真实小模型/实际451与452 checkpoint producer及明确合成23086完成元数据、构造/encoder/features/全题生成及vc夹具；生产checkpoint、真实全库音频、CUDA显存/吞吐和准确率需远程运行确认。本实现不会自动Git提交或提交真实GPU。

本轮最终 **15/15通过，零跳过**，完整入口251.946秒，源码稳定、270份旧文件保护通过、293条同步路径存在且未被忽略；Python3.10 AST/Bash/README命令通过。两类实际checkpoint producer输出先经原Stage1 validator验收，再验证完整模型恢复；完成23086元数据为明确合成，实际参数来自小模型FP32更新。完整10000题使用真实reader、缓存原官方scorer及ADQA v3；模型生成、生产metadata准入和vc为明确夹具，不代表生产准确率。

已验证的本地命令（现有离线环境目录不上传）：

```powershell
python -B tests/validate_samsone356m_stage1_compare_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```
