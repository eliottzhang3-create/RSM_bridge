# Samsone356M 发布权重直接S2：最终4264的MMAU / MMAR / ADQA评测

复制隔离既有单模型三项评测框架 `samsone356m_mesh_aggressive_stage2_eval`，适配schema457的完整checkpoint。推理、音频处理、提示词和评分设置沿用原版/激进版Stage2评测，不修改旧训练、旧评测或共享scorer。本地Windows维护核心代码，用户通过GitHub同步，生产权重、数据和GPU执行在远程Linux。

## 精确模型与加载边界

默认已绑定用户指定文件，不自动寻找latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261220_183725605510456/formal/checkpoints/model--step-4264.ckpt
```

身份为schema457 / `MESH_STAGE2_FROM_RELEASED`，使用 `samsone356m_mesh_l14_28x2_stage2_from_released` 的decoder与合同。校验route/stage/schema/final4264/cursor[2,0]/2epochs、按保存实际行数重算完整geometry、原训练recipe、完成scheduler元数据、context8192及合同checksum。

该路线跳过项目Stage1，合同 `initialization` 直接对应发布356M，不能套用schema454/456的Stage1来源加base_initialization字段。来源中的Stage1学习率（projector峰3e-5、LM峰5e-5、routers峰1e-4）只作原训练recipe/scheduler元数据校验，不改变评测设置。

发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 仅用于模型构造及冻结参照，SHA256固定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。安装对应五槽MeSH后strict加载目标完整state，Projector、LM32层、FinalNorm及六router weight/bias全部继承已学值。不会在加载后重置router或重新应用初始bias。完整键/shape/FP32有限值、冻结checksum与逐值参照、embedding/head绑定别名、五组具名库存以及加载后逐tensor一致均核验。

不调用训练build、不创建或恢复optimizer/moments/训练scheduler/RNG/游标，不读取训练manifest、旧staging或23086 checkpoint。完整torch.load及内容哈希仍有I/O成本。

## 推理与评分协议

32物理层/47次执行：L1–13 → 共享L14–28两遍 → L29–32 → FinalNorm/head一次；960维、FF2560、15:5 GQA、34111裁剪绑定词表。五槽每次完整前向重建，m0为Prelude前完整多模态embedding，其余零、全部加性可写，六router的query/value定义不变。

FP32、batch1、seed1234、eval/inference_mode、关闭AMP/TF32；无KV cache的完整前缀greedy，单beam、最多100个新token、EOS0。每token重算原多模态前缀和已生成token，MeSH记忆不跨前向或跨题保留。音频编码及投影每题一次：SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50/SEP/projector。原native lowercase/ASCII、题选顺序和精确末尾 ` answer: `、pruned映射decode/strip保持；不加CoT或只答字母指令，gold不入生成。8192 context完整prompt+100准入，无500上限或截断。

生成、独立参考及文本准入函数除私有运行属性名称外与此前评测器源码相同；数据reader与scorer复用不变，三项protocol字典相等。首题3步logits/argmax对独立五槽公式，有无观察器完整ID/text/prompt/prefix一致；每token核47层、六router、一次final norm和零缓存。

| 项目 | 默认远程输入 | 题数与顺序 | 评分 |
|---|---|---|---|
| MMAU test-mini | `data/MMAU_test_mini/test_mini.parquet` / `mmau-test-mini.json` | 1000，Parquet物理序 | 原 `evaluation.py` |
| MMAR | `data/MMAR/MMAR-meta.json` / `mmar-audio` | 1000，原metadata序 | 原 `code/evaluation.py` |
| ADQA eval | `data/ADQA/eval.jsonl` / 记录内相对audio_path | 3000，原JSONL序 | 既有本地v3 Top-1 |

保留完整题目、所有选项位置/顺序/编号/空槽/重复槽；MMAU优先官方音频文件，否则使用Parquet原编码bytes。两官方任务将原始生成文本直接交原脚本，不预抽字母或改正文，完整1000分母。仍核已有成功原134M FP32参考的三个artifact、PASS/官方1000、metadata/scorer/题选prompt/GT metadata/encoded音频；默认参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，可用 `--reference-root` 指向已有成功原356M参考。报告保留旧参考HF缓存执行与当前完整前缀执行的区别。

ADQA使用 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top-1，非官方脚本；完整正文优先、唯一别名/标签正文一致、音乐Unicode/重复空槽语义保持。解析不读GT，空答和非法答计错、分母3000，不补猜或删题；不依赖另外两项参考。

## 同步及正式提交

本地仓库根审阅同步清单后由用户执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_stage2_from_released_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add released-direct-S2 MeSH final4264 evaluation"
git push
```

远程RSLAM根预览并提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh all
```

CPU完整加载一次模型，核三catalog/native prompts后释放，再提交3个独立单3090任务，每项pdgpu-3090 / 1GPU / 8CPU / 32G / 1node，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、环境mellow_c8204d8/Transformers4.54.1；不安装或下载依赖/模型。

`--check-args`只需标准库，不读资产；`--preflight-only`执行完整CPU准入、零vc（正式提交时会重新核验）：

```bash
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh all --preflight-only
```

需要单项或失败恢复时，以下与all按需选择，避免并发重复提交同一输出：

```bash
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh adqa
```

单benchmark允许checkpoint/数据/output-dir覆盖，仍校验正确schema457来源；all/mesh组三项只允许output-root/reference-root等共同覆盖，禁止含混checkpoint或数据覆盖。`--initial-checkpoint`可指定同发布内容的挂载路径。模型CPU失败零vc，单data/reference失败隔离对应项，vc失败继续其余且总体非零如实报告。

## 输出、恢复与汇总

默认根 `outputs/RSmol/samsone356m_mesh_stage2_from_released_eval_fp32_step4264_v1`，各项位于 `mesh/formal_20261220_183725605510456/step-4264/{mmar,mmau,adqa}`。日志/提交报告在 `code/RSmol/log/samsone356m_mesh_stage2_from_released_eval/`。输出与训练、原版/激进版、Stage1评测分开。

保留run_config/input_catalog/raw_generations/progress/evaluation_report、官方预测/日志或ADQA预测/CSV/scoring。输出锁、逐题fsync/checksum、partial尾备份恢复、同身份只补缺，完整项重提不再生成；CPU与节点绑定checkpoint/source/assets/catalog/native_prompt五SHA，冲突拒混写。音频身份用完整根相对路径+encoded内容SHA兼容挂载别名，不使用basename或跨节点inode。

三项完成后纯CPU汇总，无需baseline：

```bash
bash code/RSmol/samsone356m_mesh_stage2_from_released_eval/run.sh summarize
```

根目录生成evaluation_summary.json/csv三项成绩表，不计算模型差值。要求三个PASS、schema457/route/stage/run/step正确、完整1000/1000/3000 raw和首题验证、合法分数、三个任务同checkpoint/source；缺项、损坏、旧schema454/456或混合权重记录拒绝汇总。

ADQA完成后可仅CPU重新计分：

```bash
bash code/RSmol/samsone356m_mesh_stage2_from_released_eval/run.sh score --source-output-dir /absolute/path/to/completed/adqa
```

本地验证入口 `tests/validate_samsone356m_mesh_stage2_from_released_eval.py`，支持 `--dependency-dir` / `--dll-dir` 引用既有离线依赖。报告为 `audit_reports/samsone356m_mesh_stage2_from_released_eval_validation.json` 与delivery.json。测试采用实际schema457 producer、小模型真实FP32更新与明确合成完成4264元数据，原producer validator通过后再验证完整恢复；发布构造、小encoder/features、全题生成/生产metadata准入、vc为明确夹具。生产checkpoint加载、全库真实音频、CUDA显存/吞吐与真实准确率须远程运行确认，不将夹具分数称实测。本实现不自动Git提交或提交真实GPU。

本轮最终 **15/15通过，零跳过**，完整入口147.5秒；受测源码稳定、336份旧来源保护通过、365条同步路径存在且未被忽略，Python3.10 AST/Bash/README命令检查通过。生成及参考函数与原版/激进版评测器按源码对照相同，三项protocol字典一致；实际schema457 producer小模型经FP32更新并填明确合成完成4264元数据，先经原producer validator再验证完整评测恢复，454/456/457契约互相拒绝混用。

已验证的本地命令（既有离线环境目录不上传）：

```powershell
python -B tests/validate_samsone356m_mesh_stage2_from_released_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```
