# Samsone356M Stage2：MMAU-Pro MCQ 两模型独立评测

Windows 本地修改核心代码 → 用户通过 GitHub 同步 → 远程 Linux 权重/音频/CPU预检及 GPU 生成。本包不安装依赖或下载模型数据，不自动提交 Git 或远程作业。原 MMAU/MMAR/ADQA evaluator 和已封存的清单工具保持不变。

## 固定 checkpoint，两个输出和任务互相隔离

MeSH：schema454 / MESH_STAGE2，五槽、32物理层/47次执行，完整继承已学路由器。

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184/formal/checkpoints/model--step-4264.ckpt
```

Baseline：schema455 / NONLOOP_STAGE2，原生32层。

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/formal_20261219_185111308657375/formal/checkpoints/model--step-4264.ckpt
```

沿用旧评测器的模型-only strict restore。发布356M权重仅用于构造/冻结参照，目标Stage2完整state覆盖已学Projector/LM/FinalNorm/MeSH六路由器；核schema/route/stage/最终4264/[2,0]/2epochs/完成scheduler及原recipe/实际数据geometry、FP32有限值/全键shape/冻结逐值与checksum/绑定embedding-head/具名参数库存。不会恢复训练optimizer、scheduler、RNG或游标，不读取Stage1 checkpoint或训练数据。不使用其他新训练路线的schema456/457，不查latest。

## 已验证的4592题清单

默认数据根 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAUpro`，读取 `test.parquet`、原音频 `data/...` 和 `manifests/mcq_textmatch_v1`。固定用户回传的5305源行/4592选中/713排除/5039唯一音频/0非法记录及完整seal：

```text
ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42
```

直接调用未修改的清单verify，复核源Parquet、全部记录摘要、筛选/原序/题选prompt及音频路径/大小。不会按GT可映射性、音频长度或模型输出二次筛题。原选项含空/重复槽完整保留，2至11个选项对应a)..k)。只有问题+选项prompt及原序音频进入模型，GT/转写/kwargs仅用于输出溯源和评分。

CPU准入为5039个唯一音频补充encoded SHA256和SoundFile文件头（采样率、声道、帧数、实际时长）审计，不在此阶段解码全部波形。此步骤会读取约49GB音频内容；`all`可共享一次CPU数据准入，分模型命令各自独立准入。GPU作业内重新核验完整输入，并在使用每题音频前后核对内容/文件头。实际解码非有限值或损坏将携题目ID/路径失败，修复后续跑，不能跳过坏题缩小分母。

路径身份按完整根相对路径+内容SHA，不比basename或跨节点inode；`/hpc_stor03`、`/mnt/cloudstorfs`可为同内容挂载别名。可显式覆盖 `--dataset-dir`、`--manifest-dir`、`--parquet`、`--audio-root`、`--audio-zip`。清单使用ZIP生成时，默认仍需保留data.zip；显式ZIP必须使用相同身份。

## 推理和评分口径

FP32/batch1/seed1234/eval-inference_mode/noAMP/noTF32，greedy单beam/max100新token/EOS0。每token完整重算原始多模态前缀+已生成token，无KV缓存；MeSH每个完整forward重建五槽、不跨token保存记忆。保持原L1–13→L14–28两遍→L29–32、六router和一次FinalNorm，Baseline单遍32层。原native lowercase/ASCII/prune和精确末尾 ` answer: `、原始decode/strip保持，不添加CoT或强制字母指令。

4162单音频题、413双音频题、17三音频题：全部走原生Samsone一题多音频接口，按原序独立前处理，audio-to-sample assignment全0，encoder/projector每题批处理一次。LM batch始终为1。前缀是 `SEP + audio1(50) + SEP + audio2(50) + SEP + ... + prompt`，长度 `1+51*N+prompt_tokens`；完整前缀+100不得超过8192，不截断问题和选项。首题、首个双音频和首个三音频题均做3步独立公式参考，并核对有/无观察hook完整生成一致；每个生成前向核层/router/final-norm轨迹和零cache。

每段音频沿旧SoundFile FP32→逐声道16k sinc重采样→平均mono→**各段独立取首30秒或右补480000**→Whisper50。不会波形拼接后共裁30秒，不加音频编号文本。长音频后续内容未输入，325道spatial_audio题以mono输入；报告明确记录这些协议限制，不能把成绩解释为完整长音频或保留双耳空间信息条件下的能力。

评分仅标准库CPU。复用已有 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR/code/evaluation.py` 的 `string_match`：准入核已登记原GitHub/HF版本SHA和函数AST，然后将未改写的生成字符串、原GT、全部原choices传入独立4592题封装。预测应包含答案全部word tokens且不含错误选项新增tokens；不先抽字母、映射标签、改正文或添加judge。空答计错，完整4592分母。原函数见 https://github.com/ddlBoJack/MMAR/blob/3bce090a967db576c8ad433b290a8da582d6d2a0/code/evaluation.py 。

结果标为 **MMAU-Pro MCQ / transferred string-match**，不是官方MMAU-Pro NV-Embed-v2口径或全5305题总分。无需NV-Embed/Qwen/NLTK资源。远程MMAR scorer位置可通过 `--evaluation-script` 指定同一受支持内容的路径。

## 本地同步

在本地仓库根审阅精确文件清单后自行执行。清单含新包及所需已有依赖、测试/证据和RM，不含生产数据/权重/临时测试目录或历史删除。

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Stage2 MeSH and baseline MMAU-Pro MCQ evaluation"
git push
```

## 远程分别提交（每条一个单3090任务）

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# MeSH/schema454：预览后正式提交。
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh mesh --check-args
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh mesh

# Baseline/schema455：独立预览和提交。
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh baseline --check-args
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh baseline
```

每条正式入口都先完成CPU输入/模型准入、释放CPU模型，再提交 `pdgpu-3090/1GPU/8CPU/32G/1node`，原镜像与mellow_c8204d8/Transformers4.54.1不变。默认checkpoint均已固定，无需手传。`--check-args`仅标准库，不读生产资产、不加载模型；`--preflight-only`完整CPU核验且零vc。运行中的checkout应保持不变。

`all`是一次提交这两个独立作业的替代入口，可共享CPU输入审计；与上面分模型命令二选一，不重复提交相同目标。all也会分别加载/校验两个模型，全部释放后再进行vc；单模型失败只阻止对应作业，数据失败阻止两者，vc一项失败仍尝试另一项，最终整体状态如实非零。

```bash
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh all --preflight-only
bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh all
```

## 两套输出、恢复和CPU重评分

默认共同命名根为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_stage2_mmau_pro_mcq_eval_fp32_step4264_v1`，其下实际输出互不混用：

```text
mesh/formal_20261218_235533710792184/step-4264/mmau_pro_mcq/
baseline/formal_20261219_185111308657375/step-4264/mmau_pro_mcq/
```

各自保存run_config/input_catalog/raw_generations/progress/evaluation_report/predictions_textmatch.json和.csv/scoring_report。GPU日志和提交报告位于 `code/RSmol/log/samsone356m_stage2_mmau_pro_mcq_eval/{mesh,baseline}`，作业名含模型名和独立token。all提交报告在同级all目录。

文件锁和完整运行身份绑定模型名、各自run、schema/route/checkpoint SHA、manifest seal、catalog/音频内容、原生prompt tokens、scorer及代码。跨模型、旧数据或另一份checkpoint无法写入已有输出。逐题fsync/checksum，断尾先备份后修复，完整坏行拒绝；同身份只补缺失后缀，已完成重提不重新生成。`--checkpoint`/`--output-dir`仅单模型目标可用，`--output-root`可为组覆盖。

中断后重提相同模型和参数即可，两个模型分别恢复。

已完成单模型可独立CPU重评分，不加载模型、PyArrow、音频或CUDA：

```bash
OUT_ROOT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_stage2_mmau_pro_mcq_eval_fp32_step4264_v1

bash code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval/run.sh score \
  --source-output-dir "$OUT_ROOT/mesh/formal_20261218_235533710792184/step-4264/mmau_pro_mcq"

bash code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval/run.sh score \
  --source-output-dir "$OUT_ROOT/baseline/formal_20261219_185111308657375/step-4264/mmau_pro_mcq"
```

两份完整评测均PASS后CPU汇总：

```bash
bash code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval/run.sh summarize
```

汇总核两份真实4592条原始结果、各自schema/run/step和参考锚点，独立复算得分并要求报告一致。对比两模型相同catalog/prompt tokens、逐段processed waveform/features、scorer/source/seal；不要求各自已学Projector生成的prefix embeddings相同。输出comparison_summary.json/csv，含各自correct/4592、accuracy、category/audio_count/原始length_type/choices_count分组及MeSH减Baseline百分点差；空答与耗尽100token数在各自scoring_report中。

## 本地验证范围

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_stage2_mmau_pro_mcq_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

真实小native32/MeSH47模型数值、实际训练producer载荷和FP32更新后strict恢复、真实临时WAV及逐声道重采样/native mono/各段crop/SEP、多音频3步独立参考；真实PyArrow/ZIP-independent清单、5039临时音频/5305源行/两模型各4592的完整流程、原MMAR scorer AST/CPU评分、journal恢复/模型身份冲突和Bash提交接口。小encoder/features、完整题库生成、生产发布构造和vc为明确夹具；生产checkpoint、音频、真实CUDA显存吞吐和准确率均待远程实际执行。验证不安装或升级共享环境。
