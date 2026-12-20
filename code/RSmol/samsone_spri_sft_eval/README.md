# Samsone134M SPRI SFT 最终4264：循环／非循环 MMAU、MMAR、ADQA

隔离复制已有 samsone_spri_stage1_eval 的完整数据、评分、提交、原始生成和续跑流程；新增 schema471/472 的只模型恢复、两组注册及50/30槽KV观测。原训练、旧评测、vendor、reader和scorer均保持不变。Windows本地维护核心代码，经用户GitHub同步后在远程Linux执行，生产权重和数据留在服务器；不自动commit/push/提交作业，不安装依赖或下载权重。

## 精确来源

| 目标 | 来源schema/stage | 架构与KV |
|---|---|---|
| loop | 471 / LOOP_SFT | L1–5 → L6–25第一遍 → 共享L6–25第二遍 → L26–30；30物理/50逻辑/40MoE调用，独立50槽KV |
| nonloop | 472 / NONLOOP_SFT | 原生30层单遍/20MoE调用，30槽KV |

loop唯一默认来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_20261219_183722031694933/formal/checkpoints/model--step-4264.ckpt
```

nonloop唯一默认来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_nonloop_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_20261218_235553669599662/formal/checkpoints/model--step-4264.ckpt
```

两模型分别核route/schema/stage、完整4264、cursor[2,0]/2epochs/FP32、原SFT recipe、从checkpoint所存行数重新计算geometry和完成scheduler、合同自身checksum。先用原发布 `models/Samsone/samsone_134m_model_bf16.ckpt` 构造并核冻结值，再安装同原训练数学前向的MoE/循环结构，strict覆盖本次SFT所有模型值。原发布SHA对齐 `released_initialization`；`initialization`中23086只是训练来源血缘，不误当发布SHA。

完整校验键/shape/dtype/finite、冻结encoder/SEP/绑定embedding-head、冻结checksum、五组或七组具名参数库存、strict加载后逐值相同及Parameter绑定。循环已学Norm、gate、step embedding全部继承，gate_override=None，不重置gate、不重新SVD或新增专家。只需要本次SFT checkpoint、原发布134M和现有tokenizer/Whisper配置；不读取S1/S2训练manifest、旧11543/23086文件或初始化cache。不创建optimizer、不恢复moments/scheduler/RNG、不执行训练loss。

## 保持原评测协议

| benchmark | 数据默认位置（用户远程根目录下） | 题数 | 评分 |
|---|---|---:|---|
| MMAU test-mini | data/MMAU_test_mini | 1000 | 原官方evaluation.py，原始生成文本 |
| MMAR | data/MMAR | 1000 | 原官方code/evaluation.py，原始生成文本 |
| ADQA eval | data/ADQA/eval.jsonl | 3000 | 现有 adqa_choice_exact_text_or_explicit_label_v3，本地Top1，非官方脚本 |

每模型5000题，总10000条生成。原物理题序/选项顺序与编号保持；不重排或按GT改写输出。空答/非法项计错，不缩分母。MMAU/MMAR默认参照已成功原134M FP32结果 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`，核完整1000、原metadata/scorer SHA、逐题原prompt/选项/GT metadata和音频编码内容；允许 --reference-root 指向同协议成功原356M结果。两模型共用catalog且原生prompt tokens必须一致。根相对完整音频路径+encoded SHA兼容hpc/cloudstorfs挂载别名，根外文件保留绝对身份，不用basename替代校验。

FP32/batch1/seed1234/eval/inference_mode/noAMP/noTF32/dropout0。SoundFile FP32→各声道16k→mono→首30秒或右补480000→Whisper50；音频仅按需读取，无训练式全库staging。空system、原native小写/ASCII清洗/34111 token映射、两learned SEP与精确 ` answer: ` 保持；不加chat、CoT或只答字母指令。GT不传给generate。原公开Samsone API/HF greedy/单beam/最多100新token/EOS0停，原映射/decode/strip；prefix+100必须处于原生context，不截题或套500上限。保留真实生成文字，不事后提取答案；记录EOS停止、100token上限与空答数。

50槽由循环原训练RecurrentDecoder的LogicalSlot实现；两遍同原token/RoPE位置、已学第二遍norm/gates/step emb、完整循环出口。非循环原生30槽。评测bridge只给MoE当前query mask，attention保留完整历史；每次核20/40次MoE实际调用、循环真实50逻辑轨迹、全部KV长度/FP32/独立存储。每forward/每题及异常退出清理统计与hooks，缓存不跨题。

每模型每benchmark首题prefill+两增量对同权重无cache完整重算，rtol=atol=1e-4且greedy argmax相同，记录实际误差。另比有/无观测器完整生成IDs/text/prompt/prefix一致；正常每题编码音频一次，首题诊断额外调用。局部数字验证还对原训练namespace decoder做独立完整重算参考。

## 同步与提交

本地仓库根审阅后手动提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_sft_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add loop and nonloop SPRI SFT benchmark evaluation"
git push
```

远程仓库根，一次提交六个独立单卡作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh all --check-args
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh all
```

或按模型分别提交，与all二选一，不要重复提交：

```bash
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh loop
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh nonloop
```

单项失败可以只重提对应任务（其余名称同样组合）：

```bash
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh loop-mmau
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh loop-mmar
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh loop-adqa
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh nonloop-mmau
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh nonloop-mmar
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh nonloop-adqa
```

每任务 pdgpu-3090 / 1GPU / 8CPU / 32G / 1node，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，原mellow_c8204d8/Transformers4.54.1。all按(model,checkpoint)分组CPU完整加载两次、一次只保留一模型，每模型核三catalog和原生prompt。全部CPU检查完成并释放模型后才逐项vc；不按同为4264的step去重。某模型失败仅阻断其三项；某dataset/reference失败阻断该项，其他通过项继续。SUBMITTED只表示提交，不是评测成功。

--check-args不导入数值ML库、不读权重或数据；仅CPU准入不提交：

```bash
bash code/RSmol/run_samsone_spri_sft_eval_3090.sh all --preflight-only
```

支持 --initial-checkpoint、--text-model-dir、--whisper-dir、--reference-root、--output-root；仅单项目标允许覆盖 --checkpoint、单dataset路径或 --output-dir，仍须符合所选模型schema/route/最终4264。分组目标禁止含混覆盖。CPU绑定source/checkpoint/assets/catalog/native-prompt SHA，计算节点重新核验；输出不能位于两份训练run、数据、发布权重或参考结果内部。

## 结果与续跑

默认新根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri_sft_eval_fp32_step4264_v1/
  loop/formal_20261219_183722031694933/step-4264/{mmau,mmar,adqa}/
  nonloop/formal_20261218_235553669599662/step-4264/{mmau,mmar,adqa}/
```

日志/提交报告 `code/RSmol/log/samsone_spri_sft_eval/`，JOB名包含模型和benchmark。每项保留 run_config.json/input_catalog.json/raw_generations.jsonl/progress.json/evaluation_report.json；官方项目另有预测JSON/official_evaluation.txt，ADQA另有scoring_report和predictions JSON/CSV。首题保存cache_reference和真实20/40MoE query轨迹。

输出锁、逐题fsync/checksum、partial尾备份恢复和同身份只补缺保持；完成后同命令不重生成。换模型/权重/源码/数据/题面拒绝混写。只有六份evaluation_report PASS且分别1000/1000/3000、四份官方评分PASS/reported_rows1000、两份ADQA评分PASS/total3000才评测完成。

ADQA完整raw可以CPU仅重新评分，不读模型/音频：

```bash
bash code/RSmol/samsone_spri_sft_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri_sft_eval_fp32_step4264_v1/loop/formal_20261219_183722031694933/step-4264/adqa
```

## 本地验证边界

用已有依赖离线运行 tests/validate_samsone_spri_sft_eval.py。生产checkpoint和完整音频仅在远程，未读取、未跑CUDA或真实准确率、未实际提交vc。测试明确区分：真实小native30及原训练namespace完整参考/已训练非零gate专家、50/30槽eager-SDPA数值与公开HF生成；真实完整34111 tokenizer/WAV；实际SFT serializer/schema与恢复；合成完整10000题的真实reader/原官方scorer/ADQA v3/journal及提交控制。发布构造、音频encoder/features、全题生成输出、官方资产metadata准入和vc为明确夹具，不能把本地PASS当生产验收。Windows torchaudio ABI适配仅在测试启动器。

验证及交付报告：audit_reports/samsone_spri_sft_eval_validation.json、samsone_spri_sft_eval_delivery.json；原246份来源LF归一化保护摘要见parent_sources.json。

最终完整本地CPU **24/24通过、0skip**，测试主体307.300秒、含检查310.823秒；测试期源码身份稳定，246份保护文件不变，Python3.10/Bash/README命令与436同步路径检查通过。原生文本准入漏导入和Windows跨模型目录保护问题已修正并通过最终整套回归。未读取生产checkpoint或运行真实GPU评测。
