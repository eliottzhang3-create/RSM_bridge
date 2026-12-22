# schema484 ADQA1000 checkpoint：四项独立评测

从 `samsone356m_stage2_six_variants_eval` 复制隔离，只注册 `mesh_adqa1000`。本地Windows维护核心代码→用户GitHub同步→远程Linux权重、数据、GPU执行；旧训练、评测和数据准备工具不改。

精确checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_135538436083379/formal/checkpoints/model--step-4264.ckpt
```

schema484 / MESH_DIRECT_S2_ADQA1000，发布356M直接S2、Stage1学习率、两轮最终4264。32物理/47逻辑层、L1–13→共享L14–28两遍→L29–32，五槽六router/新增28830，无U/ChoiceCE。准确训练decoder与完整最终FP32 state，核schema/route/stage/完整recipe/geometry/cursor[2,0]/合同SHA/冻结状态/tie/库存。发布权重仅构造及冻结参照，最终Projector/LM/router均由4264覆盖；不恢复optimizer/scheduler/RNG。

| task | 生成数 | 评分 |
|---|---:|---|
| mmau | 1000 | 既有MMAU test-mini原scorer |
| mmar | 1000 | 既有MMAR原scorer |
| adqa | 3000 | 原ADQA v3；未入训2000题为主指标 |
| mmau_pro_mcq | 4592 | 原MMAR string_match迁移到纯MCQ |

四个独立单3090作业，共9592条生成。独立输出根 `outputs/RSmol/samsone356m_mesh_adqa1000_eval_fp32_step4264_v1`，下接 `mesh_adqa1000/formal_20261222_135538436083379/step-4264/<task>`，独立日志/锁/断点，不查latest。

## ADQA口径

原序3000题生成一次，沿用adqa_choice_exact_text_or_explicit_label_v3，保留Unicode/空/重复槽，直接汇总原逐题判定：

- nonselected_2000：未选入新增训练，主要结果。
- selected_train_1000：已入训，仅诊断。
- full_3000_reference：含入训题，仅参考。

默认从 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_adqa1000_replace_avqa_v3` 读取已有manifest.json、adqa_selected.jsonl、adqa_reference_remaining.jsonl三份小元数据。核producer seal/文件bytes-SHA/原ADQA bytes-SHA/逐行index-id-完整metadata/hash/1000+2000互斥完整覆盖；manifest seal须等于checkpoint dataset seal，训练rows/format也须匹配。不开训练train.json/index/音频清单/AVQA，不重新筛题。目录可用--training-data-dir；原ADQA须与训练筛选来源逐字节相同，挂载路径别名可不同。

adqa_partition.json冻结划分并绑定run_config；损坏拒绝覆盖。adqa_split_metrics.json含三组correct/total/invalid/empty/accuracy及encoded音频SHA交集审计。问题未入选不意味着音频互斥；比较旧模型应使用相同2000题。原scoring_report.json保留完整3000题参考结果；主指标读取evaluation_report.json.primary_metric、scoring.adqa_partition.groups.nonselected_2000或汇总主行。

## 既有推理协议

FP32/batch1/seed1234/eval-inference_mode/noAMP-TF32/greedy单beam/max100/EOS0，逐token重算完整prefix、无KV。原题选/prompt/native normalization/BPE，prefix+100≤8192，无截题选。SoundFile FP32→逐声道16k sinc→mono→每段首30秒/右补480000→Whisper50；多音频按原序独立处理，一次batched encoder/projector、native SEP组合。每forward核47层/六router/一次FinalNorm；首题/首双/首三音频独立3步参考和完整重复生成一致。

MMAU/MMAR比对既有成功FP32参考题选/GT/encoded音频/scorer，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可--reference-root；明确参考HF cached与当前full-prefix执行差异。Pro沿用4592/5305源/713排除/5039音频，seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42，无需重解压重筛；原文本/GT/全部choices直传原MMAR matcher，不预抽字母。MCQ迁移口径非官方完整MMAU-Pro分数，无需NV-Embed/Qwen/NLTK。空/非法输出计错，音频/执行错误停止可续跑，不缩分母。每段首30秒/spatial转mono等限制保持。

## 本地Git同步

审阅后在PowerShell执行；共享暂存区有其他任务时，提交前检查范围。本次未自动stage/commit/push。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_adqa1000_eval/sync_files.txt
git diff --cached --name-only
git commit -m "Add schema484 ADQA1000 checkpoint four-task evaluation"
git push
```

## 远程提交

先拉取并预览，preflight-only可选；完整CPU一次加载核四数据/native文本并释放后才vc，模型失败阻全部，单task数据/划分失败仅阻该task，vc失败继续其余且整体非零。check-args仅标准库无资产。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh all --preflight-only
```

四条独立提交命令：

```bash
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh adqa
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh mmau_pro_mcq
```

或一次提交四项，与上面四条二选一：

```bash
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh all
```

资源pdgpu-3090/1GPU8CPU32G/1node/原镜像/mellow_c8204d8/Transformers4.54.1。保留CUDA容器隔离，一张可见卡才cuda0。模型名也提交四项；mesh_adqa1000-<task>单项，dataset/checkpoint/output-dir覆盖要求此单项目标。output-root/reference-root/training-data-dir支持组入口。

```bash
bash code/RSmol/run_samsone356m_mesh_adqa1000_eval_3090.sh mesh_adqa1000-adqa \
  --training-data-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_adqa1000_replace_avqa_v3
```

中断同参数重提对应单项，只补同身份连续后缀；完成重提不生成。逐行fsync/checksum，断尾先备份、完整坏行/跨task/权重/source混写拒绝。运行期间不要更新checkout。

## CPU重评分和汇总

ADQA/Pro重评分、四项汇总只需保存结果与标准库，不读权重/音频/远程训练元数据。MMAU/MMAR重评分另需原scorer及已有依赖。

```bash
OUT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_adqa1000_eval_fp32_step4264_v1
RUN=$OUT/mesh_adqa1000/formal_20261222_135538436083379/step-4264
bash code/RSmol/samsone356m_mesh_adqa1000_eval/run.sh score --source-output-dir "$RUN/adqa"
bash code/RSmol/samsone356m_mesh_adqa1000_eval/run.sh score --source-output-dir "$RUN/mmau_pro_mcq"
bash code/RSmol/samsone356m_mesh_adqa1000_eval/run.sh summarize all --output-root "$OUT"
```

根目录comparison_summary.json/.csv核四项同checkpoint、完整raw/scorer，ADQA主行total2000/generated_total3000，同时保存入训1000及全3000参考准确率；四项generated_total9592。

验收入口tests/validate_samsone356m_mesh_adqa1000_eval.py，交付检查tests/check_samsone356m_mesh_adqa1000_eval_delivery.py，证据audit_reports/samsone356m_mesh_adqa1000_eval_{validation,delivery}.json。已有离线CPU依赖覆盖真实训练producer小模型FP32更新后合成4264合同、strict恢复/错误拒绝、eager-SDPA参考、960维meta库存、真实WAV/resample/multi-clip、完整9592生成夹具经原reader/scorer/journal、划分损坏/不同比率分组、续跑/禁ML重评分汇总/CPU释放后四vc隔离。生产权重/完整音频/CUDA显存吞吐准确率/真实vc未运行，不以本地夹具作为生产分数。
