# Eureka两个step8526 checkpoint：MMAU/MMAR/ADQA六项原生评测

本包独立新增，不修改现有训练、旧Eureka eval或Samsone评分。Windows本地维护核心代码→用户GitHub同步→远程Linux持有权重、数据与GPU。没有自动安装、联网、commit/push或提交GPU。

## 固定权重与实际推理

| CLI模型 | 固定训练run | schema/步 | 推理 |
|---|---|---|---|
| loop | formal_20261214_121110823484145 | schema7/8526/[1,0] | L9～22两遍、最终T2、42block |
| baseline | formal_20261213_224842823918283 | schema2/8526/[1,0] | 原28层单遍 |

固定文件在registry.py中，不搜索latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_l9_22x2_audioKV_delta_ce_addlora_r16a32_bm1_w02w08_bf16_1epoch_gbs32_8gpu3090_v1/formal_20261214_121110823484145/formal/checkpoints/model--step-8526.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1/formal_20261213_224842823918283/formal/checkpoints/model--step-8526.ckpt
```

从models/Eureka发布模型完整strict初始化对应真实TrainingModel，再mmap/weights_only读取完整训练checkpoint。核schema/route/step8526/oneepoch/cursor[1,0]/实际rows几何和完整recipe/adapter/合同checksum、初始化资源SHA、冻结原值/摘要、每tensor键shape-dtype-finite、具名训练参数库存及embedding/head绑定。恢复全部学得state并逐值比较：loop包括primary/pass2及P/RMSNorm/b2/e2，baseline全部primary。原参数BF16、新增参数FP32保持，不merge/重置。只恢复模型；不构造optimizer、不恢复moments/scheduler/RNG、不读取S2库；历史训练source/data seal只记录溯源，评测绑定当前实际执行源码。

正式推理直接调用实际训练decoder。loop第一遍完整序列、第二遍所有nonaudio更新，只复用本物理层首次post-RoPE Audio KV（token_type_ids==3），第二遍Base＋同一primary＋独立pass2；学得gate/重入不重置。仅最终T2 Coda/FinalNorm/head，不取T1、不混合出口、不计算训练loss。baseline原28层及primary LoRA。每步核42/28轨迹、一次FinalNorm和loop的additive bank/Audio KV宽度。
两个decoder原本禁止外部cache，故首版统一逐token**完整前缀重算**，每次loop前向的内部首次Audio KV重新建立，不跨token持有。每次生成原生音频编码/音频MoE仅一次（首题重复生成校验另编码一次）；追加已生成token embedding继续全前缀decoder。此方式较增量cache慢，保持真实训练前向语义。

## 输入与生成

MMAU完整test-mini1000原Parquet物理顺序、MMAR完整1000原metadata顺序、ADQA完整eval3000 JSONL物理序。复用既有readers/artifact audit，全部ID/原问题/原槽顺序和空槽/重复项保持，不取MMAR995分析子集、不按表现筛题。
原题面`Question a) option b) option ...`，Eureka原tokenizer/audio-first chat template、enable_thinking=False、原生assistant空think generation prefix，与S2训练拼接保持。没有旧eval的reply-only句，没有letter-only、Samsone小写ASCII清洗或answer cue，GT不传生成函数。
原SoundFile FP32→native mono/16k→pad1280→numpy mel128/chunk3000全录音，无Samsone30秒/audio50/500token规则。超过32768完整录音+prompt+512上下文明确失败、禁止截断。

两模型同BF16 autocast/SDPA/eval/inference_mode、FP32新增参数、batch1、seed1234、TF32off。greedy/do_sampleFalse/beam1/max512，repetition_penalty1.05沿用旧Eureka评测，EOS151645/PAD151643，无额外停止词。完整词表预测，不限制到选项字母；按原生过滤ID<151676后decode(skip_special_tokens=True)，不额外strip。
第一题核same-shape训练最终出口与推理、重复前向相等，保存完整first_step_logits.pt；另完整重复该题生成核token/text/input一致。旧BF16 cached-vs-full跨形状阈值检查不适用于本无外部cache路径，也不做FP32替代正式生成。

## 两类评分

每组只生成一次，分别输出：

- first_option_report.json：归一化后首个输出选项字母准确率，不比较生成正文。沿用NFKC/casefold/空白/Markdown及常见答案标题处理，只解析开头首标签，不搜索解释里的后续字母；非法/空槽/空答及无法映射的GT计错，完整分母1000/1000/3000。同正文正确重复槽都可计对，映射GT只用于评分，不用于生成或解析预测。无法映射的GT记为unmapped_gold并列出原ID/行号/GT/选项，不中断评分，不猜标签或过滤分母；字母策略版本为v3。
- MMAU/MMAR：原官方evaluation.py读取**原始generated_text**，不剥标签或替换正文，保存official_evaluation.txt和predictions_fixed_order.json/predictions_official.json，必须完整1000分母。
- ADQA：既有adqa_choice_exact_text_or_explicit_label_v3的同一parse函数，原完整文本优先、显式原槽标签及匹配正文、保留空槽/重复/Unicode/音名规则，冲突计错；兼容既有native-choice别名仅用于评分，不用于Eureka输入规范化。保存scoring_report.json、predictions.json和predictions.csv；本地Top1，明确official_script=False。非法CSV答案留空，不从GT补答。

两个分数分别报告，不将首字母分数称为官方文本分数。字母与文本分歧可从原raw逐题复查。evaluation_report.json.scoring含first_option和text_score；完整分母包括空答/非法，失败不跳过样本。

## 六项正式提交

本地仓库根审阅同步：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_s2_checkpoint_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add native Eureka checkpoint MMAU MMAR ADQA evaluation"
git push
```

远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh loop mmau
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh loop mmar
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh loop adqa
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh baseline mmau
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh baseline mmar
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh baseline adqa
```

也可用下面一条代替六条（两种方式二选一）：

```bash
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all all
```

每组独立pdgpu-3090/1GPU/8CPU/32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1与Eureka环境。非DDP、无torchrun。all all最多同时保留一个CPU模型，每个checkpoint只加载一次，共用同三套数据catalog；两模型原生prompt摘要须相同。CPU完整模型及三套数据/题面准入和模型释放先于六次vc；模型失败隔离该模型三项、单数据集失败隔离该项，通过项继续。计算节点重新核checkpoint/data/prompt/scorer/source/environment身份并检查一张BF16 GPU。
纯预览不加载Torch/资产；仅CPU准入不提交GPU：

```bash
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all all --check-args
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all all --preflight-only
```

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_s2_checkpoint_eval_native_bf16_t512_v1/
  loop/formal_20261214_121110823484145/step-8526/{mmau,mmar,adqa}/
  baseline/formal_20261213_224842823918283/step-8526/{mmau,mmar,adqa}/
```

--output-root可统一改总目录；单项可覆盖dataset-dir/metadata-json/parquet/audio-root/evaluation-script/output-dir，checkpoint固定不覆盖。日志/提交报告在code/RSmol/log/eureka_s2_checkpoint_eval/。SUBMITTED只代表入队；每项完成须evaluation_report.status=PASS及rows_completed1000/1000/3000，两类评分分母一致。

## 续跑与CPU评分

相同命令/输出身份中断后只补缺失题，raw_generations.jsonl和progress逐题checksum/fsync；partial尾先备份再修复，完整坏行/错checkpoint或协议拒绝。输出锁防并发，路径按完整audio_root或dataset相对位置绑定及原编码SHA，支持hpc/cloudstorfs挂载别名。源/模型/数据变化需新输出目录，不覆盖旧结果。
完整结果在worker端普通重跑直接CPU评分，零新生成；以下明确只CPU重评分，无权重/音频/ML加载：

```bash
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all all --score-only
```

官方文本重评分仍需原官方scorer脚本；ADQA和首字母只需完整保存的raw/catalog/records。程序重核保存身份、完整覆盖和第一题证据。每项保存run_config/input_catalog/official_records/model_load_report/input_audit/raw/progress/first_step_logits及双评分，不只留下一个百分比。

### MMAR生成1000题后因GT映射失败的恢复

初版首字母评分遇到原GT无法映射时抛异常，阻止后续官方scorer。例如BV1NtQuYTELJ_00-00-00_00-00-26的原GT为American换行Colombian，原槽为American/Colombian。修复后首字母指标将此类行计错并保留完整1000分母、报告unmapped_gold；官方scorer继续收到原始完整1000行输出，原metadata不变。

同步本次评分修复后，无需重新推理，CPU一次补齐两个MMAR的双评分：

```bash
bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all mmar --score-only
```

如果还有旧版生成作业在运行，待其完成后再同步补丁，避免收尾的源码身份检查因共享代码更新而失败。

也可分别执行loop mmar --score-only和baseline mmar --score-only。仅显式--score-only接受初版已知producer源码SHA ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5；必须已有完整1000/3000 raw及正确checkpoint/run/protocol/catalog/records/逐行checksum/首题证据，未知producer、部分生成或身份不符仍拒绝，普通续推理不允许旧源码。保留原run_config及所有生成证据原字节，evaluation_report另记generation_source_sha256和scoring_source_sha256，区分原生成与修复后的评分。两模型汇总还核同一benchmark的first_option策略一致。

六项全部完成后，CPU汇总两模型同题面/同评分的结果：

```bash
bash code/RSmol/eureka_s2_checkpoint_eval/run.sh summary
```

总输出根生成comparison_summary.json和comparison_summary.csv，含六项首字母/文本准确率、分母、空答和长度停止数；题面或评分不一致明确拒绝比较。

## 离线验证边界

入口tests/validate_eureka_s2_checkpoint_eval.py，报告audit_reports/eureka_s2_checkpoint_eval_validation.json。真实小native28/Whisper2/MoE、完整Eureka tokenizer/151936头和WAV、真实序列化/mmap checkpoint恢复与原训练forward/逐步greedy；全1000/3000 reader/scorer/journal及六vc为显式合成夹具，生产资产准入边界明确替换。官方scorer为已有缓存原脚本；CPU音频ABI适配只测试。没有读取远程生产checkpoint或跑CUDA/NCCL/3090，不声称六项实际成绩、显存或吞吐已经验证。

2026-12-15初版完整离线CPU验证11/11通过、0跳过，行为测试286.530秒、含交付检查297.912秒。覆盖两个实际训练decoder、严格序列化恢复、原生输入与独立逐步greedy、六项完整条数/13题中断续跑/完成不重生成、独立CPU重评分、六个vc参数与失败隔离、真实Bash参数往返及六项汇总；143份既有源码保持、164条同步路径存在且未被Git忽略、原RM历史尾部保持。该初版受测源码身份为ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5；本次GT评分修复的验证见报告最新runs。开发时Windows测试环境空值恢复曾影响测试后的Git检查，已仅修正测试子进程环境隔离，最终整轮通过，历史保留在报告runs。

本次GT修复CPU定向回归4/4通过、0跳过，行为10.643秒/含交付检查43.726秒，源码身份4d2dd4155e9a95965d2701ca93a2b8f2994fad64bdc3624933d4c17b7e8891a2。覆盖真实报错GT及多答案/近似正文不猜标签、保留全分母和重复等价槽，两个显式初版源码1000行MMAR保存结果在独立无Torch/Transformers进程中调用原官方scorer、无源音频/权重条件下补齐全部评分文件及原始输出逐值保持；未知源码/错catalog或protocol/损坏raw或首题证据/999行不完整结果拒绝，普通续推理拒绝旧源码、当前源码仍通过，两模型汇总拒绝混合字母评分策略。两组保存结果为显式流程夹具，不是远程模型成绩。
