# Samsone134M SPRI Stage1：MMAU / MMAR / ADQA

隔离复用 `samsone356m_twopass_option_orthograd_eval` 的三项数据/评分/续跑/提交流程；
只新增schema42模型恢复及native30 MoE增量mask适配。旧训练、评测、vendor和producer不修改。
本地Windows维护代码→用户GitHub→远程Linux持有权重/数据/音频/GPU；不自动提交Git或生产任务，不安装依赖。

固定唯一checkpoint，不扫描latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt
```

## 恢复与推理

严格核schema42/route/step11543/cursor[1,0]/stageB/1epoch/FP32、完整原recipe、1477384行对应geometry、scheduler游标和合同自身checksum。
先从原发布 `models/Samsone/samsone_134m_model_bf16.ckpt` 完整构造134M，再安装L6–25 Shared1＋Routed4/Top2并strict恢复全部权重。
核全部键/shape/dtype/finite、冻结encoder/pooler/SEP/绑定embedding-head、冻结checksum、五组具名参数库存及加载后逐值相同。
发布SHA必须等于checkpoint保存的初始化SHA；训练源码/数据摘要仅溯源，不要求评测源码等于历史训练源码。
不新建optimizer、不恢复moments/scheduler/RNG、不读训练清单或初始化artifact、不重新SVD。

30层/30个原生KV槽、576宽/1536 FFN/9:3 GQA/34111词表；无循环或动态负载重平衡。
每个token按原Router Top2重新归一选中权重，加上原Shared输出。辅助loss不参与推理。
评测局部mask bridge在prefill给MoE完整有效query mask；增量/分块只给当前query对应mask，attention仍使用完整历史mask。
检查20层MoE实际路由token数、30层KV长度/FP32/独立存储及cache位置；每次forward、每题及异常退出均清理临时统计和hook。
不修改训练模型的mask逻辑或MoE数学前向。

每项首题对实际音频前缀做prefill＋两步增量，与同一训练MoE权重无cache完整重算对照，
`rtol=atol=1e-4`且argmax相同；保留每步实际误差。
另做有/无观察器的完整生成IDs/text/prompt/prefix一致性验证，正常每题只编码一次音频，首题诊断有额外调用。

## 此前评测协议保持

| benchmark | 完整覆盖 | 评分 | 每任务资源 |
|---|---:|---|---|
| MMAU test-mini | 1000，原Parquet物理序 | 原官方脚本，原始生成文本 | 3090×1 / 8CPU / 32G / 1node |
| MMAR | 1000，原metadata序/空槽保留 | 原官方脚本，原始生成文本 | 同上 |
| ADQA eval | 3000，原JSONL物理序 | 原本地Top1解析v3，非官方脚本 | 同上 |

FP32、batch1、seed1234、eval/inference_mode、无AMP/TF32。
SoundFile FP32→各声道先重采样16k→mono→首30秒/右补480000→原Whisper50＋两learned SEP。
题目和选项原序/原编号，native小写ASCII规范化，精确追加 ` answer: `；不加chat、CoT或只答字母指令。
原公开Samsone API/HF greedy/单beam/native cache/最多100新token/EOS0停，原token映射/decode/strip。
完整前缀加100须容纳于原生上下文，不套训练500，不截题。GT不传给generate。
完整CoT训练可能增加解释或达到100token上限：保留原文评分，报告eos_stops/max_new_tokens_stops/empty_answers，不事后抽取答案或改变上限。

MMAU/MMAR默认成功原134M FP32参考根：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_eval_fp32_v1/float32`。
每项要求run_config/input_catalog/evaluation_report三artifact及完整1000官方评分PASS，
逐题核ID/原题/原选项/GT metadata/原prompt/音频编码内容和scorer身份；不要求跨模型权重或多模态prefix相同。
可用 `--reference-root` 指向已有成功原356M结果根，协议检查保持。
ADQA原 `data/ADQA/eval.jsonl` 和dataset相对音频，不依赖MMAU/MMAR参考。
ADQA沿用 `adqa_choice_exact_text_or_explicit_label_v3`，完整正文优先、唯一native别名、原槽标签/正文一致性，
保留音乐音名/Unicode/重复/空槽语义，解析不读GT；空答或非法计错、保留3000分母，CSV无效项留空不猜答案。

## 同步与提交

本地仓库根，由用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_stage1_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone SPRI stage1 final-checkpoint benchmark evaluation"
git push
```

远程仓库根，一次提交三个独立单卡任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh all --check-args
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh all
```

或分别提交，与all二选一：

```bash
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh mmau
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh mmar
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh adqa
```

默认队列pdgpu-3090，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和 `mellow_c8204d8`，不更换依赖。
all完整CPU加载本模型一次，在同一模型上做三完整catalog和原生文本准入，释放模型后才提交三项。
模型失败零提交；单数据集/参考/提交失败分别记录，其余通过项继续。
`--check-args`无ML导入/不读权重数据；只CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh all --preflight-only
```

允许 `--initial-checkpoint`、`--text-model-dir`、`--whisper-dir`、`--reference-root`、`--output-root`。
单项可显式覆盖checkpoint所在位置/数据路径/output-dir，仍须相同schema/route/最终step；all不允许含混的单数据集覆盖。
CPU绑定checkpoint/source/assets/catalog/native-prompt，节点重新核验；输出禁止放到训练checkpoint、数据或旧参考结果内部。

## 输出与恢复

默认新根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri_stage1_eval_fp32_step11543_v1/
  spri4_l6_25_full_cot/formal_20261217_012050081194372/step-11543/{mmau,mmar,adqa}/
```

提交报告/JOB日志在 `code/RSmol/log/samsone_spri_stage1_eval/`。
各项保留run_config/input_catalog/raw_generations/progress/evaluation_report；首题含cache_reference及MoE query轨迹。
MMAU/MMAR另有官方预测JSON及official_evaluation.txt；ADQA有scoring_report和predictions JSON/CSV。
完整根相对音频身份＋编码SHA兼容hpc/cloudstorfs挂载别名，不用basename替代路径，变化仍拒绝。
原输出锁、逐题fsync/checksum、partial尾备份后恢复、同身份只补缺题、完成后不重生成保持。
源码/checkpoint/数据/题面变更拒绝混写。

完成须三份evaluation_report.status=PASS且rows_completed=1000/1000/3000；
MMAU/MMAR还须official_evaluation PASS/reported_rows1000，ADQA scoring PASS/total3000。
SUBMITTED仅表示入队，不等于评测完成。

完整ADQA raw可不读权重/音频、仅CPU重评分，保留原raw另写v3目录：

```bash
bash code/RSmol/samsone_spri_stage1_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri_stage1_eval_fp32_step11543_v1/spri4_l6_25_full_cot/formal_20261217_012050081194372/step-11543/adqa
```

## 本地验证边界

已有依赖，服务器对应Transformers4.54.1，不安装：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_spri_stage1_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

真实小native30与非零专家、eager/SDPA六增量和多token分块、501长前缀、独立显式Top2/Gate-Up-Down参考、
原生因果性和错误cache/mask拒绝、完整34111 BPE/真实WAV/公开HF EOS100/跨题与异常清理；
576宽9:3 GQA真实短前向及完整1536 FFN meta库存；实际schema42 payload序列化及只模型恢复/冻结/绑定/库存拒绝。
合成完整5000题实际reader/scorer/journal与13条中断恢复，挂载别名、单CPU准入/三任务提交及失败隔离。
音频encoder/features、生产发布构造接口、全题流程模型输出/资产准入和vc为明确夹具，不能称真实准确率或生产GPU已测。
Windows既有torchaudio ABI适配仅在测试启动器；旧来源保护摘要见parent_sources.json。
验收与交付报告：`audit_reports/samsone_spri_stage1_eval_{validation,delivery}.json`。

最终完整本地CPU **23/23通过，0skip**，主体300.788秒/含检查307.280秒，Transformers4.54.1。
测试期间受测源码不变，185份原有来源文件原字节保持；此前另有4.57.6定向兼容回归。
未读取远程生产checkpoint、未运行CUDA/真实准确率或提交vc任务。
