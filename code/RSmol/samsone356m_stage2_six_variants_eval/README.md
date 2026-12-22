# 六份Samsone356M Stage2 checkpoint的24项独立评测

本地Windows修改核心代码，用户经GitHub同步到远程Linux RSLAM；权重、数据和生产CPU/GPU执行均在远程。本包复制隔离既有四任务评测，旧训练/评测/MMAU-Pro清单工具不改。不自动安装、下载、Git提交或真实vc提交。

## 六份精确checkpoint

全部固定最终4264，不查latest、不按相同步数合并。层号1-based含端点；32物理层始终保留，Core复用同一Parameter，FinalNorm/head各一次。

| model key | schema / stage | Core | 逻辑层 / 槽 / router | 新增参数 | 初始化 / Choice CE权重 / U |
|---|---|---|---|---|---|
| nonloop_choice_ce01 | 473 / NONLOOP_DIRECT_S2_CHOICE_CE01 | 原生32层各一次 | 32 / 0 / 0 | 0 | 发布直训S2 / 0.1 / False |
| mesh_choice_ce01 | 474 / MESH_R2M5_DIRECT_S2_CHOICE_CE01 | L14–28两遍 | 47 / 5 / 6 | 28830 | 发布直训S2 / 0.1 / False |
| mesh_final_read_output | 469 / MESH_FINAL_READ_OUTPUT_STAGE2 | L14–28两遍 | 47 / 5 / 6 | 33630 | Stage1最终23086→S2 / 0.0 / True |
| mesh_l10_24 | 481 / MESH_L10_24_DIRECT_S2 | L10–24两遍 | 47 / 5 / 6 | 28830 | 发布直训S2 / 0.0 / False |
| mesh_l10_28 | 482 / MESH_L10_28_DIRECT_S2 | L10–28两遍 | 51 / 5 / 6 | 28830 | 发布直训S2 / 0.0 / False |
| mesh_l14_24 | 483 / MESH_L14_24_DIRECT_S2 | L14–24两遍 | 43 / 5 / 6 | 28830 | 发布直训S2 / 0.0 / False |

各自精确路径：

```text
nonloop_choice_ce01:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010729996066253/formal/checkpoints/model--step-4264.ckpt

mesh_choice_ce01:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010738292447688/formal/checkpoints/model--step-4264.ckpt

mesh_final_read_output:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_final_read_output_stage2_5slot_fp32_2epochs_gbs128_rf6e5_v1/formal_20261222_000928247176230/formal/checkpoints/model--step-4264.ckpt

mesh_l10_24:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l10_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010854588024350/formal/checkpoints/model--step-4264.ckpt

mesh_l10_28:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l10_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010902163003239/formal/checkpoints/model--step-4264.ckpt

mesh_l14_24:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_010910036951267/formal/checkpoints/model--step-4264.ckpt

```

## 模型-only恢复与六条路线的区别

默认initial-checkpoint始终是发布参照models/Samsone/samsone_356m_model_bf16.ckpt，位于远程用户home下，SHA256为8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8。仅用于构造/冻结校验；建立各自完整目标decoder及所需U库存后strict覆盖最终4264模型，完整继承Projector/LM32/FinalNorm/六router/U，不重施初始bias或将学得U归零。

五份direct-S2核contract.initialization为发布bytes/SHA且无Stage1/base组合。469单独核initialization为记录的Stage1 bytes/SHA、base_initialization为发布参照。其训练登记Stage1源是samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt。评测不重新读/迁移该Stage1文件；记录最终合同来源身份，不声称本次重验Stage1内容。

每版按自身训练contract/model核schema-route-stage、完整recipe（Choice CE系数、Core范围、final-read公式/epsilon/各LR）、实际rows geometry、两轮4264/cursor[2,0]/完成scheduler/context8192/合同摘要。核完整state键/shape/FP32有限值、冻结逐值checksum、tied embedding-head、4/5/6具名参数库存及加载逐tensor一致。只model-only，不调用训练build/TrainingModel、不构造或恢复optimizer/moments/训练scheduler/RNG/游标、不读训练manifest；完整checkpoint读取及SHA仍有I/O。

473/474的Choice CE仅属于训练。评测自由生成，不计算训练loss、不限定a/b/c/d，也不将Pro限制为四选项。

三个范围版本state键/shape相同，按schema/完整recipe/精确训练decoder类和逐token实际轨迹区分。L10–24为1–9→10–24两遍→25–32，L10–28为1–9→10–28两遍→29–32，L14–24为1–13→14–24两遍→25–32，不套L14–28硬编码。

MeSH每完整forward重建m0原多模态embedding及四零槽，全槽加性写入；pre query/value为Prelude输出，各Core write/read query为本轮输入、write value为本轮输出。469仅最终read为softmax(W*x2+b+U*N(v2))：x2第二轮Core输入，v2第二轮Core输出，N=v*rsqrt(mean(v²)+1e-5)，FP32/逐token hidden轴/无可训练gamma-bias。先write_1更新memory，再最终read进入Coda；保留六router，U额外恰调用一次。独立参考显式计算列表memory、归一化和U，非零U夹具确认实际作用，不调用同一自定义forward作为证明。

## 四任务与一致推理设置

| task | 默认远程用户home下输入 | 每模型题数/顺序 | scorer |
|---|---|---|---|
| mmau | data/MMAU_test_mini/test_mini.parquet、mmau-test-mini.json | 1000，Parquet物理序 | 原官方evaluation.py |
| mmar | data/MMAR/MMAR-meta.json、mmar-audio | 1000，metadata原序 | 原官方code/evaluation.py |
| adqa | data/ADQA/eval.jsonl及原相对audio_path | 3000，JSONL原序 | 既有adqa_choice_exact_text_or_explicit_label_v3本地Top1 |
| mmau_pro_mcq | data/MMAUpro/manifests/mcq_textmatch_v1、test.parquet、data/... | 4592，封存源序 | 已有MMAR string_match迁移 |

每模型9592，六模型共57552条正式结果。MMAU优先原官方音频，否则原Parquet encoded bytes。MMAU/MMAR原始生成字符串直交原CLI，完整1000分母；保留成功FP32 native参考的metadata/题选prompt/GT/encoded音频/scorer审计，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}，可用reference-root指定受支持的已有成功356M参考。报告记录参考HF cache和当前full-prefix无cache区别。

Pro复用已验证5305源/4592MCQ/713排除/5039唯一音频/0非法清单，seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42；无需重新解压或生成manifest，保留绑定data.zip。原2至11选项含空重复槽、多音频/源序保持。CPU verify并流读约49GB encoded SHA/SoundFile header，worker及逐题前后再核内容和头，完整相对路径+SHA支持hpc_stor03/cloudstorfs挂载别名。评分原MMAR登记SHA+AST的string_match，原文本/GT/全choices直传，不预抽字母或按GT改写。明确MCQ transferred text-match、非官方NV-Embed/非5305总分，无需NV-Embed/Qwen/NLTK。

ADQA原v3正文优先/唯一native alias/原槽标签与正文一致，音乐Unicode及空重复槽语义保持，解析不读GT。空/非法输出计错，音频或执行错误停止可续跑，不跳题缩分母。

FP32/batch1/seed1234/eval/inference_mode/noAMP-TF32，greedy单beam/max100新token/EOS0，每token重算完整多模态prefix+已生成token，无KV或跨forward memory。每forward核实际32/47/51/43层轨迹、0或6router、U0或1次、FinalNorm1次、有限FP32。native lowercase/ASCII/prune、原选项顺序、精确 answer: cue及decode/strip不变；不加CoT强制字母，GT/transcription/kwargs不入模型，完整prefix+100≤8192/no500/no截题选。

SoundFileFP32→逐声道16k sinc→平均mono→各段首30秒/右补480000→Whisper50。Pro4162单/413双/17三音频逐段独立原序处理，encoder/projector每题一次batched编码、原native SEP组合、LM batch1、prefix=1+51*N+prompt_tokens。首题/首双/首三各3步独立logits/argmax参考及开关hook完整生成一致。报告明确各段30秒后未输入、spatial325题转mono、层调用非等FLOPs；六模型同时涉及初始化/LR/损失/Core/U差异，不自动作单因素因果归因。

## 用户本地Git同步

审阅sync_files后自行执行；清单含必要已有代码、新实现、小型资产、测试审计文档，无权重音频或临时目录/无关删除。

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_stage2_six_variants_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add six Stage2 checkpoints with 24 isolated evaluations"
git push
```

## 远程六组提交：每组四个独立单卡任务

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 参数预览，不读资产/不提交。
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh all --check-args

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh nonloop_choice_ce01
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_choice_ce01
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_final_read_output
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_24
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_28
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l14_24
```

各组CPU完整加载本模型一次核四catalog/native prompt，模型释放后才vc。all共享四数据准入（Pro约49GB只一次），依次六模型、一次仅一个，全部释放后才24个vc。模型失败仅阻其四项，单数据/参考失败仅阻该task，vc失败继续其他且整体非零。pdgpu-3090/1GPU8CPU32G/1node/原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、mellow_c8204d8/Transformers4.54.1。GPU保留容器隔离/明确调度ordinal，available且device_count1才cuda0。CPU/GPU五重绑定数据/原生prompt/资产/权重/源码，运行中不要更新checkout。

以下all为六组替代入口，勿重复提交。preflight-only完整CPU零vc：

```bash
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh all --preflight-only
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh all
```

## 24条单项命令（与组提交二选一）

```bash
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh nonloop_choice_ce01-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh nonloop_choice_ce01-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh nonloop_choice_ce01-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh nonloop_choice_ce01-mmau_pro_mcq

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_choice_ce01-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_choice_ce01-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_choice_ce01-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_choice_ce01-mmau_pro_mcq

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_final_read_output-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_final_read_output-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_final_read_output-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_final_read_output-mmau_pro_mcq

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_24-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_24-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_24-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_24-mmau_pro_mcq

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_28-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_28-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_28-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l10_28-mmau_pro_mcq

bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l14_24-mmau
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l14_24-mmar
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l14_24-adqa
bash code/RSmol/run_samsone356m_stage2_six_variants_eval_3090.sh mesh_l14_24-mmau_pro_mcq

```

也可按四task选六模型同任务。checkpoint/dataset/metadata/parquet/audio/manifest/scorer/output-dir覆盖限单模型-task，组可共同覆盖output-root/reference-root；默认精确checkpoint不需另传。

## 输出、恢复、重评分与汇总

独立根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_stage2_six_variants_eval_fp32_step4264_v1/<model>/<各自源run>/step-4264/<task>`，日志 `code/RSmol/log/samsone356m_stage2_six_variants_eval/<model>/<task>`，submission按target分目录，24输出与此前无交集。

保留run_config/input_catalog/raw_generations/progress/evaluation_report及各原predictions/scoring产物。绑定model/schema/route/run/checkpoint/混合初始化/catalog/native prompt/scorer/manifest/source，锁/逐题fsync-checksum/断尾先备份恢复；仅补同身份连续缺失后缀，完整坏行/跨模型混写拒绝。已完成重提不生成，中断重提相同单项和参数即可。

每模型四项完成即可独立汇总，不等其他模型；全24项完整PASS后总表：

```bash
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize nonloop_choice_ce01
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize mesh_choice_ce01
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize mesh_final_read_output
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize mesh_l10_24
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize mesh_l10_28
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize mesh_l14_24
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh summarize all

RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_stage2_six_variants_eval/run.sh score --source-output-dir "$RESULT"
```

各模型evaluation_summary.json/csv，总根comparison_summary.json/csv列24分数及初始化/choice_weight/Core/逻辑层/槽/router/U。重核完整raw摘要、覆盖/schema/run/来源身份、同模型四项同权重、参考锚点及独立复算分数；跨模型核同task catalog/prompt tokens/逐段processed waveform-features/scorer/source，不要求已学Projector/prefix一致，缺项/失败/混写拒绝。不自动写误导性统一baseline差值。ADQA/Pro重评分和所有summary仅标准库；MMAU/MMAR还调用各原scorer CLI及原依赖，不加载模型或解码音频。可指定与生成时SHA相同的evaluation-script，原始生成不改。

## 本地验证范围

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_stage2_six_variants_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
.\.hrm_test_runtime\Scripts\python.exe -B tests/check_samsone356m_stage2_six_variants_eval_delivery.py
```

按用户顺序六模型各3项独立恢复/错误合同-state拒绝/eager-SDPA前向参考，再联合检查。小32层真实FP32梯度更新后由各训练producer/validator形成合成最终4264元数据payload；strict学得router/U/冻结tie和4/5/6库存、960/FF2560/15:5 meta参数量、三范围同库存精确decoder/范围互拒、非零U作用与顺序、Choice CE自由生成不调用训练loss。真实WAV/SoundFile/纯Torch sinc/mono/每段30s/有序SEP、EOS100/完整BPE/>500与8192边界；完整5305来源/5039微型WAV、24项57552生成夹具经真实reader/Parquet/原缓存scorer/ADQA v3/Pro matcher/Journal、完成复用和禁ML CPU score-summary。六CPU释放先于24mock vc及模型/数据/vc/prompt失败隔离、真实Bash参数链和GPU环境选择。

已有离线依赖无安装下载。仅测试启动器排除本地ABI不兼容TorchAudio原生扩展，保留真实纯Torch重采样和SoundFile，生产后端不改。发布构造、tiny encoder/features、全题库生成、CUDA和vc为明确夹具；生产权重/完整真实音频/CUDA显存吞吐/准确率未本地实测。最终证据在audit_reports对应validation/delivery JSON，本地CPU通过不等于生产GPU已通过。
