> 2026-12-22兼容更新：原三循环训练入口已原地升级为schema497第二epoch选项重排；本评测仍只接受原schema466/468。schema466的完整旧recipe从训练包contract_466.py原字节快照读取，parent_sources.json保留，授权变更的旧/新SHA记录在authorized_training_upgrade.json，其余严格校验保持。新497不由本入口评测。评测source身份已更新，运行中旧作业应完成后再同步；旧raw仍按原source绑定规则处理，不能改写旧配置强行混用。

# Samsone356M 三循环六槽 MeSH / 纯双循环：八项独立评测

本地 Windows 只改核心代码，由用户经 GitHub 同步到远程 Linux RSLAM；权重、数据、CPU预检及GPU执行都在远程。本包复制隔离既有 `samsone356m_direct_s2_ablation_eval`，保留四项 reader、scorer 和推理协议，旧训练、评测及MMAU-Pro清单工具保持原样。不会自动安装、下载、Git提交或提交真实远程作业。

## 两份精确 checkpoint

| model key | schema / stage | 实际解码器 | 物理 / 逻辑层 | 槽 / router / 新增参数 |
|---|---|---|---|---|
| mesh_l3_b6 | 466 / MESH_L3_B6_DIRECT_S2 | 对应训练包的 MeshDecoder | 32 / 62 | 6 / 8 / 46128 |
| loop_l2 | 468 / LOOP_STAGE2_FROM_RELEASED | 对应训练包的 LoopDecoder | 32 / 47 | 0 / 0 / 0 |

```text
mesh_l3_b6:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x3_6slot_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012143721659172/formal/checkpoints/model--step-4264.ckpt

loop_l2:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_loop_l14_28x2_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012713803341438/formal/checkpoints/model--step-4264.ckpt
```

两者都从原发布356M直接训练S2两轮、使用Stage1学习率，跳过本项目Stage1。各自固定来源与完整训练合同独立核验；不按相同4264合并、不查latest。每个模型9592条正式结果，八项共19184条。

## 模型恢复与实际前向

导入各自训练包的contract/model/recurrent，核schema/route/stage/完整recipe/实际rows geometry/两轮最终4264/cursor[2,0]/完成scheduler/context8192/合同摘要。initialization必须直接绑定原发布权重bytes及SHA，无项目Stage1/base_initialization组合。

默认发布参照 `models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256为 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。发布参照仅用于构造和冻结状态校验；安装对应训练解码器后，strict覆盖目标完整FP32模型，继承目标Projector、32层LM、FinalNorm及MeSH全部已学习的8个router weight/bias。不会重新施加初始L3_B6 bias。核全键/shape/dtype/有限值、冻结状态逐值与摘要、绑定embed/head、5或4具名参数库存，加载后逐tensor一致。

MeSH为L1–13→共享L14–28三遍→L29–32→一次FinalNorm/head，每次完整前向从m0原多模态嵌入、其他五槽零重建，全槽加性可写。router顺序为write_pre/read_pre、write_0/read_0、write_1/read_1、write_2/read_final；pre query/value为Prelude输出，每轮write/read query为本轮Core输入、write值为本轮Core输出。

纯双循环为L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，第一次L28输出直接进入第二次L14；无memory/router/gate/重注入/额外norm或中间head。其state键与原生32层相同，因此额外硬查精确LoopDecoder类、原module库存、零新增状态及47层轨迹，禁止当作原生单遍执行。

只恢复模型，不调用训练build，不构造/恢复optimizer、moments、训练scheduler、RNG或游标，不读取Stage1 checkpoint/训练manifest。完整checkpoint读取与SHA仍有I/O。CPU预检和GPU之间绑定源权重/数据/scorer/源码；运行时不要更新checkout。

## 四项输入和评分

| task | 默认输入（位于远程用户home下） | 题数 / 顺序 | scorer |
|---|---|---|---|
| mmau | data/MMAU_test_mini/test_mini.parquet、mmau-test-mini.json | 1000，Parquet物理序 | 原evaluation.py |
| mmar | data/MMAR/MMAR-meta.json、mmar-audio | 1000，metadata原序 | 原code/evaluation.py |
| mmau_pro_mcq | data/MMAUpro/manifests/mcq_textmatch_v1、test.parquet、data/... | 4592，封存源序 | 已有MMAR string_match迁移 |
| adqa | data/ADQA/eval.jsonl及相对audio_path | 3000，JSONL原序 | 既有adqa_choice_exact_text_or_explicit_label_v3本地Top1 |

MMAU优先原官方音频，否则使用原Parquet encoded bytes。MMAU/MMAR原生成字符串直接交原scorer，完整1000分母；沿用已有成功FP32 native参考审计metadata、题选prompt/GT/音频和scorer，默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，可用reference-root指定受支持的已有成功356M参考。报告记录参考HF cache与当前全前缀无cache执行方式的区别。

MMAU-Pro复用已READY/VERIFIED的4592 MCQ清单：5305源/713排除/5039唯一音频/0非法，固定seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`。不重新筛题或解压；保留其绑定的data.zip、原2至11选项（含空/重复槽）和原多音频顺序。CPU重核manifest/源摘要，并流式读取约49GB encoded音频内容SHA及SoundFile文件头；worker及每题消费前后再核内容/头。支持hpc_stor03/cloudstorfs挂载别名。

Pro评分原MMAR登记SHA及AST的string_match，原文本/GT/全choices直传，不预提字母或按GT改写。结果明确为MCQ transferred string-match，非官方NV-Embed分数、非5305总分；无需NV-Embed/Qwen/NLTK。ADQA保持既有v3正文优先、唯一native alias/原槽标签和正文一致性、音乐Unicode及空重复槽语义，解析不读GT。所有任务空/非法生成计错，音频或执行错误停止并可续跑，不删题缩分母。

## 统一推理设置与限制

FP32/batch1/seed1234/eval/inference_mode/noAMP/noTF32；greedy单beam、max100新token、EOS0。每token重算完整多模态前缀和已生成token，无KV及跨前向memory复用。每次观察实际62/47层、8/0 router、一次FinalNorm、有限FP32和零cache。独立参考用三循环六槽显式列表方程或纯双循环显式分段原生层序列，不调用同一自定义forward作为参考。

音频沿原native SoundFile FP32→逐声道16k sinc→平均mono→每段独立首30秒/右补480000→Whisper50。原native lowercase/ASCII/prune、原题选序、精确 ` answer: `、decode/strip；无CoT或强制字母，GT/transcription/kwargs不入模型。完整prefix+100≤8192，不套500上限、不截断题选。

Pro的4162单/413双/17三音频题保留每段顺序；一次batched encoder/projector后按SEP/audio1/SEP/audio2/SEP.../prompt组合，LM batch1，prefix=1+51*N+prompt_tokens。首题、首双、首三各作3步独立logits/argmax参考及开关hook完整生成一致性。各段30秒后的内容未输入，spatial_audio325题原声道转mono；报告明确这些限制。62/47层调用不等FLOPs，两个模型同时改变循环次数与MeSH，分数差不能单独归因为MeSH。

## 用户本地Git同步

审阅sync_files后自行执行，清单含必要源码/资产/审计，不含权重、音频、测试临时目录或无关删除：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_direct_s2_loop_variants_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add 466 468 eight-task evaluation"
git push
```

## 远程提交：每模型一组四项

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# schema466 三循环六槽，预览后提交4个独立任务。
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6 --check-args
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6

# schema468 纯双循环，预览后提交另外4个独立任务。
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2 --check-args
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2
```

各项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1，mellow_c8204d8/Transformers4.54.1。每组CPU完整加载本模型一次核四catalog/native prompt，全部CPU模型释放后才vc。模型失败只阻止其四项，单dataset/reference失败只阻止该任务，vc失败继续其他项且整体非零。GPU保留容器隔离或明确调度ordinal，实际available且device_count=1才用cuda0。

以下all是上述两组提交的替代方式；可共享四份数据准入（含一次约49GB Pro读取），依次加载两CPU模型，最后提交八项。check-args只需标准库且不访问资产；preflight-only进行完整CPU检查但零vc：

```bash
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh all --preflight-only
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh all
```

## 八项单独提交命令（与组提交二选一）

```bash
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6-mmau
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6-mmar
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6-mmau_pro_mcq
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh mesh_l3_b6-adqa

bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2-mmau
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2-mmar
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2-mmau_pro_mcq
bash code/RSmol/run_samsone356m_direct_s2_loop_variants_eval_3090.sh loop_l2-adqa
```

也可按mmau/mmar/mmau_pro_mcq/adqa选两模型同任务。checkpoint/dataset/metadata/parquet/audio/manifest/scorer/output-dir覆盖仅限单模型任务；组可共同覆盖output-root/reference-root等。默认精确checkpoint无需另传。

## 八个输出目录、恢复、重评分与汇总

默认输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_direct_s2_loop_variants_eval_fp32_step4264_v1`：

```text
mesh_l3_b6/formal_20261221_012143721659172/step-4264/{mmau,mmar,mmau_pro_mcq,adqa}
loop_l2/formal_20261221_012713803341438/step-4264/{mmau,mmar,mmau_pro_mcq,adqa}
```

GPU日志独立 `code/RSmol/log/samsone356m_direct_s2_loop_variants_eval/<model>/<task>`，submission按target分目录，job名含model/task/token。保存run_config/input_catalog/raw_generations/progress/evaluation_report及各任务原predictions/scoring产物，严格绑定model/schema/route/run/checkpoint/source/catalog/native prompt/scorer/manifest。锁、逐题fsync/checksum、partial尾先备份后恢复；仅补同身份连续缺失后缀，完整坏行/跨模型混写拒绝。已完成重提不重新生成；中断后重提相同单项和参数即可。

每模型四项完成即可独立汇总，八项全完成后比较：

```bash
bash code/RSmol/samsone356m_direct_s2_loop_variants_eval/run.sh summarize mesh_l3_b6
bash code/RSmol/samsone356m_direct_s2_loop_variants_eval/run.sh summarize loop_l2
bash code/RSmol/samsone356m_direct_s2_loop_variants_eval/run.sh summarize all
```

各模型下evaluation_summary.json/csv，总根comparison_summary.json/csv。汇总重核raw摘要、完整覆盖、schema/run/step、每模型四项相同权重、参考锚点和复算分数；跨模型核同任务catalog/prompt tokens/逐段processed waveform/features/scorer/source，不要求学得Projector/prefix相同。总表列八分数及mesh_l3_b6减loop_l2百分点差，缺项/失败/混写拒绝。

```bash
RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_direct_s2_loop_variants_eval/run.sh score --source-output-dir "$RESULT"
```

ADQA/Pro重评分和所有summary仅标准库；MMAU/MMAR还调用原scorer CLI及原依赖，不加载模型或解码音频。可指定与生成时SHA相同的evaluation-script；原始生成文本保持不变。

## 本地离线验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_direct_s2_loop_variants_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

先单独验收schema466、再schema468，随后联合检查。实际训练producer的小32层模型真实FP32更新、原checkpoint validator、strict模型-only恢复、学得router继承/冻结tie和错来源拒绝；生产960/FF2560/15:5 meta库存、三循环六槽与纯双循环独立eager/SDPA参考、真实WAV/重采样/mono/逐段30秒/SEP、完整BPE与8192边界。全19184条生成夹具经过真实reader/Parquet/原缓存scorer、Journal续跑与汇总；两CPU释放先于八mock vc、失败隔离、禁ML preview/score/summary和真实Bash链验证。

已有离线依赖，无安装或下载。测试启动器仅排除本地ABI不兼容TorchAudio原生扩展，保留真实纯Torch sinc与SoundFile；生产后端不改。小encoder/features、发布构造、完整题库生成、CUDA与vc为明确夹具，不代表生产权重/真实完整音频/CUDA显存吞吐或准确率已实测。最终证据在audit_reports对应validation/delivery JSON。
