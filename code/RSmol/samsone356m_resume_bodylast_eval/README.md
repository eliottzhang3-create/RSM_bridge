# schema499 T1续训与schema498正文末Query：八项独立评测

Windows本地维护核心代码，经用户GitHub同步到远程Linux RSLAM；生产checkpoint、数据及单3090评测均在远程。复制隔离samsone356m_mesh_permute_acoustic_eval，复用原生32层及四项原reader/scorer；原训练/评测/数据准备/Pro清单不改。无自动安装下载、Git暂存commitpush、远程访问或真实vc提交。

## 两份精确目标

| key | schema / experiment | 架构与训练来源 | 固定run |
|---|---|---|---|
| t1_resume3000_original | 499 / T1_RESUME3000_ORIGINAL | 原生32层、0槽0router；原491 step3000完整续训 | formal_20261223_170333200377444 |
| acoustic_bodylast_qnorm | 498 / ACOUSTIC_BODYLAST_QNORM | L14–28两循环/47逻辑层、5槽6router/373854新增；旧498 step214模型初始化后新两轮 | formal_20261223_154945359977161 |

```text
t1_resume3000_original:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_170333200377444/formal/checkpoints/model--step-4264.ckpt
acoustic_bodylast_qnorm:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_154945359977161/formal/checkpoints/model--step-4264.ckpt
```

499 stage=T1_RESUME3000_ORIGINAL_S2，498 stage=MESH_L14_28_ACOUSTIC_BODYLAST_QNORM_DIRECT_S2。准确完整recipe/schema/route/stage/experiment/seed/训练视图/geometry/最终4264-cursor[2,0]/8192/完成scheduler/合同摘要；完整FP32 state键shape/有限值/冻结逐值checksum/tied embedding-head/4或7具名训练参数库存、加载逐tensor一致均校验。只最终模型恢复，不调用训练build/TrainingModel，不创建恢复Adam/scheduler/RNG或数据游标，不读取/重建训练manifest/index，不重跑训练。

499仍继承step3000之前的重排训练历史。原N272824/2132步每轮时，源cursor[1,868]，历史曝光383928，后续1264更新/161720曝光使用原manifest选项与gold；源之前不改，不能称整个第二轮从未重排。498是从旧214模型参数重新完整训练两epoch，不是只续214之后；与旧发布初始化498虽然schema/route相同，完整recipe及初始化身份不同，严格互拒。

## 来源校验及需要保留的文件

initial-checkpoint始终默认发布models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，仅离线构造和冻结参照。先完整加载发布模型转FP32，才安装准确训练MeshDecoder，因此不使用no_init未赋值内容，也不将最终FP32权重舍入BF16。随后strict恢复用户指定最终4264，已学router/QKVO/gamma全保留，不重新归零O/设gamma或bias。

按计划额外只读核验两份已有训练来源文件，默认provenance-checkpoint分别为：

```text
499来源：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt
498初始化来源：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_015051626117189/formal/checkpoints/model--step-214.ckpt
```

核完整文件bytes/SHA等于最终checkpoint记录，mmap/weights_only读取原source_contract_491.json或source_contract_498.json绑定的schema/route/stage/step/旧recipe/code/合同摘要、同dataset seal/geometry/context/发布祖先、source cursor/scheduler元数据/具名库存及冻结摘要。499另核continuation内source path（支持hpc_stor03/cloudstorfs别名）、source contract SHA、源3000/cursor/历史及剩余曝光；498最终initialization对应源214身份。源文件读取前后再核SHA；源模型和源训练状态均不load_state_dict、不恢复。

来源核验需要额外I/O；CPU准入每模型一次，GPU worker再验证。文件若仅换挂载，可在完整模型-task目标用--provenance-checkpoint指定内容相同的路径，不能用另一个checkpoint替代。无需重新准备数据。CPU重评分及汇总使用保存的provenance_admission/continuation，不要求再访问远程源checkpoint。

## 498正文末Query

复用本训练包准确MeshDecoder/AcousticRetrieval/QueryRMSNorm类，32物理层、L1–13→L14–28共享两遍→L29–32→一次FinalNorm/head，5槽6router28830；声学QKVO/gamma345024，累计373854。

每个选项只选实际评测规范化后的正文最后一个非空白字符所在完整BPE token，标点属于正文；纯a)标签、尾空白、Question/Audio/SEP/answer cue及生成后缀不选。空或Unicode移除后无正文时末位置-1/no query/no injection，整题无Query也保留原题和评分，不回退标签或GT。重复正文按原槽分别定位，不按正文搜索或猜a)边界，不读gold/transcription。

从结构化question/choices精确复现已有prompt，经实际推理lower→移除非ASCII→空白压缩→重复符号规则传播字符归属，再按完整原BPE offsets建立option_ids/body_token_ids/body_end_positions；不改prompt或分段分词。训练normalizer规则顺序不同，所以不直接调用训练encode_record。支持2–11选项、空/重复/嵌套标签/Unicode/尾标点；跨区域非空白token歧义报错，不跳题。CPU/GPU绑定同一body-last query SHA，raw保留三类位置及自身SHA，纯CPU评分也核一致性。

Query=已学Linear960→128(RMSNorm(Core1直接输出的正文末位置))，eps1e-5/gamma保持；K/V由同一次冻结Whisper raw1500的masked Pool10→每段150产生，4heads×32检索后O128→960，delta仅scatter到对应正文末位置，Core2输入为原X2+delta，不广播。write_1/read_final仍用未注入原X2作query，write value取实际Core2输出。

原Pool30→50→Projector/SEP前缀保持，1–3段原序、一次batched Whisper/projector。有效长度取真实mono/crop后的sample mask，不按非零振幅计长；ceil(samples/320)有效帧/部分bin实际帧均值/空bin排除。每full-forward显式传features/audio_mask/option_mask，生成后缀追加False；只在本题生成内复用音频context，不留hidden/KV/memory。首题/首双/首三3步独立密集四头+MeSH列表方程reference，以及开关hook完整生成一致。临时hook/generate成功失败均还原。

## 四任务和统一设置

| task | 每模型题数 | scorer |
|---|---:|---|
| mmau | 1000 | 原MMAU test-mini evaluation.py |
| mmar | 1000 | 原MMAR code/evaluation.py |
| adqa | 3000 | 原adqa_choice_exact_text_or_explicit_label_v3 |
| mmau_pro_mcq | 4592 | 已有MMAR string_match迁移 |

每模型9592、共19184条正式生成/8独立任务。两份均原S2 v2，未加入ADQA1000；ADQA完整3000为分母，不做484的2000/1000划分。MMAU/MMAR保持原reader、题选/GT/音频/scorer及成功native FP32参考校验，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可--reference-root指定受支持已有356M参考；参考HF cached与当前full-prefix差异明确记录。

Pro沿5305源/4592MCQ/713排除/5039音频和seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42，原清单不重筛/不重解压。原2–11槽/1–3段/data.zip绑定/编码SHA及header准入/逐题前后核保持。原生成/GT/全部choices直接交MMAR matcher，不预抽字母；MCQ迁移口径非官方完整Pro分数，无需NV-Embed/Qwen/NLTK。空非法输出计错，音频或执行错误停止可续跑，不跳题缩分母。

统一FP32/batch1/seed1234/eval-inference_mode/noAMP-TF32、greedy单beam/max100/EOS0、逐token完整prefix重算/noKV。所有评测题选原序，不执行训练重排或continuation数据视图。native prompt/normalization/BPE/answer cue/decode-strip保持，prefix+100≤8192/no500/no截题选，无强制字母/CoT。SoundFile FP32→逐声道16k sinc→mono→每段首30秒/右补480000→Whisper50，native SEP/prefix1+51*N+prompt_tokens。30秒外音频未输入/spatial转mono/32与47层和额外声学计算不等FLOPs限制保持。

## 本地Git同步

审阅同步清单与共享暂存区后自行提交：

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_resume_bodylast_eval/sync_files.txt
git diff --cached --name-only
git commit -m "Add eight evaluations for T1 continuation and bodylast acoustic checkpoints"
git push
```

## 远程提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh all --check-args
# 可选：完整CPU准入，不提交GPU。
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh all --preflight-only
```

两组每组4项：

```bash
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh t1_resume3000_original
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh acoustic_bodylast_qnorm
```

八条单项，与组入口二选一：

```bash
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh t1_resume3000_original-mmau
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh t1_resume3000_original-mmar
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh t1_resume3000_original-adqa
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh t1_resume3000_original-mmau_pro_mcq

bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh acoustic_bodylast_qnorm-mmau
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh acoustic_bodylast_qnorm-mmar
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh acoustic_bodylast_qnorm-adqa
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh acoustic_bodylast_qnorm-mmau_pro_mcq
```

或all一次8项，勿与上面重复：

```bash
bash code/RSmol/run_samsone356m_resume_bodylast_eval_3090.sh all
```

默认pdgpu-3090/单GPU8CPU32G/1node/原镜像/mellow_c8204d8/Transformers4.54.1；保留CUDA容器隔离或明确ordinal，仅一实际可见卡才cuda0。all共享四数据准入（Pro约49GB编码SHA一次），CPU每模型依次加载核四catalog/native文本，498加全库正文末mask；所有CPU模型释放后才8vc。模型或来源失败仅阻该模型4项，单数据参考失败仅阻该task；vc失败继续其他且总体非零。check-args纯标准库零资产，preflight-only完整CPU零vc。路径覆盖限完整模型-task；组支持output-root/reference-root。运行期间不要更新checkout。

## 结果、恢复与CPU汇总

独立输出根outputs/RSmol/samsone356m_resume_bodylast_eval_fp32_step4264_v1/<模型key>/<固定formal>/step-4264/<task>，日志code/RSmol/log/samsone356m_resume_bodylast_eval/<model>/<task>，8目录互不重叠且隔离旧输出。run_config/input_catalog/raw_generations/progress/evaluation_report/原predictions-scoring保留，绑定最终权重/schema-route-run/训练来源与策略/固定eval/catalog/native prompt/bodylast mask/scorer/Pro seal/source。锁/逐行fsync-checksum/断尾先备份/坏完整行和混写拒绝；中断同单项参数重提只补连续后缀，完成重提不生成。

```bash
bash code/RSmol/samsone356m_resume_bodylast_eval/run.sh summarize t1_resume3000_original
bash code/RSmol/samsone356m_resume_bodylast_eval/run.sh summarize acoustic_bodylast_qnorm
bash code/RSmol/samsone356m_resume_bodylast_eval/run.sh summarize all
RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_resume_bodylast_eval/run.sh score --source-output-dir "$RESULT"
```

每模型evaluation_summary.json/csv和总根comparison_summary.json/csv核完整覆盖/raw/scorer/bodylast mask，同模型四项同checkpoint-source-恢复合同，跨模型同task原题/选项/prompt tokens/processed wave/features，不要求不同Projector/prefix相同。表保留32/47层、槽/router/声学参数、训练策略、来源schema-step、499历史与剩余曝光、498模型初始化标识。两者架构和训练历史同时不同，不计算单因素消融百分点差。ADQA/Pro score和所有summary纯标准库，不读取权重/音频/原训练数据或源checkpoint；MMAU/MMAR重评分另运行原CLI及其已有依赖。

## 本地验证范围

tests/validate_samsone356m_resume_bodylast_eval.py覆盖两个实际训练producer小32层FP32更新后合成4264元数据、严格最终模型恢复/4或7组库存/错误合同-state拒绝、来源491-3000与旧498-214的文件SHA及合同/race/错误dataset-geometry-frozen-inventory拒绝；原生32层及47层非零O/gamma独立eager-SDPA参考；正文末独立字符endpoint、重复/空/Unicode/尾标点/全空题noQuery、同位置delta及原X2 router、真实decoder100token后缀False/EOS、真实WAV/resample/mono/部分bin/多段50-150、真实四层WhisperTiny随机权重结构、完整BPE2–11/GT盲/8192，完整19184八任务生成夹具经真实reader/原scorer/Journal/续跑/禁ML CPU重评分汇总及CPU释放先于8mock vc/真实Bash入口。已有离线依赖，无安装联网；TorchAudio可选原生ABI适配仅测试启动器。

生产checkpoint/完整真实音频/CUDA显存吞吐准确率/真实vc未本地运行。发布构造、合成最终步数与源头部、tiny encoder/full generation/conda-vc均明确夹具，不将CPU夹具分数当生产结果。最终交付检查tests/check_samsone356m_resume_bodylast_eval_delivery.py，证据audit_reports/samsone356m_resume_bodylast_eval_{validation,delivery}.json、parent_sources/rm_before/sync_files；RM仅前插并保留全部旧字节。
