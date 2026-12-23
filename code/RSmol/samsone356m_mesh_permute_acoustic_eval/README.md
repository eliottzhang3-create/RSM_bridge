# 三个checkpoint的十二项独立评测

本地Windows修改核心代码，经用户GitHub同步到远程Linux RSLAM；生产权重、音频、CPU准入和单3090评测均在远程。本包复制隔离epoch2_permute_seed_eval，旧训练、评测、数据工具、MMAU-Pro清单均不改。不自动安装下载、Git暂存commitpush、远程访问或真实vc提交。

## 精确绑定

| key | schema / experiment | 架构 | 固定run |
|---|---|---|---|
| mesh_l2_permute | 495 / MESH_L14_28_EPOCH2_PERMUTE | L14–28双循环、47逻辑层、5槽6router、28830新增参数 | formal_20261223_002652361309614 |
| mesh_l3_b6_permute | 497 / MESH_L3_B6_EPOCH2_PERMUTE | L14–28三循环、62逻辑层、6槽8router、46128新增参数 | formal_20261223_011442273728086 |
| acoustic_qnorm | 496 / ACOUSTIC_QNORM | L14–28双循环、47逻辑层、5槽6router、声学345024+router28830=373854新增参数 | formal_20261223_011430653749092 |

```text
mesh_l2_permute:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt
mesh_l3_b6_permute:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x3_6slot_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_011442273728086/formal/checkpoints/model--step-4264.ckpt
acoustic_qnorm:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_011430653749092/formal/checkpoints/model--step-4264.ckpt
```

按495→497→496逐版恢复和独立参考验收。全部32物理层，Prelude L1–13、共享Core L14–28、Coda L29–32、一次FinalNorm/head。每forward重建memory，原全槽加性写读和router query保持。497使用当前训练contract，历史466快照仍由原旧evaluator使用；不将其当本次497合同。

默认initial-checkpoint为models/Samsone/samsone_356m_model_bf16.ckpt，发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8。发布仅构造/冻结参照，安装准确训练decoder后strict覆盖最终4264完整FP32 state，全Projector/LM/FinalNorm/router/496声学QKVO和gamma保留，不重新归零O或设置gamma。核schema/route/stage/experiment/完整recipe/实际rows geometry/两轮4264/cursor[2,0]/完成scheduler/8192/合同摘要/发布bytes-SHA/冻结逐值checksum/tied embed-head/5或7具名训练参数库存及加载逐tensor一致。仅model-only，不调用训练build/TrainingModel、创建恢复optimizer/RNG/游标或读取训练manifest/index。

训练均发布直接S2、S1LR、seed1234、原s2_samsone_paths_filtered_v2；第一训练epoch原序，第二uniform24含恒等。所有评测始终原benchmark题选顺序/evaluation_seed1234，不调用训练permutation/select_view、不按训练轮次改评测视图。训练seed-policy与评测身份分别写入run_config/report。

## 496声学推理

原生公开音频/前缀路径保持：同一次batched冻结Whisper输出1500帧，原Pool30→50→已学Projector→native SEP组合不变。临时只读hook从同raw输出计算训练原pool_acoustic/pack_segments的masked Pool10→每段150位置，并从mono/crop后的真实sample-validity mask取得有效长度；静音也是有效录音，不按非零振幅数推长度。帧数ceil(samples/320)，部分bin按实际有效帧均值，空bin排除；1–3段原序组合，一次encoder，不混样本，不增加LM序列。

第一遍Core直接输出的全部选项标签/正文token，经已学RMSNorm(gamma,eps1e-5)、Q960→128与K/V384→128、四头32维softmax检索、O128→960；delta仅加到原X2的选项位置后进入第二Core。write_1/read_final query仍原未注入X2，write value为实际注入后Core2输出。无额外slot/gate/loss，非schema498正文末token版本。

query.py只读原question/choices/prompt，按原builder strip精确重建、字符归属经过实际评测native lower→ASCII移除→空白压缩→重复符号处理，再用完整原BPE offsets定位，不搜索a)猜边界、不分段分词、不读GT/transcription。训练normalizer顺序不同，因此不调用训练encode_record或改评测prompt。支持2–11原槽、空重复选项、Unicode及嵌套标签；跨区域非空白token歧义明确失败，不跳题。CPU/GPU同时绑定option-mask SHA；题干/audio/SEP/answer cue及生成后缀严格False，每个full-forward显式传features/audio_mask/option_mask，无隐式跨forward上下文。音频context只在本次生成内复用，不保留Transformer hidden/KV/memory。

raw保存option_query(policy/option_ids/SHA)及acoustic_context(valid_samples/valid_bins/features-mask形状和内容SHA/一次raw encoder计数)，不保存巨型feature数组。逐forward核47层/6router/一次acoustic/一次FinalNorm；首题/首双/首三独立密集四头检索+MeSH列表方程参考三步logits/argmax，与开关观察完整生成一致。临时hook及generate覆盖成功失败均还原。

## 四任务与推理口径

| task | 每模型题数 | scorer |
|---|---:|---|
| mmau | 1000 | 原MMAU test-mini evaluation.py |
| mmar | 1000 | 原MMAR code/evaluation.py |
| adqa | 3000 | 既有adqa_choice_exact_text_or_explicit_label_v3 |
| mmau_pro_mcq | 4592 | 已有MMAR string_match迁移 |

每模型9592、共28776正式结果、12独立作业。这三份使用原S2，未加入ADQA1000训练，ADQA完整3000为评测分母，不沿用484的2000/1000划分。保留Unicode、空重复槽及原v3解析，空/非法输出计错，音频/执行错误停止可续跑，不跳题缩分母。

MMAU/MMAR沿原reader/prompt/官方scorer，参考既有成功native FP32的metadata、题选、GT、encoded音频和scorer；默认outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}，可--reference-root指定受支持已有356M参考。参考HF cached与当前full-prefix差异明确记录。

Pro继续5305源/4592MCQ/713排除/5039音频/0非法清单，seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42，不重解压重筛。原2–11选项、1–3段原序及data.zip绑定保持；CPU完整内容SHA/header准入，worker及逐题前后复核，支持完整相对路径和home挂载别名。原生成/GT/全choices直传原MMAR matcher，不预抽字母。MCQ迁移比较口径非官方完整Pro分数，无需NV-Embed/Qwen/NLTK。

统一FP32/batch1/seed1234/eval-inference_mode/noAMP-TF32，greedy单beam/max100/EOS0；每token重算完整prefix+已生成token，无KV/跨forward memory。原native normalization/BPE/精确answer cue/decode-strip，prefix+100≤8192/no500/无截题选，无CoT/强制字母/候选限制。SoundFile FP32→逐声道16k sinc→mono均值→每段首30秒或右补480000→Whisper。Pro4162单/413双/17三音频各段独立，每题一次batched encoder/projector，prefix=1+51*N+prompt_tokens。各段30秒以后未输入/spatial音频转mono/47与62层及496新增声学计算不等FLOPs限制保持。

## 本地Git同步

审阅本包清单后自行同步；提交前检查共享暂存区是否含其他任务。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_permute_acoustic_eval/sync_files.txt
git diff --cached --name-only
git commit -m "Add three MeSH permutation and acoustic checkpoints twelve-task evaluation"
git push
```

## 远程提交

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh all --check-args
# 可选：完整CPU准入，不提交GPU。
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh all --preflight-only
```

三个模型组，每组提交四项：

```bash
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l2_permute
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l3_b6_permute
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh acoustic_qnorm
```

或十二条单项命令；与组入口二选一：

```bash
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l2_permute-mmau
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l2_permute-mmar
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l2_permute-adqa
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l2_permute-mmau_pro_mcq

bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l3_b6_permute-mmau
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l3_b6_permute-mmar
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l3_b6_permute-adqa
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh mesh_l3_b6_permute-mmau_pro_mcq

bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh acoustic_qnorm-mmau
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh acoustic_qnorm-mmar
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh acoustic_qnorm-adqa
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh acoustic_qnorm-mmau_pro_mcq
```

或all一次12项，勿再重复上面组/单项：

```bash
bash code/RSmol/run_samsone356m_mesh_permute_acoustic_eval_3090.sh all
```

单项pdgpu-3090/1GPU8CPU32G/1node/原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1/mellow_c8204d8/Transformers4.54.1。保留容器CUDA隔离或明确调度ordinal，available且device_count1才cuda0。all共享四数据准入（Pro约49GB encoded SHA一次），CPU模型依次加载一个并核四catalog/native文本，496额外核全题option mask；全部模型释放后才12vc。模型失败阻本模型四项，某dataset/reference失败仅阻该task，vc失败继续其他且总体非零。check-args标准库零资产；checkpoint/dataset/output-dir覆盖限完整模型-task目标，output-root/reference-root支持组。运行期间不要更新checkout。

## 输出、恢复、重评分与汇总

默认根outputs/RSmol/samsone356m_mesh_permute_acoustic_eval_fp32_step4264_v1/<模型key>/<固定formal>/step-4264/<task>，日志code/RSmol/log/samsone356m_mesh_permute_acoustic_eval/<model>/<task>，12目录互不重叠且与旧结果隔离。

保留run_config/input_catalog/raw_generations/progress/evaluation_report和原predictions/scoring产物。身份绑定schema/route/run/checkpoint/source/实验seed-policy/固定eval/catalog/native prompt/496 option-mask/scorer/Pro seal。锁、逐题fsync-checksum、断尾先备份、相同身份只补连续后缀、完整坏行或跨模型拒绝。中断以相同单项参数重提，完成重提不再生成。

```bash
bash code/RSmol/samsone356m_mesh_permute_acoustic_eval/run.sh summarize mesh_l2_permute
bash code/RSmol/samsone356m_mesh_permute_acoustic_eval/run.sh summarize mesh_l3_b6_permute
bash code/RSmol/samsone356m_mesh_permute_acoustic_eval/run.sh summarize acoustic_qnorm
bash code/RSmol/samsone356m_mesh_permute_acoustic_eval/run.sh summarize all

RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_mesh_permute_acoustic_eval/run.sh score --source-output-dir "$RESULT"
```

每模型evaluation_summary.json/csv，总根comparison_summary.json/csv；复算完整raw覆盖/scorer/496 mask与输入身份，同模型四项同checkpoint/source/恢复合同；跨模型同task题目/prompt tokens/processed waveform/features/scorer保持，不要求不同已学Projector/prefix相同，也不要求496声学字段出现在普通MeSH。表含schema/层/槽/router/声学参数/训练与评测身份，报告acoustic−l2及l3_b6−l2百分点差；前者增加声学参数和计算，后者同时改变循环与槽/router，不解释为单独循环因素。ADQA/Pro score和所有summary纯标准库，不加载权重、音频、训练数据或模型库；MMAU/MMAR重评分另运行原CLI及已有依赖。

## 本地验证边界

已有离线CPU依赖，不安装下载。tests/validate_samsone356m_mesh_permute_acoustic_eval.py覆盖真实训练producer小32层FP32更新后合成最终4264元数据、strict恢复/错合同-state拒绝、eager/SDPA三步独立47/62层参考及非零O/gamma四头声学参考、960维meta库存、真实WAV/resample/mono/crop/partial-bin/多音频SEP、真实四层384宽Whisper Tiny随机权重结构、完整BPE/2–11选项/Unicode空重复槽/不读GT/8192边界，完整28776生成夹具经真实reader/原scorer/journal/CPU禁ML重评分汇总，以及12任务准入释放/失败隔离/真实Bash入口。生产权重/全库真实音频/CUDA显存吞吐准确率/真实vc尚未本地执行；发布构造、微型encoder、全题库生成、conda/vc均明确为夹具，不以CPU夹具分数当正式结果。TorchAudio可选原生ABI适配仅测试启动器，生产音频后端不改。

对应test/validate/check_delivery入口、parent_sources/rm_before/sync_files及audit_reports/samsone356m_mesh_permute_acoustic_eval_{validation,delivery}.json保存验收与来源证据；RM新增记录前保留全部旧正文原字节。
