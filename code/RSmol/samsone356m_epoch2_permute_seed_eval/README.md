# T1–T4的16项独立评测

本地Windows核心代码修改，经用户GitHub同步到远程Linux RSLAM；权重、音频、生产CPU准入和单3090评测均在远程。本包复制隔离既有四任务框架，旧训练/评测/数据清单工具不改。不自动安装、下载、Git暂存commitpush或真实vc提交。

## 四份精确checkpoint与身份

| key | schema / stage | 架构 | 训练seed | 训练选项策略 | 固定源run |
|---|---|---|---|---|---|
| t1 | 491 / T1_DIRECT_S2 | 原生32层/0槽0router | 1234 | 第一轮原序、第二轮与配对模型同排列 | formal_20261222_145903033622755 |
| t2 | 492 / T2_DIRECT_S2 | L14–24双循环/43逻辑层/5槽6router | 1234 | 第一轮原序、第二轮与配对模型同排列 | formal_20261222_150453611966425 |
| t3 | 493 / T3_DIRECT_S2 | L14–24双循环/43逻辑层/5槽6router | 2026 | 两轮原序 | formal_20261222_151039633242928 |
| t4 | 494 / T4_DIRECT_S2 | 原生32层/0槽0router | 2026 | 两轮原序 | formal_20261222_151443575130937 |

全部绑定用户指定最终4264，不搜索latest、不按步数或相同架构合并：

```text
t1:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_145903033622755/formal/checkpoints/model--step-4264.ckpt

t2:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t2_mesh_l14_24_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_150453611966425/formal/checkpoints/model--step-4264.ckpt

t3:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t3_mesh_l14_24_seed2026_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_151039633242928/formal/checkpoints/model--step-4264.ckpt

t4:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t4_nonloop_seed2026_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_151443575130937/formal/checkpoints/model--step-4264.ckpt

```

T1/T4为精确原始LlamaModel，32物理层各执行一次。T2/T3使用各自训练包的精确MeshDecoder，L1–13→共享L14–24两遍→L25–32→一次FinalNorm/head，32物理43逻辑，六独立Linear960→5/biasTrue共28830新增参数。每完整forward从m0原多模态embedding加四零槽重建memory，全槽加性写入；pre query/value=Prelude输出，Core write/read query为本轮输入、write value为本轮输出。无U、Choice CE、额外Norm/重注入或其他推理分支。

## 严格恢复与训练/评测分离

四份均从原发布356M直接S2训练，initial-checkpoint默认远程用户home下models/Samsone/samsone_356m_model_bf16.ckpt，SHA256为8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8。发布只构造和冻结参照；安装对应decoder后strict覆盖最终4264完整FP32模型，全部Projector/LM32/FinalNorm/已学习router保留，不重施初始bias。

按各自训练contract/model核schema-route-stage、experiment_id、完整recipe（包含training seed及完整text_view_policy）、两轮最终4264/cursor[2,0]/完成scheduler/实际rows geometry/context8192/合同摘要/发布initialization bytes-SHA，无Stage1/base组合。核全state键/shape/有限FP32、冻结逐值checksum、tied embed-head、4或5具名训练参数库存、加载后逐tensor一致。T1/T4和T2/T3分别同键同shape，所以必须结合来源与训练合同，不靠库存区分实验。

只model-only，不调用训练build/TrainingModel、不创建或恢复optimizer/moments/训练scheduler/RNG/游标、不读取训练manifest/index/permutation_plan，也不重建训练index。T1/T2 contract导入epoch_views仅为读取既有POLICY常量，不调用permutation/permute_record/select_view。完整torch.load和SHA仍有I/O。

**训练策略不作用于评测：** T1/T2仅训练第二轮重排，所有评测题目/选项/GT维持各benchmark原序；T3/T4 training_seed=2026仅作为来源身份，所有模型evaluation_seed固定1234。报告/run_config/s2_restore分别保存experiment_id、training_seed、training_text_view_policy、evaluation_seed、evaluation_option_order=original_benchmark_order，CPU重评分和汇总也核验这些字段。模型eval状态自由生成，不引入选项打乱/强制字母或候选限制。

## 四任务、评分与统一推理

| task | 默认远程home下输入 | 每模型题数/顺序 | scorer |
|---|---|---|---|
| mmau | data/MMAU_test_mini/test_mini.parquet、mmau-test-mini.json | 1000，Parquet物理序 | 原官方evaluation.py |
| mmar | data/MMAR/MMAR-meta.json、mmar-audio | 1000，metadata原序 | 原官方code/evaluation.py |
| adqa | data/ADQA/eval.jsonl及原相对audio_path | 3000，JSONL原序 | 既有adqa_choice_exact_text_or_explicit_label_v3本地Top1 |
| mmau_pro_mcq | data/MMAUpro/manifests/mcq_textmatch_v1、test.parquet、data/... | 4592，封存原序 | 原MMAR string_match迁移 |

每模型9592，四模型共38368条正式结果，16独立单卡任务。MMAU原官方音频优先，否则原Parquet encoded bytes。MMAU/MMAR原始生成直交原CLI，完整1000分母；沿成功native FP32参考核metadata/题选prompt/GT/encoded音频/scorer，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}，可用reference-root指定受支持的已有成功356M参考。记录参考HF cache与当前full-prefix无cache差异。

ADQA保留完整3000原eval.jsonl及既有v3正文优先/唯一native alias/原槽标签与正文一致、音乐Unicode和空重复槽规则；解析不读GT。不会换成ADQA-v3训练清单或2000题划分。

Pro继续已验证5305源/4592MCQ/713排除/5039唯一音频/0非法清单，seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42；不重新解压/筛题，保留绑定data.zip、原2至11选项含空重复槽、多音频源序。CPU verify后流读约49GB encoded SHA及SoundFile header，worker和逐题前后再次核验，完整相对路径+SHA支持hpc_stor03/cloudstorfs挂载别名。原MMAR登记SHA+AST的string_match，原文本/GT/全choices直传，无预抽字母/按GT改写。结果标明MCQ transferred text-match，非官方NV-Embed评分/非5305总分，无需NV-Embed/Qwen/NLTK。

所有空/非法输出计错，音频或执行错误停止可续跑，不跳题缩分母。FP32/batch1/seed1234/eval/inference_mode/noAMP-TF32，greedy单beam/max100新token/EOS0，逐token重算完整多模态prefix+已生成token，无KV/跨forward memory。实际32/43层、0/6router、FinalNorm一次、有限FP32/no-cache逐forward观察。独立参考分别原native32及显式五槽L14–24列表方程，首题/首双/首三各3步logits-argmax参考与开关hook完整生成一致。

native lowercase/ASCII/prune/原选项顺序/精确 answer: cue/decode-strip保持，无CoT/强制字母，GT/transcription/kwargs不入模型，完整prefix+100≤8192/no500/no截题选。SoundFileFP32→逐声道16k sinc→平均mono→每段首30秒或补480000→Whisper50。Pro4162单/413双/17三音频逐段独立原序，每题一次batched encoder/projector、native SEP组合、LM batch1，prefix=1+51*N+prompt_tokens。报告明确各段30秒后未输入/spatial325转mono/32与43层调用非等FLOPs限制。

## 用户本地Git同步

审阅sync_files后自行执行，清单含必要现有代码、新实现、小型资产及测试审计文档，无权重/音频/临时目录/无关删除。

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_epoch2_permute_seed_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add T1 T4 sixteen-task evaluation"
git push
```

## 远程四组提交，每组四项

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 参数预览，标准库、不读资产/不提交。
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh all --check-args

bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t1
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t2
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t3
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t4
```

四组每组CPU完整加载对应模型一次核四catalog/native prompt，释放后才vc。all可共享四数据准入（Pro49GB只一次），依次四模型、一次只留一个、全部CPU模型释放后才16个vc。模型失败仅阻本模型四项；单dataset/reference失败仅阻该task；vc失败继续其他且整体非零。

各项pdgpu-3090/1GPU8CPU32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、mellow_c8204d8/Transformers4.54.1。GPU保留容器隔离或明确调度ordinal，available且device_count1才cuda0。CPU/GPU绑定catalog/native prompt/assets/checkpoint/source；作业期间不要更新checkout。

下面all为四组替代入口，勿重复提交；preflight-only完整CPU但零vc：

```bash
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh all --preflight-only
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh all
```

## 16条单项命令（与组提交二选一）

```bash
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t1-mmau
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t1-mmar
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t1-adqa
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t1-mmau_pro_mcq

bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t2-mmau
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t2-mmar
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t2-adqa
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t2-mmau_pro_mcq

bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t3-mmau
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t3-mmar
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t3-adqa
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t3-mmau_pro_mcq

bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t4-mmau
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t4-mmar
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t4-adqa
bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh t4-mmau_pro_mcq

```

也可按四task各选四模型同任务。checkpoint/dataset/metadata/parquet/audio/manifest/scorer/output-dir覆盖限单模型-task，组可共同覆盖output-root/reference-root；默认精确checkpoint不需另传。

## 输出、恢复、CPU重评分与汇总

默认根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_epoch2_permute_seed_eval_fp32_step4264_v1/<t1|t2|t3|t4>/<各自源run>/step-4264/<task>`；日志 `code/RSmol/log/samsone356m_epoch2_permute_seed_eval/<model>/<task>`，submission按target分目录。16目录与旧输出无交集。

保留run_config/input_catalog/raw_generations/progress/evaluation_report及各原predictions/scoring产物。绑定model/schema/route/run/checkpoint/实验seed-policy/固定eval身份/catalog/native prompt/scorer/manifest/source；锁/逐题fsync-checksum/断尾先备份恢复、同身份只补连续后缀，完整坏行或跨模型拒绝。已完成重提不生成，中断重提相同单项参数即可。

每模型四项完成可独立汇总，全16项完成后对照：

```bash
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh summarize t1
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh summarize t2
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh summarize t3
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh summarize t4
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh summarize all

RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_epoch2_permute_seed_eval/run.sh score --source-output-dir "$RESULT"
```

各模型evaluation_summary.json/csv，总根comparison_summary.json/csv。表中保留训练seed/完整训练选项策略/评测seed及原序声明、32/43层/槽/router。只计算T2−T1（同seed1234/同训练重排）和T3−T4（同seed2026/同训练原序）的架构配对百分点差。T1/T4或T2/T3同时改变seed和策略，不将其差作纯重排效应；两个seed不能建立统计稳定性。

重核完整raw摘要/覆盖/schema-run/实验来源/同模型四项同权重/参考锚点/原分数独立复算，跨模型核同task catalog/prompt tokens/逐段processed waveform-features/scorer/source，不要求已学Projector/prefix一致。缺项/失败/混写拒绝。ADQA/Pro score及全部summary仅标准库；MMAU/MMAR额外调用原CLI与已有依赖，不加载权重或解码音频，可指定与生成时SHA相同的evaluation-script，原生成不改。

## 本地验证与范围

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_epoch2_permute_seed_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
.\.hrm_test_runtime\Scripts\python.exe -B tests/check_samsone356m_epoch2_permute_seed_eval_delivery.py
```

T1→T2→T3→T4逐版实际训练producer/validator小32层FP32更新、合成最终4264元数据payload，严格model-only恢复/错误合同-state拒绝/eager-SDPA独立参考，各3项先验收，再全联合。960/FF2560/15:5 meta库存、实验/seed/训练视图互拒、训练build/TrainingModel/排列函数禁用、原始评测选项保持、真实WAV/SoundFile/纯Torch sinc/mono/逐段30s/SEP、EOS100/BPE/>500/8192边界。完整5305来源/5039微型WAV、16项38368生成夹具经真实reader/Parquet/原缓存MMAU-MMAR scorer/ADQA v3/Pro matcher/Journal、完成复用/续跑、禁ML CPU score-summary、四CPU释放先于16mock vc与失败隔离、真实Bash参数链/GPU隔离选择。

已有离线依赖，无安装下载。测试启动器仅排除本地TorchAudio ABI不兼容原生扩展，保留真实纯Torch sinc及SoundFile，生产后端不改。发布构造、tiny encoder/features、全题库生成、CUDA-vc为明确夹具；生产权重/完整真实音频/CUDA显存吞吐准确率未本地实测。证据在audit_reports对应validation/delivery JSON，本地CPU通过不等于生产GPU已通过。
