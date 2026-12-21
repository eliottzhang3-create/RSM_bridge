# 发布权重直训S2：四槽、六槽与原生32层的十二项独立评测

本地Windows修改代码，经用户GitHub同步到远程Linux RSLAM；数据/权重/CPU预检/GPU执行在远程。本包复制隔离此前356M三项评测与MMAU-Pro框架，保留原reader、scorer和推理设置，旧训练/评测/清单工具不修改。不自动Git提交、安装依赖、下载或提交真实远程作业。

## 三份固定checkpoint

| target | schema / stage | 架构 | 固定源run |
|---|---|---|---|
| mesh4 | 464 / MESH_L2_B4_DIRECT_S2 | 四槽、六router、32物理47逻辑，新增23064参数 | formal_20261221_012105028756160 |
| mesh6 | 465 / MESH_L2_B6_DIRECT_S2 | 六槽、六router、32物理47逻辑，新增34596参数 | formal_20261221_012114164916815 |
| nonloop | 467 / NONLOOP_STAGE2_FROM_RELEASED | 原生LlamaModel32层，无router/槽/新增参数 | formal_20261221_012053510351756 |

各自精确权重：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_4slot_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012105028756160/formal/checkpoints/model--step-4264.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_6slot_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012114164916815/formal/checkpoints/model--step-4264.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_20261221_012053510351756/formal/checkpoints/model--step-4264.ckpt
```

均为发布初始化、跳过项目Stage1、S2两轮且Stage1 LR的不同模型；不按相同4264步合并，不查latest，不用旧454/455/457代替。每个模型四任务9592条结果，合计28776条，12个独立单卡作业。

## 严格模型-only恢复与架构区分

分别使用对应训练contract/model/recurrent模块，核schema/route/stage/完整recipe（4槽含B4_SAFER、6槽含B6历史初始化及原LR）、geometry/两轮最终4264/[2,0]/完成scheduler/context8192/合同自摘要。学习率和初始bias仅用于合同核验，推理不重新施加。

发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 仅构造及冻结参照，内容SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。direct合同initialization对应发布bytes/SHA，没有项目Stage1/base_initialization组合。四槽/六槽安装对应训练decoder后strict覆盖目标完整state，继承学得的Projector、LM32、FinalNorm、六router weight/bias；原生版保持原始LlamaModel32，无memory/router/gate/额外norm。加载前后核全键shape/FP32有限值、冻结逐值及checksum、绑定embedding-head、5或4具名参数库存、加载后逐tensor一致；严查实际decoder类和4/6槽router形状，跨schema或伪造元数据但错误库存拒绝。

不调用训练build，不构造/恢复optimizer、moments、训练scheduler/RNG/游标，不读取旧Stage1文件或训练manifest。完整checkpoint读取与SHA仍有I/O。源权重、数据、scorer、运行源码在CPU与GPU间绑定，不在作业运行中更新checkout。

## 四项数据与评分

| task | 默认远程输入（均在用户home下） | 完整题数/顺序 | 评分 |
|---|---|---|---|
| mmau | data/MMAU_test_mini/test_mini.parquet与mmau-test-mini.json | 1000，原Parquet物理序 | 原evaluation.py |
| mmar | data/MMAR/MMAR-meta.json与mmar-audio | 1000，原metadata序 | 原code/evaluation.py |
| mmau_pro_mcq | data/MMAUpro/manifests/mcq_textmatch_v1与test.parquet、data/... | 4592，封存源序 | MMAR string_match迁移，非官方MMAU-Pro |
| adqa | data/ADQA/eval.jsonl，记录相对audio_path | 3000，原JSONL序 | 既有adqa_choice_exact_text_or_explicit_label_v3，本地Top1 |

MMAU优先原官方音频，否则原Parquet encoded bytes。MMAU/MMAR原始生成字符串直接交原scorer，完整1000分母，不预抽字母或改正文。沿原成功FP32参考核metadata、scorer、原题选prompt/GT及encoded音频；默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，可用reference-root指定受支持的已有成功native356参考。记录参考HF cache与当前无cache执行的区别，不声称完全相同执行方式。

MMAU-Pro复用用户远程已READY/VERIFIED的5305源/4592MCQ/713排除/5039唯一音频/0非法清单，固定seal：

```text
ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42
```

原清单verify重核源摘要/筛选/记录/题序，2至11原选项含空重复槽及多音频顺序保留，不二次筛题。复用现有数据无需重解压/重生成manifest；保留该manifest所绑定的data.zip。CPU补充5039音频encoded SHA/文件头采样率声道帧数时长，约读取49GB，worker再核并在每题消费前后核内容/头；支持hpc_stor03/cloudstorfs挂载别名，不按basename或跨节点inode。评分原MMAR登记SHA+AST的string_match，原文本/GT/全choices输入，不解析标签、改正文或按GT映射筛题，空答计错。结果标为MMAU-Pro MCQ transferred string-match，不是官方NV-Embed评分或5305总分，无需NV-Embed/Qwen/NLTK。

ADQA原v3解析正文优先、唯一native alias或原槽标签/正文一致，音乐音名/Unicode、空重复槽语义保持；解析不读GT，空/非法答计错保留3000。ADQA不依赖MMAU/MMAR参考。所有任务的坏音频/运行错误均报告题目后停止可续跑，不删题缩小分母。

## 一致推理设置

FP32、batch1、seed1234、eval/inference_mode/noAMP/noTF32，greedy单beam/max100新token/EOS0。每token重算完整多模态前缀+已生成token，无KV，4/6槽MeSH每forward从m0原多模态嵌入和其余零槽重建，全部槽加性可写；L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head。原生版原32层各一次。独立参考用注册4/6槽显式列表方程，原生版用LlamaModel无cache前向，不调用相同自定义decoder当参考。每token核实际32/47层、0/6router、一次FinalNorm、有限FP32及零cache；首题3步参考且观察hook开关完整生成一致。

沿原Samsone音频SoundFile FP32→逐声道16k sinc→平均mono→每段首30秒/右补480000→Whisper50。原native lowercase/ASCII/prune、固定选项顺序、精确 ` answer: ` 和decode/strip，不加CoT或强制字母，不把GT/transcription/kwargs传模型。完整prefix+100≤8192，不截断题选或套旧500上限。

MMAU-Pro4162单/413双/17三音频题，原有序每段独立处理，encoder/projector每题一次批处理[N,50,384]，LM batch1；原生SEP+audio1+SEP+audio2+SEP...+prompt，prefix=1+51*N+prompt_tokens。首双/首三音频也作独立参考与hook一致性。长音频各段30秒后内容未输入、spatial_audio325题声道转mono的限制明确报告；不改成波形合并后只取30秒，不宣称完整长音频或双耳能力。32/47层调用非等FLOPs。

## 本地同步

审阅本包sync_files后由用户自行执行，列表包含必要已有依赖/新实现和审计，不含数据权重/测试临时目录/历史删除：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_direct_s2_ablation_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add 464 465 467 direct Stage2 twelve-task evaluation"
git push
```

## 远程依次提交三个模型各四项

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

# 四槽schema464：四个独立单卡任务。
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4 --check-args
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4

# 六槽schema465：四个独立单卡任务。
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6 --check-args
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6

# 原生schema467：四个独立单卡任务。
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop --check-args
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop
```

checkpoint均已默认精确注册。每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1，mellow_c8204d8/Transformers4.54.1。三组命令各CPU加载本模型一次核四catalog/native prompts，释放全部CPU模型后才vc；all可共享四份CPU数据准入（含一次约49GB MMAU-Pro内容读取），依次CPU三模型各一次，最后12独立vc。模型准入失败只阻止对应四项，单dataset/reference失败阻止对应任务，vc失败继续其余且整体非零。GPU保留容器隔离/明确调度ordinal，实际可用且device_count1用cuda0。

下列all为上述三个模型命令的替代用法，二选一避免重复提交。check-args标准库无资产，preflight-only完整CPU但零vc：

```bash
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh all --preflight-only
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh all
```

## 十二项逐条命令（与模型组提交二选一）

```bash
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4-mmau
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4-mmar
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4-mmau_pro_mcq
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh4-adqa

bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6-mmau
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6-mmar
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6-mmau_pro_mcq
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh mesh6-adqa

bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop-mmau
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop-mmar
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop-mmau_pro_mcq
bash code/RSmol/run_samsone356m_direct_s2_ablation_eval_3090.sh nonloop-adqa
```

也可用mmau/mmar/mmau_pro_mcq/adqa分别选三模型同一任务。checkpoint/dataset/metadata/parquet/audio/manifest/scorer/output-dir覆盖只允许一个模型-任务；组任务仅共同output-root/reference-root等，避免把一份权重/数据误套另一项。

## 十二个目录、恢复、CPU重评分与汇总

默认输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_direct_s2_ablation_eval_fp32_step4264_v1`，分别：

```text
mesh4/formal_20261221_012105028756160/step-4264/{mmau,mmar,mmau_pro_mcq,adqa}
mesh6/formal_20261221_012114164916815/step-4264/{mmau,mmar,mmau_pro_mcq,adqa}
nonloop/formal_20261221_012053510351756/step-4264/{mmau,mmar,mmau_pro_mcq,adqa}
```

GPU日志独立 `code/RSmol/log/samsone356m_direct_s2_ablation_eval/<model>/<task>`，submission独立目标目录，job名含model-task及token。保存run_config/input_catalog/raw_generations/progress/evaluation_report和任务对应predictions/scoring原产物；身份绑定model/schema/route/run/checkpoint/source/catalog/native prompt/scorer/manifest。锁/逐题fsync-checksum/partial尾先备份/同身份只补缺，完整坏行及跨模型任务冲突拒绝，已完成重提不重新生成。中断重提对应单项及相同参数即可。

单模型四项完成后可独立汇总，不等其他模型；全部12项完成再比较：

```bash
bash code/RSmol/samsone356m_direct_s2_ablation_eval/run.sh summarize mesh4
bash code/RSmol/samsone356m_direct_s2_ablation_eval/run.sh summarize mesh6
bash code/RSmol/samsone356m_direct_s2_ablation_eval/run.sh summarize nonloop
bash code/RSmol/samsone356m_direct_s2_ablation_eval/run.sh summarize all
```

各模型根下evaluation_summary.json/csv；总根comparison_summary.json/csv含十二分数和mesh4/mesh6减nonloop百分点差。只读校验各自四任务完整raw/schema-run-step/同checkpoint及摘要/reference锚点/prompt身份，独立复算准确率与原报告一致；跨模型核同任务catalog/音频/原生prompt tokens/processed wave-features/scorer/source，不要求已学Projector/prefix相等。缺项/失败/混写拒绝汇总。

单项CPU重评分：

```bash
RESULT=/absolute/path/to/completed/model-task-directory
bash code/RSmol/samsone356m_direct_s2_ablation_eval/run.sh score --source-output-dir "$RESULT"
```

ADQA和MMAU-Pro及所有summary只需标准库；MMAU/MMAR score还调用对应原scorer CLI及其原依赖，不加载模型或解码音频。可用evaluation-script指定与原运行SHA相同的原官方脚本。原始生成不改变。

## 本地离线验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_direct_s2_ablation_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

依次四槽→六槽→原生实际训练producer小模型经真实FP32更新及原validator，通过后测试strict全state/学得router/冻结tie和互拒；生产960/15:5/FF2560 meta库存、独立4/6槽及native32 eager-SDPA、多段原生SEP/真实WAV和重采样/30秒/mono、EOS100/完整BPE和8192边界。真实reader/Parquet/原缓存scorer及全28776逐题生成夹具、原评分、完成复用/断尾续跑/错身份拒绝、3CPU释放先于12mock vc/失败隔离/禁ML preview-CPU评分汇总/真实Bash。小encoder/features、发布构造、完整题库生成、CUDA与vc为明确夹具；生产权重/完整真实音频/CUDA显存吞吐/准确率仍待远程执行，不将夹具结果当实测。TorchAudio本机native扩展适配仅测试启动器，生产后端不修改。
