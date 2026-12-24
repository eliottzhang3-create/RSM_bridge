# Samsone356M Joint4 V2-B/C：四个checkpoint、十六项评测

隔离现有训练/评测。Windows本地仅核心代码，经用户GitHub同步远程Linux；权重、数据、GPU执行均留远程。

| key | schema | step | 完成视图 | 保存phase |
|---|---:|---:|---|---|
| v2b_step4264 | 506 | 4264 | E1/E2 | phase2/local0 |
| v2b_step8528 | 506 | 8528 | E1–E4 | phase2/local4264 |
| v2c_step4264 | 507 | 4264 | E1/E2 | phase2/local0 |
| v2c_step8528 | 507 | 8528 | E1–E4 | phase2/local4264 |

## 精确权重及恢复

两个版本均直接从发布 `models/Samsone/samsone_356m_model_bf16.ckpt`（SHA `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`）开始联合四轮。评测只严格恢复指定checkpoint的完整模型，不创建optimizer，不恢复scheduler/RNG/cursor；不依赖495或V2-A step214。需保留原发布权重供native构造和冻结参照。

- `v2b_step4264`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_152844107469485/formal/checkpoints/model--step-4264.ckpt`
- `v2b_step8528`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_152844107469485/formal/checkpoints/model--step-8528.ckpt`
- `v2c_step4264`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_171031235615635/formal/checkpoints/model--step-4264.ckpt`
- `v2c_step8528`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_171031235615635/formal/checkpoints/model--step-8528.ckpt`

四轮合同均epochs4/text_epochs[1,2,3,4]/总8528/272824行/2132每轮/4264每周期/warmup214。4264完整E2模型，cursor[2,0]但training_phase已phase2/local0，scheduler下一LR全部1e-6，若含optimizer元数据必须为空Adam；8528为cursor[4,0]/phase2-local4264。历史4264可在同run已有8528时独立评测，不要求latest。目标schema/route/stage/recipe/code/geometry/phase/scheduler/完整keys-shape-dtype-finite/11组具名库存/tie/冻结严格核验，weights_only+mmap与前后SHA检查，不使用strictFalse。原训练合同源码摘要封存于contracts.json，不调用训练preflight或重建S2。

## 两种分支精确性

均32物理47逻辑、L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head、5槽6router。一次冻结Whisper raw1500，同时保持原pool30/native50/P1/SEP前缀；按实际mono/crop样本ceil(n/320)掩码，原1500位置50×30分窗，不压缩有效帧，保留原padding贡献。原X2仍供write1/read_final查询；增量只注入第二遍Audio。

两者保留learned QueryRMSNorm/Q/K4×32、区域token概率均值、window_key/region_query相似分数、learned fusion_scale动态beta和window_gate_scale/bias得到g。Question/选项正文通过实际推理normalization和完整BPE归属定位；Question=-1/原候选槽ID/纯标签格式cue-Audio-SEP生成后缀=-2，不读取GT/转录，不调用训练重排。原全Prompt跨轮反馈，不声称Prompt内单遍严格前缀因果。

B/schema506精确复用自身训练类，保留四头概率，各头learned V384→384拆4×96，sum_valid(A_h-1/nvalid)*V_h，按head0..3拼384经learned O384→384；Cnew=Cnative+nvalid/30*O(concat D)。detail=sigmoid(gamma)*g*(P2(Cnew)-P2(Cnative))。相对发布新增1788907=routers28830+branch1760077，含V/O294912；最终V/O学得值不能改回单位矩阵。

C/schema507自身训练类，无B的V/O；均值head概率后用原raw读取，Cnew=Cnative+nvalid/30*(attended-validmean)；detail同上。每音频段有效且有Query的窗口等权centered_g=g-mean_valid(g)，relevance=sigmoid(relevance_gamma_logit)*centered_g*relevance_vector，直接加在LM空间、不经过P2、不再乘g/detail gamma。空Query/空窗/单有效窗口新项0，不跨段/跨样本中心化。相对发布新增1494956=routers28830+branch1466126，含relevance961。

所有learned P1/P2/Norm/routers/QK/动态向量/gamma和各自V/O或relevance完整恢复，不重新初始化、不重新复制P1→P2。P1/P2独立Parameter/storage，P1每题一次，P2每完整forward两次。所有诊断开关默认False；不引入LoRA、额外声学分支或新loss。

## 任务及固定协议

每checkpoint MMAU test-mini1000/MMAR1000/ADQA完整3000/Pro MCQ4592，共9592；四份38368、十六独立任务。MMAU保留原reader文件优先及Parquet原编码音频回退；MMAR原metadata序；沿成功native FP32参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32` 核原metadata/prompt/GT/编码音频/评分，记录native cached与当前fullprefix执行差异。ADQA原v3完整3000，无ADQA1000切分。Pro沿已封存5305源/713排除/5039音频、4592行，seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`，不用重解压/重筛。原MMAR string_match SHA/AST核验，原生成文本/GT/全部choices原样评分，不先抽字母；迁移MCQ分数不是官方完整Pro，不需要NV-Embed/Qwen/NLTK。

FP32/batch1/seed1234/eval/inference_mode/noAMP-TF32/greedy1beam/max100/EOS0/noKV，每token完整prefix重算。原benchmark选项序，prefix+100≤8192/不500截断；SoundFile逐声道16k sinc→mono→每段前30秒/右补480000，1–3段原序一次batched编码。空/非法答案计错，音频/执行错误停止续跑、不跳题缩分母。首题/首双/首三的独立密集分支+MeSH3步logits/argmax参考和观察开关完整生成parity，异常也清理hook/generate。

## GitHub同步

助手不自动stage/commit/push或提交远程任务；本地用户审阅同步清单。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_joint4_v2bc_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add Joint4 V2 B C checkpoint evaluations"
git push
```

## 远程预览与CPU准入

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh all --preflight-only
```

check-args为标准库零资产零vc，preflight-only完整CPU准入零vc。一次仅加载一个精确checkpoint核四任务，四catalog共享（Pro约49GB编码SHA一次），四checkpoint全释放后才16vc；同版本不同step不会复用权重。checkpoint失败只阻对应四项，数据失败只阻对应task，vc失败继续其他总体非零。每任务pdgpu-3090/1GPU8CPU32G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1；保留CUDA容器隔离，只一张实际可见卡才用cuda0。

## 提交：以下方案互为替代，不要重复

全部一次十六项：

```bash
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh all
```

按版本每条八项：

```bash
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c
```

按checkpoint每条四项：

```bash
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step4264
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step8528
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step4264
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step8528
```

逐项十六条：

```bash
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step4264-mmau
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step4264-mmar
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step4264-adqa
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step4264-mmau_pro_mcq
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step8528-mmau
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step8528-mmar
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step8528-adqa
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2b_step8528-mmau_pro_mcq
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step4264-mmau
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step4264-mmar
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step4264-adqa
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step4264-mmau_pro_mcq
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step8528-mmau
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step8528-mmar
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step8528-adqa
bash code/RSmol/run_samsone356m_joint4_v2bc_eval_3090.sh v2c_step8528-mmau_pro_mcq
```

## 输出、续跑、复评分及汇总

独立输出 `outputs/RSmol/samsone356m_joint4_v2bc_eval_fp32_v1/<v2b|v2c>/<精确formal>/step-<4264|8528>/<task>`；job/log按精确checkpoint key和task分开。每行记录版本/step/分支政策，run_config绑定checkpoint SHA、原始输入、提示及Query、源码、评分器和phase；锁/逐行fsync-checksum/断尾先备份/坏完整行拒绝/混写拒绝。同入口原身份重提仅补连续后缀，完成重提不生成；不合并不同保存点。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash samsone356m_joint4_v2bc_eval/run.sh summarize all
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2b
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2c
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2b_step4264
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2b_step8528
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2c_step4264
bash samsone356m_joint4_v2bc_eval/run.sh summarize v2c_step8528
```

CPU复评分 `bash samsone356m_joint4_v2bc_eval/run.sh score --source-output-dir <实际task目录>`。Pro/ADQA score和所有summary只读保存结果及stdlib合同快照，不加载模型、原发布文件、训练S2或音频；MMAU/MMAR原CLI依旧需要已有评分依赖。summary核四保存点输入/prompt/query/waveform/features/raw1500/native50/mapping一致后给各版本8528−4264和同step C−B百分点，注明训练曝光/新增参数和计算不同。

## 验证边界

已有离线CPU依赖；真实tiny32和原训练producer一次实际optimizer更新，4264/8528游标和Adamstep是明确合成测试头部，不冒充生产更新次数。独立密集四头数学、完整MeSH列表槽、真实BPE和WAV/音频处理，完整5305源5039微型WAV/38368生成夹具经真实reader/scorer/journal；GPU环境/生成/vc接口按相应测试明确mock。本地未读远程生产权重和完整真实音频，未测CUDA/显存吞吐/实际准确率/真实vc。报告 `audit_reports/samsone356m_joint4_v2bc_eval_validation.json`。

最终本地离线CPU完整33/33、0skip，入口1097.726秒。源码测试期间稳定，1160份既有来源保持，1192同步路径完整，Python3.10 AST/Bash/标准库预览及真实Bash链通过。源码身份 `9118545212de2d3afc4b4c03f0530918978a62603c3ed31f340719f6b1857ca1`；未执行生产权重/GPU/真实vc。
