# Samsone356M V2-A init214 restart：两个保存点、八项评测

隔离既有B/C、训练和评测。本地Windows仅核心代码，经用户GitHub同步远程Linux；权重、音频、GPU执行均在远程。

| key | schema | step | 本次完成视图 | 保存phase |
|---|---:|---:|---|---|
| v2a_init214_step4264 | 505 | 4264 | E1/E2 | phase2/local0 |
| v2a_init214_step8528 | 505 | 8528 | E1–E4 | phase2/local4264 |

## 指定目标与旧214来源

- `v2a_init214_step4264`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_init214_restart_v2/formal_20261224_182514223426759/formal/checkpoints/model--step-4264.ckpt`
- `v2a_init214_step8528`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_init214_restart_v2/formal_20261224_182514223426759/formal/checkpoints/model--step-8528.ckpt`

默认只读旧214来源：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_142747646616607/formal/checkpoints/model--step-214.ckpt`。这是本版训练的模型初始化来源，不是发布权重；不需要额外读取发布ckpt。`--initial-checkpoint`允许指向同一字节身份的来源文件副本；不会访问其他run的latest。旧214和新目标都schema505，必须核exact route/recipe/code及新版 `revision=init214_model_only_restart_v2`/`source_model_step=214`/source snapshot digest，不能只核schema。

`source_contract_505_step214.json`原字节复制训练包，固定旧route、原recipe/code、cursor[0,214]、phase1/local214/scheduler和发布祖先SHA。先核旧214的bytes/SHA等于目标contract.initialization、源头部/完整keys-shape-FP32-finite/11组named inventory/冻结值与摘要/tie/原S2 dataset seal。使用精确训练初始化constructor的model-only loader从旧214覆盖原生FP32骨架、安装V2-A并恢复其完整参数，随后严格逐值用目标4264/8528覆盖全部模型。最终只评指定目标，不创建optimizer、不恢复任何源或目标Adam/scheduler/RNG/cursor、不重建训练S2；来源和目标读取前后SHA检查。source CPU mmap，旧214只读；初始化的trainable values允许与最终目标不同。CPU score-summary只用保存准入及stdlib快照，不需源权重/训练数据/音频。

目标四轮N272824/2132每轮/phase_steps4264/total8528/warmup214。4264完整E2模型、cursor[2,0]但保存前已经切phase2/local0、空Adam/下一LR全1e-6；8528为四轮完成cursor[4,0]/phase2-local4264。目录已有8528仍能独立评4264，不要求latest。不将旧214算入新global step。汇总区分旧源27392次样本曝光与本次545648或1091296曝光（含重复，不是独立样本数）；A比B/C多继承旧214历史，不能视为同初始化单因素对比。

## V2-A精确恢复与数学

复用本版自身MeshDecoder/AcousticRepool类，32物理47逻辑、L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head、R2M5六Router。QueryRMSNorm/QK4×32，Question/选项正文各region的token概率均值、window_key/region_query分数，learned fusion_scale动态beta及window_gate_scale/bias得到g，融合后head均值读取原raw。没有B的V/O、没有C的relevance向量、无LoRA/其他声学分支。branch1465165=QK/Norm/gamma/12动态参数173005+独立P2 1292160，加router28830相对发布1493995。

一次冻结Whisper raw1500×384，同时原pool30/native50/P1/SEP前缀不变。实际mono/crop有效样本ceil(n/320)掩码，保留原1500位置50×30窗口，不压缩有效帧、不按非零振幅猜长度，Cnew=Cnative+nvalid/30*(attention_valid-mean_valid)保留原padding贡献。delta=sigmoid(learned gamma_logit)*g*(P2(Cnew)-P2(Cnative))只注入第二遍Audio，write1/read_final仍查询未注入原X2。最终完整恢复LM/P1/P2/Norm/QK/routers/gamma/动态向量，P1/P2独立Parameter/storage，不重复制P1→P2、不重置Gate/Router/gamma。P1每题一次、P2每完整forward两次，诊断开关全False。

Question=-1/原选项正文槽ID/标签格式cue-Audio-SEP答案生成后缀=-2，经实际eval normalization和完整BPE字符归属，不读GT/转录、不搜索标签猜边界、不调用训练E1–E4排列。完整Prompt跨轮反馈，不声称Prompt内严格单遍前缀因果。首题/首双/首三三步独立密集分支＋MeSH logits/argmax参考及观察开关完整生成parity；成功/失败hook与generate都恢复。

## 四项固定协议

每checkpoint MMAU test-mini1000/MMAR1000/ADQA全3000/Pro MCQ4592，共9592；两份19184/八任务。MMAU原reader文件优先及Parquet原编码音频fallback、MMAR原metadata序，沿成功native FP32参考 `outputs/RSmol/samsone134m_eval_fp32_v1/float32` 核原metadata/prompt/GT/编码音频/评分，并记录cached与当前fullprefix执行差异。ADQA原v3全3000，无2000/1000切分。Pro原5305源/713排除/5039音频4592manifest与seal `ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42`保持，不重解压重筛；原MMAR string_match SHA/AST，生成正文/GT/全部choices原样评分、不预抽字母，是迁移MCQ分数而非官方完整Pro，不需要NV-Embed/Qwen/NLTK。

FP32/batch1/seed1234/eval/inference_mode/noAMP-TF32/greedy1beam/max100/EOS0/noKV，逐token完整prefix重算，原benchmark选项序，prefix+100≤8192/no500截断；SoundFile逐声道16k sinc→mono→每段前30秒/右补480000，1–3段原序一次batched编码。空/非法答案计错，音频/执行错误停止续跑，不跳题缩分母。

## GitHub同步

助手不自动stage/commit/push或提交远程任务。用户本地审阅同步清单：

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_joint4_v2a_init214_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add V2 A init214 restart checkpoint evaluations"
git push
```

## 远程预览与CPU准入

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh all --preflight-only
```

check-args标准库零资产零vc；preflight-only完整CPU准入零vc。一次只加载一个精确checkpoint核四项，两checkpoint全部释放后才8vc，四catalog共享（Pro约49GB编码SHA一次），源214模型检查按各checkpoint准入和GPUworker复核。某checkpoint失败仅阻其4项、数据失败对应task，vc失败继续其他总体非零。每任务pdgpu-3090/1GPU8CPU32G/单节点/原镜像/mellow_c8204d8/TF4.54.1，保留CUDA容器隔离，只一可见卡才cuda0。

## 提交：方案互为替代，不重复

全部八项：

```bash
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh all
```

按checkpoint每条四项：

```bash
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step4264
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step8528
```

逐项八条：

```bash
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step4264-mmau
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step4264-mmar
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step4264-adqa
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step4264-mmau_pro_mcq
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step8528-mmau
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step8528-mmar
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step8528-adqa
bash code/RSmol/run_samsone356m_joint4_v2a_init214_eval_3090.sh v2a_init214_step8528-mmau_pro_mcq
```

## 输出、续跑及CPU汇总

输出独立 `outputs/RSmol/samsone356m_joint4_v2a_init214_eval_fp32_v1/v2a_init214/formal_20261224_182514223426759/step-<4264|8528>/<task>`，job/log按保存点和task隔离，generation逐行绑定版本/step/branch政策，run_config绑定目标SHA/源214准入/训练phase/source/data/prompt/query/scorer。锁/逐行fsync-checksum/断尾先备份/坏完整行和混身份拒绝，同身份重提仅补连续后缀，完成重提不生成。不要混合旧505、B/C或两个step结果。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash samsone356m_joint4_v2a_init214_eval/run.sh summarize all
bash samsone356m_joint4_v2a_init214_eval/run.sh summarize v2a_init214_step4264
bash samsone356m_joint4_v2a_init214_eval/run.sh summarize v2a_init214_step8528
```

CPU复评分 `bash samsone356m_joint4_v2a_init214_eval/run.sh score --source-output-dir <实际task目录>`；Pro/ADQA score和全部summary只读已保存结果与stdlib合同快照，无需源214、发布权重、S2或音频；MMAU/MMAR原CLI仍需已有评分依赖。summary核两个目标共享同一旧214身份且题目/prompt/query/waveform/features/raw1500/native50/mapping一致，给8528−4264准确率百分点，记录来源214历史。

## 本地验证边界

使用已有离线CPU依赖。真实tiny32及原训练producer一次实际optimizer更新；旧214/新4264/8528的计数头部为明确合成夹具，不冒充生产次数。源模型loader使用真实实现，原生完整构造配置部分按相应测试明确夹具；真实BPE/WAV/resample，独立密集数学/47层eager-SDPA，完整5305源5039微型WAV/19184结果夹具走真实reader/scorer/journal，正式GPU环境/生成/vc接口为mock。未读远程生产权重/完整真实音频，未运行CUDA、测显存吞吐/真实准确率或真实vc。报告 `audit_reports/samsone356m_joint4_v2a_init214_eval_validation.json`。

最终离线CPU完整31/31、0skip，入口437.343秒，源码测试期间稳定。1230旧来源保持、1264同步路径完整，Python3.10 AST/Bash/标准库预览和实际Bash链通过。实现身份 `c3ef9f1e6401c8b171cb812807de4550a3c3ebe4bdda2e356995bf8f686b560f`。远程生产权重/GPU/准确率/真实vc未执行。
