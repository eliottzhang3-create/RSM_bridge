# T4新增：V2-A＋Whisper最后block3解冻，504 step214模型初始化

从修订后的T3复制隔离，删除LoRA，保留同一起点的V2-A。
默认来源是用户指定504 Joint4 formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt。
完整继承已有LM/P1/独立P2/Router/QK/Norm/gamma，仅新V2-A的fusion_scale/window_gate_scale/window_gate_bias三个4维向量置零。
严格核source_contract_504_step214.json及全keys/shape/FP32/finite/tie/冻结摘要，源全Whisper冻结口径独立于目标；只允许缺这12个参数。
继承已学P2，不重新P1覆盖；无V/O，无相关性向量，使用V2-A head均值/原384维Value与动态融合/window Gate。
仅解冻audio_lm.audio_encoder.encoder.encoder.layers.3.*，含内部Attention/FFN/bias/Norm，共1774080原有参数。无LoRA。
输出LayerNorm及pooler冻结但传梯度；raw与native50均不detach，不包encoder整体no_grad。P1主路与RePool侧路同时向block3传梯度。
卷积、位置、前三block、输出Norm及pooler始终eval，仅block3随train/eval切换，functional dropout和LayerDrop0。
仅block3参与音频训练。构造后初始行为在浮点容差内对齐来源504，不要求共有梯度相同。

全新Adam/RNG/调度/cursor0，两完整epoch4264新更新，不扣除来源214，不恢复旧任务进度。
原S2 StrongAC+AVQA只读，E1原序/E2精确495 uniform24含恒等，seed1234/shuffle0,1/答案EOS保持。
8GPU micro4 GA4=GBS128/64CPU256G；warmup214＋单两epochcosine末峰10%。
LM/FinalNorm峰5e-5，P13e-5，Router1e-4，QK/Norm/gamma/动态向量2e-4，独立P2含LayerNorm6e-5；共享组起1e-6，Whisper组1e-7→5e-6→5e-7。
13具名AdamW组，矩阵WD.01/Norm-bias-Router-Gate向量0、原CE/globalclip1/FP32/dropout0/noAMP-TF32-KV-recompute保持。
完整raw staging/allrank同步后才模型/真实两临时更新save-reload探针/训练；原owner-token和32GiB余量保持。
保存214/1000/2000/2132/3000/4000/4264七个完整断点，最终4264保留全Adam，E2不进入phase2。
新route/output/index合同显式v2a_init504_step214，拒旧T3 V2-B及其他实验fullresume；来源目录只读，禁止新输出写入其整run。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1_3090.sh
```

默认504 step214已设；首次不传resume。--preflight-only只CPU。仅恢复新版自身最新完整--resume-checkpoint。
同步/恢复详情见../samsone356m_mesh_t34_v2a_init214_delivery/README.md。
本地验证见audit_reports/samsone356m_mesh_t4_v2a_init504_validation.json latest；微型已学tensor/旧214头部是明确夹具，不替代生产来源、全库音频、CUDA/NCCL或3090收敛验证。

T4的Whisper组矩阵WD.01/内部Norm与bias0，与共享组共同clip1。Adam全部4264新更新；不继承来源214的optimizer或数据位置。仅新增12个V2A参数，解冻block3增加可训练既有参数，不新增声学模块。
