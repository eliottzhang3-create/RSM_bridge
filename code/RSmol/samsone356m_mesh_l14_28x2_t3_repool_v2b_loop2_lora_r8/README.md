# T3原地修订：V2-A＋Loop2 LoRA，504 step214模型初始化

保留历史脚本/包名中的v2b，实际为V2-A；原V2-B训练合同和输出只作历史记录。
默认来源是用户指定504 Joint4 formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt。
完整继承已有LM/P1/独立P2/Router/QK/Norm/gamma，仅新V2-A的fusion_scale/window_gate_scale/window_gate_bias三个4维向量置零。
严格核source_contract_504_step214.json及全keys/shape/FP32/finite/tie/冻结摘要，源全Whisper冻结口径独立于目标；只允许缺这12个参数。
继承已学P2，不重新P1覆盖；无V/O，无相关性向量，使用V2-A head均值/原384维Value与动态融合/window Gate。
新Loop2 LoRA r8/alpha16/scale2/dropout0，仅L14–28七投影第二遍全序列；A独立Kaiming/B0，基础LM及RePool同时训练。
Whisper全冻结。构造后初始行为在浮点容差内对齐来源504，不要求共有梯度相同。

全新Adam/RNG/调度/cursor0，两完整epoch4264新更新，不扣除来源214，不恢复旧任务进度。
原S2 StrongAC+AVQA只读，E1原序/E2精确495 uniform24含恒等，seed1234/shuffle0,1/答案EOS保持。
8GPU micro4 GA4=GBS128/64CPU256G；warmup214＋单两epochcosine末峰10%。
LM/FinalNorm峰5e-5，P13e-5，Router/LoRA1e-4，QK/Norm/gamma/动态向量2e-4，独立P2含LayerNorm6e-5；均起1e-6。
12具名AdamW组，矩阵WD.01/Norm-bias-Router-Gate向量0、原CE/globalclip1/FP32/dropout0/noAMP-TF32-KV-recompute保持。
完整raw staging/allrank同步后才模型/真实两临时更新save-reload探针/训练；原owner-token和32GiB余量保持。
保存214/1000/2000/2132/3000/4000/4264七个完整断点，最终4264保留全Adam，E2不进入phase2。
新route/output/index合同显式v2a_init504_step214，拒旧T3 V2-B及其他实验fullresume；来源目录只读，禁止新输出写入其整run。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8_3090.sh
```

默认504 step214已设；首次不传resume。--preflight-only只CPU。仅恢复新版自身最新完整--resume-checkpoint。
同步/恢复详情见../samsone356m_mesh_t34_v2a_init214_delivery/README.md。
本地验证见audit_reports/samsone356m_mesh_t3_v2a_init504_validation.json latest；微型已学tensor/旧214头部是明确夹具，不替代生产来源、全库音频、CUDA/NCCL或3090收敛验证。
