# Samsone356M MeSH Stage2：最终read加入第二轮输出，独立read_final学习率

本包完整复制隔离原`samsone356m_mesh_l14_28x2_stage2`训练设施。来源、数据和共有训练配方沿原版Stage2；最终read扩展为：

```text
z_final = W_read_final * x2 + b_read_final + U * N(v2)
r_final = softmax(z_final, five slots)
coda_input = sum_s r_final[s] * M_after_second_write[s]
```

x2是第二轮L14–28输入，v2是该轮L28输出。先原write_1将原v2写入memory，再执行新read_final；其他五个router和读写规则保持。
N为FP32逐token沿hidden维的无可训练缩放RMSNorm：v*rsqrt(mean(v²)+1e-5)，不归一化token维、不引入gamma/bias。
U为Linear(960,5,bias=False)，零初始化，新增4800参数。六个原Linear960→5共28830参数继承；累计新增33630。
仍32物理/47逻辑、五槽、六次路由分布：L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head。
memory每forward从原多模态embeddings与四零槽重建，全槽加性可写。所有实际音频/SEP/文本token使用同一最终读取公式，完整反传、不detach。

## 模型来源与加载顺序

默认--checkpoint为用户指定的原Stage1最终模型：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt
```

按原source validator核schema451/route/MESH/23086/[2,0]/两轮/1477384行geometry/原完整recipe/context8192/完成scheduler及合同摘要。
原发布356M（--base-checkpoint）只作原生构造及冻结值参照，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
先构造原五槽六router模型并strict覆盖完整Stage1 state，检查键shape/FP32-finite/冻结逐值checksum/绑定head/原五组具名库存，逐值复核Projector/LM32/FinalNorm及所有已学router W,b；之后才注册U并置零，原Parameter对象保持。
Stage1来源和发布参照分别绑定bytes/SHA、加载前后重核，不扫描Stage1训练数据。
源checkpoint完整torch.load仍有I/O，但不构造或恢复其optimizer/moments/scheduler/RNG/游标。新Stage2从step0和新AdamW/schedule/seed开始。

## 六个optimizer组和学习率

| 参数 | 首次实际更新 | warmup峰值 | 最终实际更新 | WD |
| --- | --- | --- | --- | --- |
| Projector decay/no-decay | 1e-6 | 1e-5 | 1e-6 | .01 / 0 |
| LM32/FinalNorm decay/no-decay | 1e-6 | 2e-5 | 2e-6 | .01 / 0 |
| 其他五个router的W,b | 1e-6 | 4e-5 | 4e-6 | 0 |
| read_final原W,b及新增U | 1e-6 | 6e-5 | 6e-6 | 0 |

read_final独立组恰好三个tensor；其他router组恰好十个tensor。矩阵U也明确WD0。
总计六具名AdamW组，betas(.9,.999)/eps1e-8/foreach-fusedFalse；5%linear warmup+cosine跨两轮连续。
其他共有参数的实际更新LR/WD与原Stage2完全一致；不使用direct-S2的Stage1高学习率。
U=0时初始forward/loss及共有参数裁剪前梯度对齐原版；新增U梯度参与同一次globalclip1，所以更新后不要求轨迹一致。

## S2训练与数据生命周期

封存`data/Mizar/s2_samsone_paths_filtered_v2`全部原录音、直接答案、题选顺序、gold和seal保持。
2epochs/seed1234/8GPU×micro4×GA4=GBS128；每轮randperm，无重复补齐、丢尾或跨轮拼尾。
实际N由seal读取，steps/epoch=ceil(N/128)，总步两倍，warmup=ceil(total*5%)。历史N272824时2132/4264/214，尾56条（每rank7，micro4+3，实际GA2），总545648曝光。
保留rank-local micro答案EOS有效token均值，再平均实际micro和活跃rank；空rank零贡献。GA/DDP后全参数globalclip1，非有限更新前失败。
FP32参数/激活/梯度/Adam moments，dropout0/noAMP-noTF32-noScaler/noKV-noactivation checkpoint。
冻结Whisper/pooler eval、SEP、绑定embedding/head；Projector、LM32/FinalNorm、六router和U从首步训练。
原SoundFile逐声道16k→mono→首30秒/右补480000→Whisper50及native lowercase/ASCII/prune/精确answer cue保持。
SEP/audio50/SEP/prompt/完整直接答案/EOS0，动态右pad、8192上下文、max_tokens=None、不截断，不用旧500上限。
CPU只metadata/text准入，不重扫解全库音频；节点共享路径立即训练，后台raw字节复制，完成后optimizer边界全rank切换。
独立`/dev/shm/samsone356m_mesh_readout_s2_<token>`、raw+32GiB余量及owner/token安全清理；退出先回收producer/解码线程。
保留正式作业内最长实际micro4/GA4两次临时更新，覆盖Adam moments后精确恢复模型/RNG，不消费正式步，不自动降batch/精度或截断。

## 同步与正式提交

本地Windows只维护核心代码，经用户GitHub同步；权重、数据和GPU执行在远程Linux。
统一说明/源保护/同步清单见`../samsone356m_mesh_final_read_output/`。用户审阅后在本地仓库根：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_final_read_output/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated MeSH Stage2 final-read output conditioning and separate LR"
git push
```

远程RSLAM根预览和提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_final_read_output_stage2_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_final_read_output_stage2_3090.sh
```

默认来源已配置，首次不传resume，不需要重做S2或运行Stage1。
CPU完整准入后一次vc：pdgpu-3090/8GPU/64CPU/256G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。
--check-args为标准库纯预览，不读资产；--preflight-only只CPU、不提交；保留显式路径/workers/内存/queue覆盖。

## 输出与完整恢复

schema469，stage=MESH_FINAL_READ_OUTPUT_STAGE2；独立route为`samsone356m_mesh_final_read_output_stage2_5slot_fp32_2epochs_gbs128_rf6e5_v1`。
默认outer在`outputs/RSmol/<route>/formal_<timestamp>/`，训练产物在其formal/，日志在`code/RSmol/log/samsone356m_mesh_final_read_output_stage2/`。
每1000及warmup/轮边界/末步保存，保留三关键点与最近两普通；历史N最终`formal/checkpoints/model--step-4264.ckpt`，实际以seal几何为准。
完整checkpoint保存模型/U、六组具名Adam/moments/nextLR、游标、每rank Python/NumPy/CPU/CUDA RNG及来源/发布/数据/代码/环境合同。
仅本schema/route/stage原outer最新完整未完成断点能full-resume，拒旧451/454/457及其他架构；重建初始结构后由新checkpoint完整覆盖已学U，不在恢复后置零。

```bash
bash code/RSmol/run_samsone356m_mesh_final_read_output_stage2_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

metrics保留六个router的概率/熵/有效token数，read_final另记base logits RMS、U*N(v2) RMS、比例及更新后U L2；padding/空rank不计。概率不作为因果重要性证明。
完成需两轮精确覆盖/2N曝光、动态总步、冻结保持、最终完整checkpoint重读逐值一致及training_report PASS/TRAINING_PASS。
旧Stage2 evaluator不接受本新schema；本轮交付训练，正式评测待后续隔离适配。

## 本地验收

```powershell
python -B tests/validate_samsone356m_mesh_final_read_output.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_mesh_final_read_output_delivery.py
```

结果见`audit_reports/samsone356m_mesh_final_read_output_validation.json`和delivery.json。
测试使用真实小宽32层LM/完整tokenizer/真实WAV/封存S2/双进程Gloo；生产规模发布构造、tiny encoder/features、Stage1最终23086元数据和conda/vc为明确夹具。
本地检查不证明生产权重/全库音频、CUDA/NCCL、显存吞吐或收敛通过；未提交远程作业或自动Git提交。

最终当前版本离线CPU/Gloo **22/22通过、0跳过**，完整入口229.912秒；受测源码稳定，399份旧来源保护通过。真实Gloo两轮训练/空rank尾批/轮内轮边界模型和六组Adam/RNG恢复、零U初始等价/非零独立方程与全梯度/eager-SDPA、全部4264位置LR及read_final三张量分组通过。首轮meta库存检查无法比较无数值meta张量，修正为meta只核结构/对象、真实CPU仍逐值核验后完整重跑通过。交付另核431同步路径、Bash/README与实际纯参数预览。未读取远程生产权重或执行CUDA/NCCL/真实vc。
