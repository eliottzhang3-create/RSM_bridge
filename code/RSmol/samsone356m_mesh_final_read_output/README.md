# Samsone356M 最终read输出条件化 Stage2 交付

完整训练与提交说明见[隔离训练包](../samsone356m_mesh_final_read_output_stage2/README.md)。

从指定原Stage1最终23086完整继承六个已训练router，再新增零初始化U：
`softmax(W_read_final*x2+b_read_final+U*RMSNorm(v2))`。
RMSNorm无可训练缩放、eps1e-5；U无bias，新增4800参数；五槽/双循环/47逻辑调用保持。
read_final的原W,b与新增U独立采用`1e-6→6e-5→6e-6`，其他五router`1e-6→4e-5→4e-6`，Projector/LM沿原Stage2。
schema469/MESH_FINAL_READ_OUTPUT_STAGE2与旧Stage2及direct-S2隔离。

用户本地审阅`sync_files.txt`后自行GitHub同步；远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_final_read_output_stage2_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_final_read_output_stage2_3090.sh
```

首次不传resume，默认来源就是用户指定的23086 checkpoint；8GPU/64CPU/256G/pdgpu-3090，S2两轮/GBS128/FP32。
`parent_sources.json`保护复制前399份旧来源，`rm_before.json`登记RM前插前原字节。用户其他已有修改保持。
实际本地验收和交付状态以`audit_reports/samsone356m_mesh_final_read_output_{validation,delivery}.json`为准。
训练完成、CUDA/NCCL显存吞吐和正式评分仍需远程证据。
