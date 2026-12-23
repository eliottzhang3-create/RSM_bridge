# 局部声学重池化交付

[实现、数学及全部配置](../samsone356m_mesh_l14_28x2_acoustic_repool_qo/README.md)。从当前501复制隔离，新schema502；来源495 step4264含六routers，Question+Options→raw1500局部30帧重池化、独立P2复制、Audio入口差值，sigmoid(gamma_logit)、logit初值-2。P2 LR1e-6→4e-5→4e-6；两轮精确E3/E4、GBS128、新4264步。

本地审阅同步清单后执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add prompt conditioned local acoustic repooling with independent copied projector"
git push
```

远程提交一次：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_3090.sh
```

首次不传resume，默认来源已配置。默认8GPU64CPU256G/pdgpu3090；原manifest无需重建。完整staging后才实际最长输入/全部Adam及checkpoint写盘重载探针，再正式训练；不自动降batch或精度。
独立输出route为`samsone356m_mesh_l14_28x2_acoustic_repool_qo_5slot_fp32_e3e4_2epochs_gbs128_v1`。旧501/500任务不能fullresume到本版；本版中断后只选其最新完整未完成快照。
父来源734文件hash保护；本地CPU/Gloo使用明确微型夹具，生产checkpoint/GPU收敛及显存吞吐尚待服务器验证。评测502需后续隔离适配。本轮未自动Git暂存commitpush或远程vc提交。

当前完整本地验收：19/19 CPU/Gloo、零跳过，209.907秒；734旧来源保持。本机CUDA不可用，生产GPU仍待节点探针验证。
