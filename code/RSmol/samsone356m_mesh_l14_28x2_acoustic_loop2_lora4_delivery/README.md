# 原入口修订：无LoRA、精确E3/E4两轮声学训练

[实现与配置](../samsone356m_mesh_l14_28x2_acoustic_loop2_lora4/README.md)。入口保留历史`loop2_lora4`名称，实际schema501/无LoRA、首步整体训练；声学LR为最终更正`1e-6→8e-5→8e-6`。默认来源495 step4264及已学routers不变，新Adam/step0两轮4264更新。

本地审阅清单后执行（包含旧lora.py的删除）：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Revise acoustic training to exact E3 E4 without LoRA and fix checkpoint publication"
git push
```

远程提交一次：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh
```

首次不传resume，不续旧四轮失败任务。新输出route为`samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2`。默认8GPU64CPU256G/pdgpu3090；原manifest不重建，新两视图CPU索引自动建立；先完整staging，再GPU训练和保存探针。
保存修复采用独立CPU快照，开训探针实际写盘重载并还原全状态。`revision_e3e4_before.json`保留修订前hash与原排列函数，验证旧E3/E4精确一致。
本地CPU/Gloo为明确微型夹具，生产checkpoint和GPU训练仍待服务器验证。本轮未自动暂存commitpush或远程提交。

当前完整本地CPU/Gloo验收：23/23、零跳过，209.368秒；695旧来源保持。本机CUDA不可用，生产GPU仍待节点探针验证。
