# L10–28原地修订：214步准备固定LR=1e-6

入口和包路径保持。仅L10–28改为：准备214次真实更新的全部11个参数组始终使用1e-6，无warmup/衰减；随后保留完整模型参数，重建Adam/动量/调度、重置RNG与游标，再从正式step0开始。
正式两epoch调度完全保持：N272824/GBS128时重新warmup214步，第214次正式更新到各组峰值，再余弦衰减，最终正式checkpoint4264。实际总4478更新。L5–28不修改，仍为原准备LR前缀。

初始化发布356M、fresh routers、P2复制、V2-A、E1原序/E2 uniform24、数据顺序、冻结范围、staging、保存和重置规则不变。schema520、route、输出默认路径保持，recipe revision与代码身份更新，旧递增准备LR任务不能作为本次完整resume。首次重新运行不要传旧resume。新建默认时间戳输出，不覆盖旧任务。

本地审阅L10专用同步清单后执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_repool_range214_delivery/sync_l10_constprep.txt
git diff --cached --stat
git commit -m "Keep L10 preparation LR constant and retain fresh formal warmup"
git push
```

服务器执行一次：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_3090.sh
```

预览应显示`constant_all_groups_LR1e-6`和`formal_warmup214_at_N272824_then_cosine`。默认8GPU64CPU256G/pdgpu3090；完整staging后准备与正式阶段各做实际更新/保存重载探针，不自动降批次或精度。

保存断点的scheduler和optimizer LR按准备/正式阶段分别核验；prepare恢复继续恒定LR，formal恢复继续原warmup/cosine，不重复重置。正式step0仍空Adam，准备终点与正式0模型逐值一致，最终Adamstep4264。

```powershell
python -B tests/validate_samsone356m_l10_constprep.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_l10_constprep_delivery.py
```

本地使用明确微型CPU/Gloo夹具，检查全部214准备LR和4264正式LR、实际两阶段lr_used/next、六个恢复点及两个阶段写盘重载探针。真实生产权重、CUDA/NCCL/3090显存吞吐和收敛未在本地执行，不以CPU PASS替代生产GPU验证。原L5和共享测试源码保留。

本次完整本地验收：12/12通过，0跳过，353.71秒；源码测试期间稳定，58份保护文件未改。详见`audit_reports/samsone356m_l10_constprep_validation.json`。
