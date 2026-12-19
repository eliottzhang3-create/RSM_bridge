from pathlib import Path
import hashlib
import json

root=Path.cwd()
path=root/'RM.md'
before=path.read_bytes()
before_sha=hashlib.sha256(before).hexdigest()
if before_sha != 'dba5c5e213122119f5719e3c313cf4fde4839ded733832ce9434bfb53290e03d':
    raise SystemExit('RM changed concurrently; review before prepending')
report_path=root/'audit_reports/sdeval_test_emo_audio_prepare_validation.json'
report=json.loads(report_path.read_text(encoding='utf-8'))
if report['status']!='PASS' or report['tests_run']!=24 or not report['source_stable']:
    raise SystemExit('final validation evidence is not complete')
for rel,expected in report['source_sha256'].items():
    if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=expected:
        raise SystemExit('source changed after final validation: '+rel)
record='''## 2026-12-19：SD-Eval test-emo审计回传通过，交付两模型共用的CPU音频准备

用户远程原审计已实际AUDIT_READY：1289/1289，RAVDESS80/JL-Corpus384/MEAD825，0错误，91.191秒；1.066667～10.410667秒，共3987.077104秒；48k905/44.1k384，单声道464/双声道825。目录data/SDeval/1为2452 WAV、2为30 Parquet、3为48演员audio.tar内M4A。完整audit位于data/SDeval/audit_reports/test_emo_20261219_225704；script SHA eeba4cc9ebf8367fd8d3ab0f3a780734daed6da9819ffb01d813f846b037a874；metadata SHA feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac。metadata_origin_verified=false、第三方镜像与原发布字节等价NOT_PROVEN保留，不据此冒称新官方验证。

用户明确指定两个后续eval目标，均step3879：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_20261218_003639208904676/formal/checkpoints/model--step-3879.ckpt
本轮仅音频准备，两者共用同一输入；尚未交付本次GPU生成或CPU judge scorer。单遍32层与循环47逻辑调用/禁原生32槽cache各自模型合同保持，不能交叉套用。

新增code/RSmol/prepare_sdeval_test_emo_audio.py及README_prepare_sdeval_test_emo_audio.md。离线CPU、无Torch/CUDA/模型/API导入或提交。绑定完整旧audit状态/记录SHA/metadata逐行摘要/配额顺序及原locator，源容器size/mtime前后检查，提取音频再核encoded SHA；挂载别名按原root下相对路径映射，不比跨节点inode/device。RAVDESS80直接只读引用；JL384从指定Parquet row/index原字节提取；MEAD825只读指定actor/emotion/level/clip TAR成员，复用原FFmpeg/ffprobe4.2.9命令，写原48k/双声道FLOAT FP32 WAV，回读帧数/采样率/声道/FP32样本SHA与audit完全一致。无16k预重采样/mono/裁剪/补零/归一化/降噪/PCM16量化，不整体解包TAR。未来原Samsone前端仍逐声道16k→mono→native补480000。

默认新data/SDeval/prepared/test_emo_audio_v1；inputs.jsonl保留1289原序/ID/转写/info/五参考与音频相对路径及SHA，manifest封存来源/代码/metadata及完整输入seal，RAVDESS原目录仍需保留。只发布已回读音频后fsync journal，进程锁/原子文件/同身份续跑，未完成tail先备份，完整坏行/坏音频/错误身份拒绝，孤儿已发布文件验证复用不盲覆写；完成重提零新转换。verify仅读最终音频及provenance，不依赖Parquet/TAR/FFmpeg。AUDIO_READY+1289/80-384-825及独立AUDIO_VERIFIED才是数据准备完成；原audit无需重跑。

最终本地24/24通过、0skip、源码稳定43.209秒（主体42.672），Python3.10与真实CLI help/双preview通过。真实PyArrow Parquet/TAR/磁盘RIFF WAV/OS锁/fsync以及完整1289合成流程、独立FLOAT样本保真/保留>1值/中断续跑/变更拒绝/双根路径通过；SoundFile接口为独立PCM16/FLOAT RIFF测试器，M4A→双声道FP32的FFmpeg/ffprobe为明确夹具。未实际调用生产AAC/libsndfile转换；本机已有音频依赖权限受限，未安装或升级共享环境。初轮19项中1项测试因全局subprocess夹具影响NumPy.testing平台探测出错，改用直接array_equal后19项通过；完整24项及最终源码稳定24项通过，生产转换算法未因该夹具错误变化。报告audit_reports/sdeval_test_emo_audio_prepare_validation.json。

Windows本地代码→用户GitHub→远程Linux数据/执行；未stage/commit/push、联网下载生产数据、访问远程媒体/权重或提交GPU。用户按新README精确同步，在远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8后运行python -B -u code/RSmol/prepare_sdeval_test_emo_audio.py prepare，再同脚本verify。回传prepare_report.json和verify末行。未登记真实转换/模型加载/准确率PASS。本文仅前插，原RM全部字节完整保留。

'''
prefix=record.encode('utf-8')
path.write_bytes(prefix+before)
if path.read_bytes()[len(prefix):]!=before:
    raise SystemExit('RM historical bytes changed')
report['rm_history_preserved']={'previous_bytes':len(before),'previous_sha256':before_sha,
    'prefix_bytes':len(prefix),'tail_exact':True}
report['development_history']=[
    'Initial 19-case run: 18 passed, one fixture error caused by NumPy.testing platform lookup using the globally patched subprocess.',
    'Used numpy.array_equal directly; 19/19 passed. Expanded 24/24 passed.',
    'Final stable source run: 24/24 passed, no skips; actual codec validation remains remote.'
]
report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'rm_history_preserved':True,'previous_bytes':len(before),'prefix_bytes':len(prefix)}))
