"""Publish verified aggressive-init delivery and prepend exact-byte RM handoff."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_mesh_l14_28x2_aggressive_init.contract import code_identity
PACKAGE=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init'
SOURCE=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2'
report=json.loads((ROOT/'audit_reports/samsone356m_mesh_aggressive_validation.json').read_text(encoding='utf-8'))
assert report['status']=='PASS_LOCAL_CPU' and report['tests']==19 and report['skipped']==0
assert report['code_identity']==code_identity()
for n,h in report['source_raw_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
parents=json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in parents.items())
unchanged=('initialization.py','recurrent.py','model.py','data.py','native_text.py','native_preprocessing.py',
    'train.py','optimization.py','checkpoint.py','preflight.py','smoke.py')
assert all((SOURCE/n).read_bytes()==(PACKAGE/n).read_bytes() for n in unchanged)
body=(PACKAGE/'README.md').read_text(encoding='utf-8')
body+=f"\n最终本地验收 **{report['tests']}/{report['tests']}通过，0跳过**，含交付检查{report['seconds']}秒；源码测试期间稳定、{len(parents)}份保护文件不变。\n"
body+='真实双Gloo使用micro4/GA4、33行两轮含单真实样本空rank尾批，轮内及轮边界恢复时模型/五组Adam/RNG精确一致，续训FP32容差内一致。\n'
body+='沙箱拒绝读取既有SoundFile依赖后，经本次命令授权仅在本地沙箱外运行离线CPU/Gloo验证；未安装联网、读取生产资产或提交GPU。\n'
(PACKAGE/'README.md').write_text(body,encoding='utf-8',newline='\n')
rm=ROOT/'RM.md';old=rm.read_bytes()
heading='## 2026-12-18：交付Samsone356M五槽MeSH激进初始化消融，仅改两组read bias'
entry=f'''
用户要求基于run_samsone356m_mesh_l14_28x2_3090.sh增强初始化，先只读计算与计划，再明确授权复制隔离修改和交付正式命令。新增code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init与run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh。训练语义仅改read_0 bias为[-.55,2,.35,-3,-3]、read_final为[-1.5,-1.5,4,2.65,-1.5]；write_pre/read_pre/write_0/write_1四组bias不变，六个独立Linear960→5 weight仍全零，全部router正常训练。218份原MeSH/非循环baseline/旧356M与共享依赖原字节保护见parent_sources.json。仍本地Windows核心代码→用户GitHub→远程Linux资产执行，无子agent、安装联网、自动Git暂存commitpush或实际生产GPU提交。

新旧初始化模型state键/shape完全相同，只有read_0.bias和read_final.bias两张量不同，其余所有值逐值相同。read_0初始softmax为[6.08299%,77.90544%,14.96173%,.52492%,.52492%]；read_final为[.32141%,.32141%,78.64723%,20.38853%,.32141%]。加性写入下，第二遍Core入口约.06082986*h_emb+.76005816*Prelude输出+.15127015*第一遍Core输出；Coda入口约.00321413*h_emb+.00966980*Prelude输出+.76723276*第一遍Core输出+.20375783*第二遍Core输出，后者第二遍输出系数原约.07773854。系数是各模型自身输出的代数展开，不是范数占比。M0仍是Prelude前完整多模态embedding、M1–4零，五槽均加性可写；pre query和值为Prelude输出，loop query为对应Core输入/write value为Core输出，read_final在第二次写后读入Coda。物理32/逻辑47、L1–13→L14–28两遍共享→L29–32→FinalNorm/head一次、28830新增参数、完整反传和原RoPE/noKV保持。

initialization/recurrent/model/data/native_text/native_preprocessing/train/optimization/checkpoint/preflight/smoke等11个Python文件与原版逐字节相同，只contract两bias及route/schema、launcher/staging命名空间和文档/来源摘要作隔离变更。仍同原发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定，strict完整继承Whisper/projector/SEP/LM转FP32，仅模型初始化，新AdamW/scheduler/RNG，不用原MeSH已训练权重。原生32×960/FF2560/15:5GQA/34111绑定词表保持，随包360M配置tokenizer仅构造分词，无基础权重下载。

同已PASS data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行（AudioMCQ direct570625/CoT149899；ReasonAQA MCQ348411/yesno6625/open333969/caption67855），不重合并筛选/选项重排或全库时长审计。保留完整目标CoT、原生lowercase/ASCII/prune/精确 answer: 、SEP/audio50/SEP/prompt/full target/EOS0及mask。8192实际上下文/max_tokens=None，不截断或带500/1024限制。CPU只metadata/text索引，不stat/open/decode音频；训练正常SoundFileFP32→16k→mono/首30右补→Whisper50。相同seed1234+epoch randperm及逐rank窗口、严格8GPU×micro4×GA4=GBS128/2epochs，11543更新每轮/尾8，总23086与2954768曝光，无补齐丢尾或跨轮拼尾。相同microbatch有效目标token均值→实际micro/活跃rank均值CE，单最终出口无其他loss。

训练Projector/LM32含finalnorm/六routers；冻结Whisper/pooler eval、SEP和绑定embed-head。FP32/noAMP/noTF32/noScaler/dropout0/noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、Norm/bias与routerWD0，五具名组。全组起1e-6，Projector峰3e-5/末3e-6、LM峰5e-5/末5e-6、routers峰1e-4/末1e-5；全程ceil5%=1155warmup后cosine到23086，epoch2不重启；GA/DDP后globalclip1，非有限失败。数据/完整文本及全部23086更新LR/WD与原MeSH一致。shared-first后台raw staging复用，独立/dev/shm/samsone356m_mesh_aggressive_<token>、原字节+32GiB余量/缺size节点stat/源前后stat与目标size/owner清理，复制完optimizer边界全rank切换；最长实际micro4/GA4两临时更新覆盖Adam moments后精确还原模型RNG，不消费正式步，OOM不自动改batch精度或截断。

独立route samsone356m_mesh_l14_28x2_aggressive_init_5slot_fp32_2epochs_gbs128_v1/schema453；完整保存模型含已学router weight/bias、五组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG以及数据代码环境初始化合同。每1000及1155/11543/23086保存，三关键点+最近2普通保留；只本outer最新未完成同合同snapshot full-resume，不接受原版451/非循环452或其他route。CPU绑定resume bytes/SHA、GPU加载前后复核；恢复strict覆盖全部已学router参数，不重新应用初始bias，metrics备份回退。日志原六router有效token概率/熵及CE/五LR/clip/读取模式保持。最终两轮精确覆盖/23086/2954768、冻结保持、最后model--step-23086.ckpt完整重读一致和training_report PASS/TRAINING_PASS才训练完成。

最终{report['tests']}/{report['tests']}本地离线CPU/Gloo通过、0skip，测试主体及入口耗时见audit_reports/samsone356m_mesh_aggressive_validation.json（入口{report['seconds']}秒），源码稳定、218保护文件不变。覆盖只有两bias初值差异、11文件母本原字节、六weight全零/其他四bias相同、请求softmax与真实第二Core/Coda系数、独立五槽公式/query/完整梯度参考、原生32/47轨迹/因果labels/SEP/EOS与所有层/routers梯度、生产960/2560/15:5 meta库存28830新增、strict BF16模型-only继承与新optimizer/错源拒绝（构造为明确夹具）、完整tokenizer/真实WAV/CoT>500及新旧v4索引逐记录相同、全更新LR/WD/两轮排列/分片/geometry一致、已学router及Adam恢复不reset与原新route双向拒绝；双Gloo micro4/GA4、33行两轮含单真实样本空rank尾批、轮内及轮边界完整模型/Adam/RNG恢复和FP32容差续训一致；独立不同目标长度micro均值梯度参考、最长探针精确还原、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交/失败清理。音频encoder/features、发布构造及conda-vc为明确夹具，未读生产权重/音频或跑CUDA-NCCL显存吞吐收敛；沙箱拒绝既有SoundFile读取后经本次命令批准仅本地沙箱外离线测试，未安装联网。README/sync及audit_reports/samsone356m_mesh_aggressive_{{validation,delivery}}.json交付。

用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。默认pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1。--preflight-only可只CPU；首次不传resume，原发布源/v4已默认，中断只传本outer/formal/checkpoints/model--step-STEP.ckpt。新独立outputs/RSmol/<route>/formal_<timestamp>/formal、log/samsone356m_mesh_l14_28x2_aggressive_init及index_cache。本条前插保留写入前最新RM全部原字节。

'''
assert not old.startswith(heading.encode('utf-8')),'already finalized'
assert rm.read_bytes()==old
rm.write_bytes((heading+'\n\n'+entry.lstrip()).encode('utf-8')+old)
assert rm.read_bytes().endswith(old)
entries=set((PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines())
entries.update(['RM.md','audit_reports/samsone356m_mesh_aggressive_validation.json','audit_reports/samsone356m_mesh_aggressive_delivery.json'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
delivery=dict(status='PASS_DELIVERY',code_identity=code_identity(),validated_source_unchanged=True,
    tests=report['tests'],skipped=report['skipped'],protected_files=len(parents),protected_changed=[],
    runtime_parent_files_exact=list(unchanged),only_initial_state_differences=['routers.read_0.bias','routers.read_final.bias'],
    sync_paths=len(entries),rm_prepend_only=True,previous_rm_sha256=hashlib.sha256(old).hexdigest(),
    remote_command='bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh',
    production_execution='NOT_RUN',production_checkpoint_audio='REMOTE_ONLY_NOT_READ',git_commit_push='NOT_RUN')
(ROOT/'audit_reports/samsone356m_mesh_aggressive_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
assert all((ROOT/n).is_file() for n in entries)
ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True)
assert ignored.returncode==1 and not ignored.stdout,ignored.stdout
for p in [*PACKAGE.glob('*.py'),*(ROOT/'tests'/n for n in ('test_samsone356m_mesh_aggressive.py',
    'samsone356m_mesh_aggressive_cpu_worker.py','validate_samsone356m_mesh_aggressive.py'))]:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    assert all(line.rstrip()==line for line in p.read_text(encoding='utf-8').splitlines()),p
assert report['code_identity']==code_identity()
print(json.dumps(delivery,ensure_ascii=False))
