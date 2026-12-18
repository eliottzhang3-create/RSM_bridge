"""Prepare route documentation, exact sync inventory and syntax checks."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
OLD='samsone356m_mesh_l14_28x2';NEW=OLD+'_aggressive_init'
SOURCE=ROOT/'code/RSmol'/OLD;DEST=ROOT/'code/RSmol'/NEW
text=(SOURCE/'README.md').read_text(encoding='utf-8')
text=text[:text.index('最终本地验收 **15/15')]
text=text.replace('# Samsone356M L14–28 两遍、五槽 MeSH 正式训练',
    '# Samsone356M L14–28 两遍五槽 MeSH：激进读取初始化消融')
text=text.replace('本包从已有356M原生构造/训练、五槽MeSH及SPRI v4数据控制流复制后隔离适配。',
    '本包从已交付356M五槽MeSH路线完整复制隔离；训练语义仅改变read_0和read_final两组初始bias。')
text=text.replace('163份母本及共享依赖','218份原MeSH/非循环baseline/母本及共享依赖')
text=text.replace(OLD,NEW)
text=text.replace('[0,4.8,1.85,-2,-2]','[-0.55,2,0.35,-3,-3]')
text=text.replace('[-0.5,-0.5,4,1.5,-0.5]','[-1.5,-1.5,4,2.65,-1.5]')
text=text.replace('/dev/shm/samsone356m_mesh_', '/dev/shm/samsone356m_mesh_aggressive_')
text=text.replace('schema451','schema453')
text=text.replace('tests/validate_samsone356m_mesh.py','tests/validate_samsone356m_mesh_aggressive.py')
text=text.replace('audit_reports/samsone356m_mesh_validation.json','audit_reports/samsone356m_mesh_aggressive_validation.json')
text=text.replace('Add isolated Samsone356M five-slot MeSH two-epoch training','Add isolated Samsone356M aggressive MeSH initialization')
anchor='## 数据、loss及训练配方'
section='''## 初始化对照范围

相对原版模型初始化，只有 `routers.read_0.bias` 和 `routers.read_final.bias` 两个state tensor不同。
六个router weight仍全零，其余四组bias、所有原发布权重、参数数目和47层执行轨迹完全相同。
`recurrent.py/model.py/initialization.py/data.py/train.py/optimization.py/checkpoint.py/preflight.py/smoke.py`保持母本原字节。
源码/contract身份和route/schema/输出目录变化用于隔离实验，不改变其他训练数学。
从同一原发布权重重新开始，不把原版已训练checkpoint作为新版初始化或full-resume。

| 初始softmax | m0 | m1 | m2 | m3 | m4 |
| --- | --- | --- | --- | --- | --- |
| read_0 | 6.08299% | 77.90544% | 14.96173% | 0.52492% | 0.52492% |
| read_final | 0.32141% | 0.32141% | 78.64723% | 20.38853% | 0.32141% |

按加性写入展开，新版第二遍Core入口约为`0.06083*h_emb + 0.76006*Prelude输出 + 0.15127*第一遍Core输出`。
Coda入口约为`0.003214*h_emb + 0.009670*Prelude输出 + 0.767233*第一遍Core输出 + 0.203758*第二遍Core输出`。
这是各版本自身输出的代数系数，不是输出范数占比；初始路由分布随后正常训练，并不固定这些比例。
相同数据/sealed文本、两轮seed排列、逐rank样本分配、完整目标、loss、所有23086次LR/WD和更新预算均对齐原MeSH。
新版full-resume必须继承所有已学得router weight/bias及moments，禁止恢复后重置初始化。
原版schema451与非循环schema452不接受为本route schema453的resume。

'''
assert anchor in text
text=text.replace(anchor,section+anchor)
text=text.replace('真实双Gloo rank/GA4/空rank尾批','真实双Gloo rank/micro4/GA4/空rank尾批')
text+='\n新增验收还覆盖仅两初始bias差异、请求softmax与真实Core/Coda输入系数、全更新LR/WD/排列/完整v4 token对齐，\n以及已学路由和Adam完整恢复不重置、原版与新版互相拒绝跨route resume。\n交付证据另见`audit_reports/samsone356m_mesh_aggressive_delivery.json`。\n'
(DEST/'README.md').write_text(text,encoding='utf-8',newline='\n')
entries=set()
for package in (OLD,'samsone356m_nonloop_baseline'):
    entries.update((ROOT/'code/RSmol'/package/'sync_files.txt').read_text().splitlines())
entries={n for n in entries if n and n!='RM.md' and not n.startswith('audit_reports/')}
entries.update(p.relative_to(ROOT).as_posix() for p in DEST.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
entries.update(['code/RSmol/run_'+NEW+'_3090.sh','tests/test_samsone356m_mesh_aggressive.py',
    'tests/samsone356m_mesh_aggressive_cpu_worker.py','tests/validate_samsone356m_mesh_aggressive.py',
    'code/RSmol/'+NEW+'/sync_files.txt'])
(DEST/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
for p in [*DEST.glob('*.py'),*(ROOT/'tests'/n for n in ('test_samsone356m_mesh_aggressive.py',
    'samsone356m_mesh_aggressive_cpu_worker.py','validate_samsone356m_mesh_aggressive.py'))]:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
print('Python3.10 AST passed; sync paths',len(entries))
