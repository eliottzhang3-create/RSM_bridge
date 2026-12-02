"""Synthetic-only local visual QA, not experimental Samsone data."""
import argparse
from pathlib import Path
import sys
import sysconfig
import importlib.util
from unittest.mock import patch
import json
import math
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--dependency-dir',type=Path,action='append',default=[]);a=p.parse_args()
    sys.path[:0]=[str(x.resolve()) for x in a.dependency_dir]+[str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    import numpy as np
    from samsone356m_angular import results, config, storage
    from samsone_stage1 import common
    folder=ROOT/'.codex_pair_tests/samsone356m_angular_plot_smoke';folder.mkdir(parents=True,exist_ok=True)
    identity=storage.seal(dict(protocol=config.protocol('reasonaqa'),fixture='SYNTHETIC_VISUAL_QA'))
    storage.write_json(folder/'run_config.json',identity)
    n=24;rng=np.random.default_rng(1234);states=[];rows=[];records=[]
    for i in range(n):
        steps=np.r_[np.linspace(.32,.07,9),np.linspace(.065,.035,14),np.linspace(.045,.25,9)]
        steps*=rng.uniform(.9,1.1,size=32);theta=np.r_[0,np.cumsum(steps)*np.pi]
        s=rng.normal(0,.005,(33,960));s[:,0]=np.cos(theta);s[:,1]=np.sin(theta)
        states.append(s.astype(np.float32))
        g=('audiocaps_mcq','clotho_mcq','clotho_aqa_yesno')[i%3];gold=i%2;d=dict(logprobs=[-1.,-2.],probabilities=[math.exp(-1),math.exp(-2)],predicted_index=0,correct=gold==0,gold_probability=math.exp(-1 if gold==0 else -2))
        record=dict(index=i,key=f'SYNTHETIC:{i}',group=g,category=g,gold_index=gold,choice_valid_mask=[True,True],record_sha256=f'fixture{i}')
        records.append(record);rows.append(storage.seal(dict(index=i,key=record['key'],record_sha256=record['record_sha256'],run_sha256=identity['sha256'],decision=d)))
    results.npz_write(folder/'last_token_states.npz',states=np.stack(states))
    storage.write_json(folder/'row_map.json',records);storage.write_jsonl(folder/'decisions.jsonl',rows)
    complete=storage.seal(dict(status='RAW_COMPLETE',run_sha256=identity['sha256'],task='reasonaqa',n=n,
        files={name:common.file_sha(folder/name) for name in ('row_map.json','decisions.jsonl','last_token_states.npz')}))
    storage.write_json(folder/'raw_complete.json',complete)
    # Only cohort-size admission is patched for this explicitly small visual fixture.
    with patch.object(config,'rows',return_value=n):report=results.analyze(folder,folder/'analysis',2000,1234)
    assert report['plots']['status']=='PASS',report
    assert len(report['plots']['files'])==16
    from PIL import Image, ImageOps, ImageDraw
    files=sorted((folder/'analysis/plots').glob('*.png'))
    canvas=Image.new('RGB',(1600,1100),'#eef1f4');draw=ImageDraw.Draw(canvas)
    for i,path in enumerate(files):
        with Image.open(path) as image:
            image=ImageOps.contain(image,(790,240));x=(i%2)*800+(800-image.width)//2;y=(i//2)*275+25
            canvas.paste(image,(x,y));draw.text(((i%2)*800+10,(i//2)*275+5),path.stem,fill='#17344d')
    canvas.save(folder/'contact_sheet.png')
    summary=dict(status='PASS_SYNTHETIC_VISUAL_QA',bootstrap_repeats=2000,plots=report['plots'],contact_sheet=str(folder/'contact_sheet.png'))
    (ROOT/'audit_reports/samsone356m_angular_plot_validation.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=summary['status'],contact_sheet=summary['contact_sheet'])))


if __name__=='__main__':main()
