"""Read six completed evaluation reports into one CPU-only comparison table."""
import argparse
import csv
import json
from pathlib import Path
from eureka_audio import common
from . import arguments,registry


def collect(root=None):
    rows=[];bindings={}
    for model in registry.MODELS:
        for task in registry.ROWS:
            folder=registry.output(model,task,root)
            report=json.loads((folder/'evaluation_report.json').read_text(encoding='utf-8'))
            config=json.loads((folder/'run_config.json').read_text(encoding='utf-8'))
            if (report.get('status')!='PASS' or report.get('rows_completed')!=registry.ROWS[task]
                    or report.get('model')!=model or report.get('benchmark')!=task
                    or config.get('protocol')!=arguments.protocol()):
                raise ValueError('six complete, matching evaluation protocols are required')
            compare={k:config['bindings'][k] for k in ('catalog','prompt','assets')}
            compare['first_option_policy']=report['scoring']['first_option'].get('policy')
            if task in bindings and bindings[task]!=compare:raise ValueError('two-model cohort/prompt/scorer differs: '+task)
            bindings[task]=compare
            score=report['scoring'];text=score['text_score']
            rows.append(dict(model=model,benchmark=task,step=8526,total=registry.ROWS[task],
                first_option_accuracy_percent=score['first_option']['accuracy_percent'],
                text_accuracy_percent=text.get('accuracy_percent',text.get('total_accuracy_percent')),
                text_scorer='ADQA_local_v3' if task=='adqa' else 'official_raw_text',
                empty_answers=report['empty_answers'],length_stops=report['length_stops'],output_dir=str(folder)))
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path)
    a=p.parse_args(argv);rows=collect(a.output_root)
    root=a.output_root or common.REMOTE/'outputs/RSmol'/registry.NAMESPACE
    common.write_json(root/'comparison_summary.json',dict(status='PASS',results=rows))
    with (root/'comparison_summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for r in rows:print(f"{r['model']:8s} {r['benchmark']:4s} letter={r['first_option_accuracy_percent']:.2f}% text={r['text_accuracy_percent']:.2f}% N={r['total']}")
    return 0


if __name__=='__main__':raise SystemExit(main())
