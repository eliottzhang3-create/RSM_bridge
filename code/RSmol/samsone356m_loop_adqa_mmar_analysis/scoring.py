"""Unchanged ADQA v3 and actual official MMAR matcher, with all-row denominators."""
import runpy
from samsone356m_adqa_eval import scoring as adqa
from samsone356m_adqa_eval.data import normalized


def matcher(a):
    if a.dataset=='adqa':
        def score(row,text):
            parsed=adqa.parse(text,row['choices'])
            correct=parsed['status']=='RESOLVED' and normalized(parsed['answer'])==normalized(row['answer'])
            return dict(correct=bool(correct),parsed=parsed,policy=adqa.VERSION)
        return score
    module=runpy.run_path(str(a.evaluation_script),run_name='_loop_analysis_official_mmar')
    match=module['string_match']
    def score(row,text):
        return dict(correct=bool(match(row['answer'],text,row['choices'])),parsed=None,policy='official_MMAR_string_match')
    return score


def complete(a,catalog,rows):
    if a.dataset=='adqa':
        report=adqa.run(a.output_dir,catalog,rows)
    else:
        from samsone_eval.scoring import run
        report=run(a,[s['official_record'] for s in catalog],rows)
        correct=sum(r['native_score']['correct'] for r in rows)
        expected=100*correct/len(rows)
        # The original CLI prints two decimals; compare its exact display format.
        if report['total_accuracy_percent']!=float(f'{expected:.2f}'):
            raise ValueError('per-question official match sum differs from official CLI')
    if report['status']!='PASS':raise ValueError('complete native scoring failed')
    if a.dataset=='adqa' and report['correct']!=sum(r['native_score']['correct'] for r in rows):
        raise ValueError('ADQA per-question score differs from existing v3')
    return report
