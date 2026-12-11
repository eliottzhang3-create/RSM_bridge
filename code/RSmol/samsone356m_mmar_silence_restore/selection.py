"""Only normal-T3 correct AND matched-silence-T3 wrong; never filter by probability gap."""
from collections import Counter
from samsone_stage1 import common


def eligible(exits):return bool(exits['normal_T3']['correct'] and not exits['silent_T3']['correct'])


def cohort(records,rows,binding_sha):
    if len(records)!=len(rows):raise ValueError('screening coverage differs')
    selected=[dict(row_index=r['row_index'],id=r['id'],selected_index=row['selected_index'],group=r['group'])
        for r,row in zip(records,rows) if row['eligible']]
    body=dict(schema='mmar_audio_restore_selection_v1',experiment_sha256=binding_sha,
        rule='normal_T3_correct_and_silent_T3_wrong_only',probability_gap_filter=False,cap=None,
        screened=len(rows),selected=len(selected),status='SELECTED' if selected else 'NO_ELIGIBLE_QUESTIONS',records=selected,
        groups=dict(Counter(r['group'] for r in selected)),screening_sha256=common.sha([
            dict(row_index=r['row_index'],id=r['id'],eligible=r['eligible'],row_sha256=r['sha256']) for r in rows]))
    return dict(body,sha256=common.sha(body))
