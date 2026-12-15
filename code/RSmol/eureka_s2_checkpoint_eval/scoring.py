"""CPU-only leading-option accuracy plus official raw or ADQA-v3 text score."""
from collections import Counter
import csv
import importlib.util
from eureka_audio import common
from . import registry

_SPEC=importlib.util.spec_from_file_location('_eureka_leading_option',common.ROOT/'scripts/rescore_eureka_first_option.py')
_LETTER=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(_LETTER)
LETTER_POLICY='normalized_leading_first_option_letter_equivalent_gold_slots_unmapped_wrong_v3'


def first_letters(catalog,rows):
    details=[];reasons=Counter();unmapped=[]
    for sample,row in zip(catalog,rows):
        choices=sample['choices'];answer=sample['answer']
        variants=[_LETTER.choice_variants(c,i) for i,c in enumerate(choices)]
        target=_LETTER.normalize(answer).strip('\"\'“”‘’ ')
        gold=[i for i,v in enumerate(variants) if target and target in v]
        if not gold:
            index,_=_LETTER.gold_option(answer,choices)
            gold=[] if index is None else [index]
        label,_=_LETTER.first_option(row['generation']['generated_text'])
        pred=None if label is None else ord(label)-97
        if not gold:
            reason='unmapped_gold'
            unmapped.append(dict(id=sample['id'],row_index=sample['row_index'],answer=answer,choices=choices))
        elif pred is None:reason='unparseable_prediction'
        elif not 0<=pred<len(choices):reason='out_of_range_prediction'
        elif not variants[pred]:reason='empty_slot_prediction'
        else:reason='correct' if pred in gold else 'incorrect_option'
        reasons[reason]+=1
        details.append(dict(id=sample['id'],row_index=sample['row_index'],predicted_letter=label,
            gold_letters=[chr(97+i) for i in gold],correct=reason=='correct',reason=reason))
    correct=reasons['correct'];total=len(catalog)
    return dict(status='PASS',metric='first_option_letter_accuracy',policy=LETTER_POLICY,total=total,
        correct=correct,accuracy_percent=100*correct/total,predicted_text_comparison=False,
        denominator='all_original_rows_including_empty_invalid_replies_and_unmapped_gold',
        unmapped_gold=len(unmapped),unmapped_gold_records=unmapped,reason_counts=dict(reasons)),details


def adqa_text(directory,catalog,rows):
    from samsone356m_adqa_eval import scoring as old,data as old_data
    predictions=[];reasons=Counter();methods=Counter();correct=0
    for sample,row in zip(catalog,rows):
        parsed=old.parse(row['generation']['generated_text'],sample['choices'])
        good=parsed['status']=='RESOLVED' and old_data.normalized(parsed['answer'])==old_data.normalized(sample['answer'])
        correct+=good;reasons[parsed['reason'] or 'resolved']+=1;methods[parsed['method'] or 'invalid']+=1
        predictions.append(dict(id=sample['id'],generated_text=row['generation']['generated_text'],parsed=parsed,correct=good))
    common.write_json(directory/'predictions.json',predictions)
    with (directory/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['question','answer']);writer.writeheader()
        writer.writerows(dict(question=r['id'],answer=r['parsed']['answer'] or '') for r in predictions)
    invalid=sum(n for k,n in reasons.items() if k!='resolved')
    return dict(status='PASS',metric='top1_accuracy',correct=correct,total=len(catalog),
        accuracy_percent=100*correct/len(catalog),invalid=invalid,empty=reasons['empty'],
        parse_reasons=dict(reasons),parse_methods=dict(methods),policy=old.POLICY,
        official_script=False,csv_submission_ready=invalid==0)


def run(a,records,catalog,rows):
    count=registry.ROWS[a.benchmark]
    if len(catalog)!=count or len(rows)!=count or len({r['sample']['id'] for r in rows})!=count:
        raise ValueError('complete coverage required for every scoring denominator')
    letter,details=first_letters(catalog,rows)
    common.write_json(a.output_dir/'first_option_report.json',letter)
    common.write_json(a.output_dir/'first_option_predictions.json',details)
    if a.benchmark=='adqa':text=adqa_text(a.output_dir,catalog,rows)
    else:
        from samsone_eval.scoring import run as official
        text=official(a,records,rows)
    common.write_json(a.output_dir/'scoring_report.json',text)
    return dict(status='PASS' if text['status']=='PASS' else 'FAILED',first_option=letter,text_score=text)
