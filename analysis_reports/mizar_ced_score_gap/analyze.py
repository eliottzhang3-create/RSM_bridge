"""Join official generations to full-exit letter logits and replay exact scorers."""
import ast
from collections import Counter,defaultdict
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from mizar_ced_loop_exit_analysis import storage,scoring

SOURCE=Path(r'C:\Xlance\assets\InnerAnalysis\MizarAnaysis')
DIAG=SOURCE/'mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1'
SCORERS={'mmau':Path(r'C:\Xlance\assets\MMAU-main\MMAU-main\evaluation.py'),
         'mmar':Path(r'C:\Xlance\assets\MMAR\code\evaluation.py')}


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tokens(text):return set(re.findall(r'\b\w+\b',text.lower()))


def scorer(path):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='string_match')
    scope={'re':re}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope['string_match']


def interval(values):
    values=np.asarray(values,float);rng=np.random.default_rng(1234);means=[]
    for start in range(0,5000,100):
        means.extend(values[rng.integers(0,len(values),(100,len(values)))].mean(axis=1))
    lo,hi=np.quantile(means,[.025,.975]);return {'n':len(values),'mean':float(values.mean()),'lo':float(lo),'hi':float(hi)}


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def main():
    HERE.mkdir(exist_ok=True,parents=True)
    rows=[];configs={};audit={};inputs={}
    for target in ('base','mesh'):
        diag_config=load(DIAG/target/'run_config.json')
        diag_report=load(DIAG/target/'analysis_report.json')
        assert diag_report['status']=='PASS' and diag_report['questions']==2000
        diag={}
        with (DIAG/target/'questions.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r=storage.validate_record(json.loads(line));diag[r['key']]=r
        assert len(diag)==2000
        for benchmark,folder in [('mmau','mmau_test_mini_step17313'),('mmar','mmar_step17313')]:
            directory=SOURCE/target/folder
            cfg=load(directory/'run_config.json');rep=load(directory/'evaluation_report.json')
            configs[target+'/'+benchmark]={'official':cfg,'diagnostic':diag_config}
            assert rep['status']=='PASS' and rep['records']['generated']==1000
            assert cfg['checkpoint_sha256']==diag_config['checkpoint']['sha256']
            assert cfg['runtime_config_sha256']==diag_config['runtime_config']['sha256']
            assert cfg['evaluation_sha256']==sha(SCORERS[benchmark])
            matcher=scorer(SCORERS[benchmark])
            prediction=load(next(directory.glob('predictions_*.json')))
            raw=[json.loads(line) for line in (directory/'raw_generations.jsonl').open(encoding='utf-8')]
            assert len(raw)==len(prediction)==1000 and len({r['id'] for r in raw})==1000
            pred={p['id']:p for p in prediction}
            key=cfg['prediction_key'];summary=Counter()
            for original in raw:
                d=diag[benchmark+':'+original['id']];p=pred[original['id']]
                assert original['status']=='generated'
                assert p[key]==original['generated_text_raw']==original['generated_text']
                assert original['official_record']==d['original_record']
                assert all(p[k]==v for k,v in original['official_record'].items())
                assert original['prompt']==d['prompt']
                assert original['generation_contract']==cfg['generation']
                item=d['readouts']['base_full' if target=='base' else 'mesh_t2']
                expected=scoring.selected(d,item['option_logits'],item['vocabulary_logsumexp'],item['vocabulary_entropy'],item['vocabulary_argmax_id'])
                assert item['correct']==expected['correct'] and item['prediction_index']==expected['prediction_index']
                ids=original['generated_token_ids'];text=original['generated_text_raw']
                first=ids[0] if ids else None
                label_match=re.match(r'^([a-z])\)',text)
                label=ord(label_match[1])-97 if label_match else None
                gold=d['gold_index'];body=re.sub(r'^[a-z]\)\s*','',text,count=1)
                cleanbody=body.replace('<|endoftext|>','').strip()
                valid=lambda index:index is not None and 0<=index<len(d['choices']) and d['choice_valid_mask'][index]
                exact_body=[i for i,ch in enumerate(d['choices']) if ch.strip() and ch.strip().lower()==cleanbody.lower()]
                answer_t=tokens(d['answer']);pred_t=tokens(text);inc=set()
                for ch in d['choices']:
                    if tokens(ch)!=answer_t:inc.update(tokens(ch)-answer_t)
                chosen=item['prediction_index']
                canonical_diag=matcher(d['answer'],d['choices'][chosen],d['choices'])
                canonical_label=matcher(d['answer'],d['choices'][label],d['choices']) if valid(label) else False
                official=bool(matcher(d['answer'],text,d['choices']))
                first_valid=first in [tid for i,tid in enumerate(d['candidate_token_ids']) if d['choice_valid_mask'][i]]
                first_index=d['candidate_token_ids'].index(first) if first in d['candidate_token_ids'] else None
                # A telescoping comparison, not a causal decomposition of hidden computation.
                row={'key':d['key'],'target':target,'benchmark':benchmark,'question':d['question'],
                    'choices':d['choices'],'answer':d['answer'],'gold_index':gold,
                    'task':d['task'],'group':d['group'],'sub_category':d['sub_category'],
                    'diagnostic_correct':bool(item['correct']),'diag_choice':chosen,
                    'diag_full_vocab_argmax_id':item['vocabulary_argmax_id'],
                    'generated_first_id':first,'first_token_matches_diag_full_argmax':first==item['vocabulary_argmax_id'],
                    'generated_first_valid_option_letter':first_valid,
                    'generation_label':label,'generated_label_correct':valid(label) and label==gold,
                    'official_correct':official,'strip_prefix_official_correct':bool(matcher(d['answer'],body,d['choices'])),
                    'clean_body_official_correct':bool(matcher(d['answer'],cleanbody,d['choices'])),
                    'canonical_diag_official_correct':bool(canonical_diag),'canonical_label_official_correct':bool(canonical_label),
                    'first_id_is_gold':gold is not None and first==d['candidate_token_ids'][gold],
                    'label_matches_first_id':label==first_index if label is not None else None,
                    'label_matches_diagnostic_choice':label==chosen if label is not None else False,
                    'body_exact_indices':exact_body,'body_exact_matches_label':label in exact_body if label is not None else False,
                    'body_exact_gold':gold in exact_body if gold is not None else False,
                    'missing_gold_words':sorted(answer_t-pred_t),'forbidden_words_present':sorted(inc&pred_t),
                    'label_is_forbidden_word':label_match is not None and label_match[1] in inc,
                    'stop_reason':original['stop_reason'],'generated_count':len(ids),
                    'letter_mass':item['letter_mass'],'gold_margin':item['gold_margin'],
                    'generated_text':text,'diag_choice_text':d['choices'][chosen],
                    'generation_label_choice_text':d['choices'][label] if valid(label) else None}
                rows.append(row)
                summary['official']+=official;summary['diagnostic']+=bool(item['correct'])
            assert summary['official']==round(rep['official_evaluation']['total_accuracy_percent']*10),summary
            audit[target+'/'+benchmark]={'status':'PASS_LOCAL_REPLAY','official_correct':summary['official'],
                'reported_accuracy_percent':rep['official_evaluation']['total_accuracy_percent'],'n':1000,
                'checkpoint_sha256_equal':True,'runtime_sha256_equal':True,'scorer_sha256_equal':True,
                'original_records_prompt_equal':1000,'official_gpu':rep['model_audit']['gpu'],
                'diagnostic_gpu':diag_config['environment']['gpu'],
                'old_official_waveform_or_prefix_sha_available':False}
            for path in directory.iterdir():
                if path.is_file():inputs[str(path)]={'bytes':path.stat().st_size,'sha256':sha(path)}
        for filename in ('questions.jsonl','run_config.json','analysis_report.json'):
            path=DIAG/target/filename;inputs[str(path)]={'bytes':path.stat().st_size,'sha256':sha(path)}
    summaries=[];differences=[];decompositions=[];categories=[]
    stages=['diagnostic_correct','generated_label_correct','official_correct']
    for cohort in ('all','mmau','mmar'):
        for target in ('base','mesh'):
            subset=[r for r in rows if r['target']==target and (cohort=='all' or r['benchmark']==cohort)]
            summary={'cohort':cohort,'target':target,'n':len(subset)}
            for metric in stages+['strip_prefix_official_correct','clean_body_official_correct',
                'canonical_diag_official_correct','canonical_label_official_correct','first_id_is_gold']:
                summary[metric]=sum(bool(r[metric]) for r in subset)
            summary['diag_correct_official_wrong']=sum(r['diagnostic_correct'] and not r['official_correct'] for r in subset)
            summary['diag_wrong_official_correct']=sum(not r['diagnostic_correct'] and r['official_correct'] for r in subset)
            summary['first_full_vocab_mismatch']=sum(not r['first_token_matches_diag_full_argmax'] for r in subset)
            summary['first_non_option_letter']=sum(not r['generated_first_valid_option_letter'] for r in subset)
            summary['label_missing']=sum(r['generation_label'] is None for r in subset)
            summary['label_body_disagreement']=sum(r['generation_label'] is not None and not r['body_exact_matches_label'] for r in subset)
            summary['stop_max_new']=sum(r['stop_reason']=='max_new_tokens' for r in subset)
            summaries.append(summary)
            for x,y,label in [('diagnostic_correct','generated_label_correct','A constrained_argmax_to_generated_label'),
                ('generated_label_correct','canonical_label_official_correct','B slot_GT_to_official_semantics_on_canonical_choice'),
                ('canonical_label_official_correct','strip_prefix_official_correct','C canonical_choice_to_actual_generated_body'),
                ('strip_prefix_official_correct','official_correct','D restore_label_prefix_in_official_scoring')]:
                delta=[int(r[y])-int(r[x]) for r in subset]
                decompositions.append({'cohort':cohort,'target':target,'stage':label,
                    'before_correct':summary.get(x,sum(r[x] for r in subset)),
                    'after_correct':summary.get(y,sum(r[y] for r in subset)),
                    'lost':sum(r[x] and not r[y] for r in subset),'gained':sum(not r[x] and r[y] for r in subset),**interval(delta)})
            for diag,official,label in [(True,False,'diag_correct_official_wrong'),(False,True,'diag_wrong_official_correct')]:
                for r in subset:
                    if r['diagnostic_correct']!=diag or r['official_correct']!=official:continue
                    if not r['generated_label_correct'] and diag:
                        reason='A_first_token_changed_from_diag_full_argmax' if not r['first_token_matches_diag_full_argmax'] else 'A_full_vocab_winner_not_candidate_letter'
                    elif not r['strip_prefix_official_correct'] and r['canonical_label_official_correct']:
                        reason='C_generated_body_changed_or_incomplete'
                    elif not r['official_correct'] and r['strip_prefix_official_correct']:
                        reason='D_label_prefix_word_contaminates_scorer'
                    elif r['gold_index'] is None:reason='B_unmapped_GT_official_text_can_match'
                    elif not diag and r['canonical_diag_official_correct']:reason='B_official_accepts_diagnostic_wrong_slot_text'
                    elif r['official_correct'] and not r['generated_label_correct']:reason='C_body_scores_correct_despite_wrong_or_missing_label'
                    elif r['generated_label_correct'] and not diag:reason='A_generation_label_changed_to_correct'
                    else:reason='B_official_text_semantics_differs_from_slot_GT'
                    categories.append({'cohort':cohort,'target':target,'type':label,'reason':reason,'key':r['key']})
        by_target={t:{r['key']:r for r in rows if r['target']==t and (cohort=='all' or r['benchmark']==cohort)} for t in ('base','mesh')}
        assert by_target['base'].keys()==by_target['mesh'].keys()
        for metric in ['diagnostic_correct','generated_label_correct','official_correct','strip_prefix_official_correct']:
            delta=[int(by_target['mesh'][key][metric])-int(by_target['base'][key][metric]) for key in by_target['base']]
            differences.append({'cohort':cohort,'metric':metric,'comparison':'mesh_minus_nonloop_base',**interval(delta)})
    out={'audit':audit,'summary':summaries,'paired_model_differences':differences,'decomposition':decompositions,
         'category_counts':[dict(zip(('cohort','target','type','reason'),key))|{'count':n} for key,n in Counter(tuple(r[k] for k in ('cohort','target','type','reason')) for r in categories).items()],
         'inputs':inputs,'bootstrap':{'replicates':5000,'seed':1234,'paired_question':True},
         'scope':'saved_generations_and_diagnostic_logits_cross_run_not_new_inference'}
    breakdown=[]
    for benchmark in ('mmau','mmar'):
        for target in ('base','mesh'):
            selected=[r for r in rows if r['target']==target and r['benchmark']==benchmark]
            groups={('option_count',str(len(r['choices']))) for r in selected}
            groups|={(('task' if benchmark=='mmau' else 'group'),r['task'] if benchmark=='mmau' else r['group']) for r in selected}
            for typ,label in sorted(groups):
                subset=[r for r in selected if (str(len(r['choices'])) if typ=='option_count' else r[typ])==label]
                breakdown.append({'benchmark':benchmark,'target':target,'type':typ,'label':label,'n':len(subset),
                    **{k:sum(bool(r[k]) for r in subset) for k in stages},
                    'first_non_option_letter':sum(not r['generated_first_valid_option_letter'] for r in subset)})
    out['breakdown']=breakdown
    (HERE/'analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    (HERE/'joined_questions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
    save_csv(HERE/'summary.csv',summaries);save_csv(HERE/'decomposition.csv',decompositions)
    save_csv(HERE/'paired_differences.csv',differences);save_csv(HERE/'gap_categories.csv',out['category_counts'])
    save_csv(HERE/'breakdown.csv',breakdown)
    print(json.dumps({k:out[k] for k in ('summary','category_counts','paired_model_differences')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
