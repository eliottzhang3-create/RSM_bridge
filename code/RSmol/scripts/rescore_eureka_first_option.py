#!/usr/bin/env python3
"""CPU/stdlib-only first-option accuracy from existing Eureka JSONL replies.

This is a custom letter metric, not the official answer-text scorer. Read only
raw_generations.jsonl; never import Torch, load weights/audio, or regenerate.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import unicodedata

DEFAULT_ROOT = Path('/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1')
POLICY = 'normalized_leading_first_option_letter_v1'
HEADING = re.compile(r'^(?:(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\b\s*(?:is\b|[:=])?'
                     r'|(?:正确)?(?:答案|选项)\s*(?:是|为|[:=])?)\s*[:=：-]*\s*')
BRACKET = re.compile(r'^[([{]\s*([a-z])\s*[)\]}]')
BARE = re.compile(r'^([a-z])(?=$|[^\w])')
CHOICE_PREFIX = re.compile(r'^(?:\(\s*([a-z])\s*\)|\[\s*([a-z])\s*\]|([a-z])[).:])\s*')

def normalize(text):
    if not isinstance(text,str): raise ValueError('answer/reply must be a string')
    text=unicodedata.normalize('NFKC',text).casefold()
    text=re.sub(r'[`*_]','',text)  # Markdown wrappers around the option label.
    return ' '.join(text.split()).strip('\ufeff\u200b\u200c\u200d ')

def first_option(text):
    """Read a standalone leading label, allowing common answer headings.

    Never search explanation text for later letters. If multiple labels follow,
    the first one is final, including an out-of-range/empty-slot first label.
    """
    value=normalize(text).lstrip(' \ufeff\u200b#>\"\'“”‘’')
    if re.match(r'^[-+]\s+',value): value=re.sub(r'^[-+]\s+','',value,count=1)
    for _ in range(3):
        heading=HEADING.match(value)
        if heading is None: break
        value=value[heading.end():].lstrip(' \"\'“”‘’')
    match=BRACKET.match(value) or BARE.match(value)
    if match is None: return None,''
    return match[1],value[match.end():].lstrip(' \t).]}:;,、-\"\'“”‘’')

def choice_variants(choice,index):
    if choice is None: return set()
    value=normalize(choice).strip('\"\'“”‘’ ')
    if not value: return set()
    values={value};prefix=CHOICE_PREFIX.match(value)
    if prefix is not None and next(g for g in prefix.groups() if g is not None)==chr(97+index):
        body=value[prefix.end():].strip('\"\'“”‘’ ')
        if body: values.add(body)
    return values

def gold_option(answer,choices):
    """Map the stored GT onto its original slot; never inspect reply text."""
    variants=[choice_variants(c,i) for i,c in enumerate(choices)]
    value=normalize(answer).strip('\"\'“”‘’ ')
    matches=[i for i,options in enumerate(variants) if value and value in options]
    if len(matches)==1: return matches[0],'unique_normalized_answer_text'
    if len(matches)>1: return None,'ambiguous_gold_text'
    label,remainder=first_option(answer)
    if label is not None:
        index=ord(label)-97
        if index<len(choices) and variants[index]:
            if not remainder: return index,'explicit_gold_letter'
            if normalize(remainder).strip('\"\'“”‘’ ') in variants[index]:
                return index,'explicit_gold_letter_and_matching_text'
    return None,'unmapped_gold'

def score_file(path,benchmark,expected_rows=1000):
    rows=[];seen=set();reasons=Counter();gold_reasons=Counter()
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number,line in enumerate(stream,1):
            try: item=json.loads(line)
            except (ValueError,UnicodeError) as exc: raise ValueError(f'invalid JSON at {path}:{number}') from exc
            sample=item['sample'];index=item['row_index'];identifier=str(sample['id'])
            if (type(index) is not int or index!=len(rows) or sample['row_index']!=index
                    or not identifier or identifier in seen):
                raise ValueError(f'duplicate ID or noncontiguous source row at {path}:{number}')
            choices=sample['choices'];answer=sample['answer'];text=item['generation']['generated_text']
            if (not isinstance(choices,list) or not 2<=len(choices)<=26
                    or any(c is not None and not isinstance(c,str) for c in choices)):
                raise ValueError(f'invalid original option slots at {path}:{number}')
            gold,gold_reason=gold_option(answer,choices)
            label,_=first_option(text);pred=None if label is None else ord(label)-97
            if pred is None: reason='unparseable_prediction'
            elif pred>=len(choices): reason='out_of_range_prediction'
            elif not choice_variants(choices[pred],pred): reason='empty_slot_prediction'
            elif gold is None: reason='unmapped_gold'
            else: reason='correct' if pred==gold else 'incorrect_option'
            correct=reason=='correct';reasons[reason]+=1;gold_reasons[gold_reason]+=1;seen.add(identifier)
            rows.append(dict(row_index=index,id=identifier,predicted_letter=label,
                gold_letter=None if gold is None else chr(97+gold),correct=correct,reason=reason,
                gold_mapping=gold_reason,normalized_reply=normalize(text),generated_text=text,
                answer=answer,choices=choices))
    if len(rows)!=expected_rows: raise ValueError(f'{benchmark}: expected {expected_rows} rows, found {len(rows)}')
    correct=sum(r['correct'] for r in rows)
    report=dict(status='PASS',metric='custom_first_option_accuracy_not_official_text_score',policy=POLICY,
        benchmark=benchmark,total=len(rows),correct=correct,accuracy_percent=100*correct/len(rows),
        unparseable_predictions=reasons['unparseable_prediction'],out_of_range_predictions=reasons['out_of_range_prediction'],
        empty_slot_predictions=reasons['empty_slot_prediction'],unmapped_gold=sum(r['gold_letter'] is None for r in rows),
        reason_counts=dict(reasons),gold_mapping_counts=dict(gold_reasons),source=str(Path(path).resolve()),
        denominator='all_saved_expected_rows_including_unparseable_empty_and_unmapped',
        predicted_text_comparison=False,model_inference=False)
    return report,rows

def write(path,value,jsonl=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with temporary.open('w',encoding='utf-8',newline='\n') as stream:
        if jsonl:
            for row in value: stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        else: stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--benchmark',choices=('all','mmau','mmar'),default='all')
    parser.add_argument('--output-dir',type=Path,help='Default: ROOT/first_option_scores_v1')
    parser.add_argument('--expected-rows',type=int,default=1000)
    args=parser.parse_args(argv)
    if args.expected_rows<1: parser.error('expected-rows must be positive')
    output=(args.output_dir or args.root/'first_option_scores_v1').expanduser().resolve()
    reports={};details={}
    for task in ('mmau','mmar') if args.benchmark=='all' else (args.benchmark,):
        source=args.root/task/'raw_generations.jsonl'
        reports[task],details[task]=score_file(source,task,args.expected_rows)
    # Read/validate every requested source before publishing any score file.
    for task,report in reports.items():
        report['details_path']=str(output/f'{task}_first_option_details.jsonl')
        report['report_path']=str(output/f'{task}_first_option_report.json')
        write(report['details_path'],details[task],jsonl=True)
        write(report['report_path'],report)
        print(f"{task}: {report['correct']}/{report['total']} = {report['accuracy_percent']:.2f}% "
              f"| unparseable={report['unparseable_predictions']} "
              f"| invalid_slot={report['out_of_range_predictions']+report['empty_slot_predictions']} "
              f"| unmapped_gold={report['unmapped_gold']}")
    summary=output/'first_option_summary.json'
    write(summary,dict(status='PASS',metric='custom_first_option_accuracy_not_official_text_score',
        policy=POLICY,benchmarks=reports))
    print(f'Results: {summary}')
    return 0

if __name__=='__main__': raise SystemExit(main())
