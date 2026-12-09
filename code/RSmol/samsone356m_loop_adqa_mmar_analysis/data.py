"""All rows retained, gold sets, native BPE provenance; no audio content scans."""
from collections import Counter
import json
from pathlib import Path
import re
from samsone_stage1 import common
from samsone356m_adqa_eval import data as adqa
from samsone356m_adqa_eval.scoring import native_choice_alias
from . import config


def groups(choices):
    result = {}
    for j,c in enumerate(choices):
        text = adqa.normalized(c)
        key = text if text else '__invalid_empty_slot_'+str(j)
        result.setdefault(key, []).append(j)
    return list(result.values())


def prepare(a):
    from samsone_stage1.dataset import helpers
    mmau, mmar = helpers()
    before = common.file_sha(a.metadata_json)
    if a.dataset == 'adqa':
        records, _ = adqa.load(a)
        official = None
    else:
        records = mmar.load_mmar_records(a.metadata_json)
        official = mmar.audit_mmar_artifacts(a.metadata_json, a.audio_root, a.evaluation_script, records)
        if official['status'] != 'PASS':
            raise ValueError('MMAR official artifact audit failed: '+repr(official))
    if len(records) != config.ROWS[a.dataset]:
        raise ValueError('complete cohort required')
    catalog, errors, seen = [], [], set()
    for i,row in enumerate(records):
        try:
            json.dumps(row, allow_nan=False)
            key = str(row['id'])
            question = row['question_text'] if a.dataset == 'adqa' else row['question']
            choices = row['multi_choice'] if a.dataset == 'adqa' else row['choices']
            answer = row['answer']
            if key in seen or not key or not isinstance(question,str) or not question.strip():
                raise ValueError('duplicate ID or invalid question')
            seen.add(key)
            if (not isinstance(choices,list) or not 2 <= len(choices) <= (5 if a.dataset=='adqa' else 6)
                    or any(not isinstance(c,str) for c in choices) or sum(bool(c.strip()) for c in choices)<2
                    or not isinstance(answer,str) or not answer.strip()):
                raise ValueError('invalid original slots/answer')
            if a.dataset == 'adqa':
                # v3 aliases may join equivalent duplicate slots, never distinct originals.
                alias = {}
                for c in choices:
                    alias.setdefault(native_choice_alias(c), set()).add(adqa.normalized(c))
                if any(k and len(v)>1 for k,v in alias.items()):
                    raise ValueError('ambiguous native candidate aliases')
                path = adqa.audio_path(a, row)
            else:
                path = mmar.resolve_mmar_audio_path(a.audio_root, row['audio_path']).resolve()
            root = a.audio_root.resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size <= 0:
                raise ValueError('audio missing/empty/outside configured root')
            gold = [j for j,c in enumerate(choices) if c.strip() and adqa.normalized(c)==adqa.normalized(answer)]
            if a.dataset == 'adqa' and not gold:
                raise ValueError('ADQA gold not in choices')
            catalog.append(dict(id=key, row_index=i, dataset=a.dataset, question=question, choices=list(choices),
                answer=answer, official_record=row, audio_relative=path.relative_to(root).as_posix(),
                prompt=mmau.build_fixed_order_prompt(question,choices), gold_slots=gold,
                gold_unavailable_reason=None if gold else 'no_normalized_exact_candidate_text',
                semantic_groups=groups(choices), nonempty_slots=[j for j,c in enumerate(choices) if c.strip()],
                category=row.get('category'), modality=row.get('modality'), source=row.get('source')))
        except Exception as exc:
            errors.append(dict(line=i+1,id=row.get('id'),error=str(exc)))
    if errors:
        raise adqa.AdmissionError('analysis_catalog',errors)
    if common.file_sha(a.metadata_json) != before:
        raise ValueError('metadata changed while preparing')
    assets = dict(metadata_sha256=before, scorer_sha256=common.file_sha(a.evaluation_script)
                  if a.dataset=='mmar' else common.sha(__import__('samsone356m_adqa_eval.scoring',fromlist=['POLICY']).POLICY),
                  dataset_root=config.canonical(a.dataset_dir), audio_root=config.canonical(a.audio_root))
    audit = dict(status='PASS', rows=len(catalog), catalog_sha256=common.sha(catalog), assets=assets,
        assets_sha256=common.sha(assets), audio_identity='relative path; no audio content hash', official=official,
        slots=dict(Counter(str(len(r['choices'])) for r in catalog)), gold_available=sum(bool(r['gold_slots']) for r in catalog),
        empty_slot_rows=sum(len(r['nonempty_slots'])!=len(r['choices']) for r in catalog),
        duplicate_rows=sum(len(r['semantic_groups'])!=len(r['choices']) for r in catalog))
    return catalog, audit


def audio_path(a, row):
    root = a.audio_root.resolve()
    path = (root/row['audio_relative']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size <= 0:
        raise ValueError('audio missing/empty/outside configured root at inference: '+row['id'])
    return path


def normalize_provenance(text, labels):
    chars, out = [], []
    for c,label in zip(text,labels):
        for lower in c.lower():
            if ord(lower)<128:
                chars.append(lower); out.append(label)
    text = ''.join(chars)
    for pattern,replacement in ((r'\s{4,}',' '),(r'-{3,}','-'),(r'#{3,}','#')):
        chunks, region, offset = [], [], 0
        for m in re.finditer(pattern,text):
            chunks.append(text[offset:m.start()]); region.extend(out[offset:m.start()])
            touched = set(out[m.start():m.end()])
            chunks.append(replacement); region.extend([next(iter(touched)) if len(touched)==1 else 'mixed']*len(replacement))
            offset=m.end()
        chunks.append(text[offset:]); region.extend(out[offset:]); text,out=''.join(chunks),region
    return text,out


def describe_prompt(row, protocol, tokenizer, mapping, native_normalize):
    parts, labels = [], []
    def add(text,label):
        parts.append(text); labels.extend([label]*len(text))
    add(row['question'].strip(),'question')
    for j,c in enumerate(row['choices']):
        add(' ','separator'); add(chr(97+j)+')','option_'+str(j)+'_label')
        add(' ','separator'); add(c.strip(),'option_'+str(j)+'_body')
    text=''.join(parts).strip(); labels=labels[:len(text)]
    if text != row['prompt']:
        raise ValueError('native prompt builder mismatch')
    prompt=text
    if protocol=='letter':
        prompt+=' '+config.INSTRUCTION; labels+=['separator']+['instruction']*len(config.INSTRUCTION)
    elif protocol!='native':
        raise ValueError('unknown prompt protocol')
    normalized,provenance=normalize_provenance(prompt,labels)
    if normalized!=native_normalize(prompt):
        raise ValueError('native normalization differs')
    normalized+=' answer: '; provenance+=['cue']*len(' answer: ')
    encoded=tokenizer(normalized,add_special_tokens=True,return_offsets_mapping=True)
    original=list(encoded['input_ids']); offsets=[list(v) for v in encoded['offset_mapping']]
    if (not original or original!=tokenizer.encode(normalized,add_special_tokens=True)
            or any(v not in mapping or v in tokenizer.all_special_ids for v in original)):
        raise ValueError('prompt has unavailable/special tokens')
    regions=['sep_before']+['audio']*50+['sep_after']
    for start,end in offsets:
        touched={provenance[k] for k in range(start,end) if not normalized[k].isspace()}
        regions.append(next(iter(touched)) if len(touched)==1 else 'mixed' if touched else 'separator')
    candidates=[]
    for j in range(len(row['choices'])):
        ids=tokenizer.encode(chr(97+j),add_special_tokens=False)
        if len(ids)!=1 or ids[0] not in mapping or ids[0] in tokenizer.all_special_ids:
            raise ValueError('original slot label is not one retained ordinary token')
        candidates.append(mapping[ids[0]])
    if len(set(candidates))!=len(candidates):
        raise ValueError('slot label collision')
    return dict(prompt=prompt, normalized=normalized, token_ids=[mapping[v] for v in original],
        original_ids=original, offsets=offsets, regions=regions, candidate_ids=candidates, readout=len(regions)-1)


def audit_prompts(instance, catalog):
    tokenizer=instance.model.text_model.tokenizer
    mapping=instance._original_to_pruned_token_id
    descriptions, errors = [], []
    for row in catalog:
        try:
            value={p:describe_prompt(row,p,tokenizer,mapping,instance._normalise_prompt) for p in config.PROTOCOLS}
            for p,d in value.items():
                actual=instance._tokenize(d['normalized'])['input_ids'][0].cpu().tolist()
                if actual!=d['token_ids'] or len(d['regions'])!=52+len(actual):
                    raise ValueError('native tokenize or region coverage differs: '+p)
                if len(d['regions'])+100>instance.model.text_model.model.config.max_position_embeddings:
                    raise ValueError('prompt+100 exceeds real context; truncation prohibited')
            descriptions.append(value)
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1,id=row['id'],error=str(exc)))
    if errors:
        raise adqa.AdmissionError('analysis_prompts',errors)
    return descriptions, dict(status='PASS', rows=len(catalog), prompts_sha256=common.sha(descriptions),
        widths={p:dict(min=min(len(d[p]['regions']) for d in descriptions),max=max(len(d[p]['regions']) for d in descriptions))
                for p in config.PROTOCOLS})
