"""Provenance-preserving native normalization and exact full-text BPE spans."""
import re
from . import config


def normalized(text, groups):
    if len(text)!=len(groups):raise ValueError('character provenance length differs')
    chars=[]; provenance=[]
    for char,group in zip(text,groups):
        for value in char.lower():
            if ord(value)<128:chars.append(value);provenance.append(group)
    text=''.join(chars)
    for pattern,replacement in ((r'\s{4,}',' '),(r'-{3,}','-'),(r'#{3,}','#')):
        chunks=[]; labels=[]; offset=0
        for match in re.finditer(pattern,text):
            chunks.append(text[offset:match.start()]);labels.extend(provenance[offset:match.start()])
            source={provenance[i] for i in range(match.start(),match.end()) if not text[i].isspace()}
            if len(source)>1:raise ValueError('normalization crosses semantic groups')
            chunks.append(replacement);labels.extend([next(iter(source)) if source else 'separator']*len(replacement))
            offset=match.end()
        chunks.append(text[offset:]);labels.extend(provenance[offset:])
        text,provenance=''.join(chunks),labels
    return text,provenance


def build(question, choices, tokenizer, mapping, native_normalize):
    if not isinstance(question,str) or not question.strip() or not 2<=len(choices)<=26:
        raise ValueError('invalid question/options')
    pieces=[];provenance=[]
    def add(text,group):
        pieces.append(text);provenance.extend([group]*len(text))
    add(question.strip(),'question')
    valid=[]
    for i,choice in enumerate(choices):
        if not isinstance(choice,str):raise ValueError('option must be a string; preserve empty slots')
        body=choice.strip();valid.append(bool(body))
        add(' ','separator');add(f'{chr(97+i)}) '+body,'option:'+str(i) if body else 'empty:'+str(i))
    if sum(valid)<2:raise ValueError('at least two nonempty options required')
    base=''.join(pieces)
    add(' ','separator');add(config.INSTRUCTION,'instruction')
    prompt=''.join(pieces)
    text,groups=normalized(prompt,provenance)
    if text!=native_normalize(prompt):raise ValueError('normalizer differs from native')
    text+=' answer: ';groups.extend(['cue']*len(' answer: '))
    encoded=tokenizer(text,add_special_tokens=True,return_offsets_mapping=True)
    ids=list(encoded['input_ids']);offsets=[list(p) for p in encoded['offset_mapping']]
    if ids!=tokenizer.encode(text,add_special_tokens=True) or any(i not in mapping for i in ids):
        raise ValueError('full prompt has unavailable/pruned tokens')
    if any(i in tokenizer.all_special_ids for i in ids):raise ValueError('special/EOT in prompt')
    token_groups=[];option_indices=[[] for _ in choices]
    for index,(start,end) in enumerate(offsets):
        touched={groups[j] for j in range(start,end) if not text[j].isspace()}
        if len(touched)>1:raise ValueError(f'ambiguous BPE semantic span at token {index}: {touched}')
        group=next(iter(touched)) if touched else 'separator'
        token_groups.append(group)
        if group.startswith('option:'):option_indices[int(group.split(':')[1])].append(index+config.OFFSET)
    candidates=[]
    for i,enabled in enumerate(valid):
        if not enabled:candidates.append(None);continue
        label=chr(97+i);candidate=tokenizer.encode(label,add_special_tokens=False)
        if len(candidate)!=1 or candidate[0] not in mapping or candidate[0] in tokenizer.all_special_ids or not option_indices[i]:
            raise ValueError('option span/label not one retained ordinary token: '+label)
        candidates.append(mapping[candidate[0]])
    if len({i for i in candidates if i is not None})!=sum(valid):raise ValueError('label token collision')
    questions=[config.OFFSET+i for i,g in enumerate(token_groups) if g=='question']
    union=sorted(i for indices in option_indices for i in indices)
    if not questions or set(questions)&set(union) or max(questions)>=min(union):
        raise ValueError('question/options spans must be disjoint and causal')
    return dict(question_positions=questions,base_prompt=base,prompt=prompt,prompt_normalized=text,prompt_original_ids=ids,
                prompt_ids=[mapping[i] for i in ids],token_offsets=offsets,token_groups=token_groups,
                character_groups=groups,option_positions=option_indices,
                option_union=sorted(i for indices in option_indices for i in indices),
                choice_valid_mask=valid,candidate_token_ids=candidates,
                readout=config.OFFSET+len(ids)-1)
