"""Prompt-only character provenance through native normalization and exact BPE."""
import re
from mizar_s3_data_prepare.mapping import norm

POLICY='prompt_only_body_last_nonblank_exact_native_bpe_v1'


def provenance(row,body_only=False):
    chunks=[row['question']];labels=[-1]*len(row['question'])
    for i,choice in enumerate(row['choices']):
        chunks.append(' ');labels.append(-1)
        label=chr(97+i)+') '
        chunks.extend([label,choice])
        labels.extend(([-1] if body_only else [i])*len(label));labels.extend([i]*len(choice))
    canonical=''.join(chunks);value=row['input']
    if norm(canonical)!=norm(value):raise ValueError('structured prompt and stored input disagree')
    expanded=[];owners=[]
    for char,label in zip(canonical,labels):
        for c in char.casefold():
            if not c.isspace():expanded.append(c);owners.append(label)
    cursor=0;result=[]
    for char in value:
        chars=[c for c in char.casefold() if not c.isspace()]
        if chars:
            if chars!=expanded[cursor:cursor+len(chars)]:raise ValueError('ambiguous stored prompt provenance')
            touched=set(owners[cursor:cursor+len(chars)]);cursor+=len(chars)
            if len(touched)!=1:raise ValueError('cross-region Unicode expansion')
            result.append(next(iter(touched)))
        else:result.append(-2)
    if cursor!=len(expanded):raise ValueError('incomplete prompt provenance')
    # Spaces internal to an option belong to that option; between regions do not.
    previous=-1;i=0
    while i<len(result):
        if result[i]!=-2:previous=result[i];i+=1;continue
        end=i
        while end<len(result) and result[end]==-2:end+=1
        following=result[end] if end<len(result) else -1
        result[i:end]=[previous if previous==following and previous>=0 else -1]*(end-i)
        i=end
    return value,result


def normalize(value,owners):
    chars=[];labels=[]
    for char,owner in zip(value,owners):
        lower=char.lower();chars.extend(lower);labels.extend([owner]*len(lower))
    value=''.join(chars)
    for pattern,replacement in ((r'\s{4,}',' '),(r'[^\x00-\x7F]',''),(r'-{3,}','-'),(r'#{3,}','#')):
        pieces=[];out=[];cursor=0
        for match in re.finditer(pattern,value):
            pieces.append(value[cursor:match.start()]);out.extend(labels[cursor:match.start()])
            touched=set(labels[match.start():match.end()])
            pieces.append(replacement);out.extend([next(iter(touched)) if len(touched)==1 else -1]*len(replacement));cursor=match.end()
        pieces.append(value[cursor:]);out.extend(labels[cursor:]);value=''.join(pieces);labels=out
    return value,labels


def option_ids(row,dataset,encoded):
    value,owners=provenance(row)
    value,owners=normalize(value,owners)
    if value!=dataset.text_preprocessor(row['input']):raise ValueError('provenance normalization differs from native')
    prompt=value+dataset.response_prefix;owners.extend([-1]*len(dataset.response_prefix))
    tokens=dataset.tokenizer(prompt,return_offsets_mapping=True)
    ids=tokens['input_ids']
    mapped=[dataset.reverse_map[i] for i in ids] if dataset.reverse_map else ids
    if mapped!=encoded['post'][:encoded['response'].index(1)]:raise ValueError('option offsets changed native prompt tokens')
    result=[]
    for start,end in tokens['offset_mapping']:
        nonspace={owners[k] for k in range(start,end) if not prompt[k].isspace()}
        if len(nonspace)>1:raise ValueError('BPE token straddles option and another region')
        if nonspace:owner=next(iter(nonspace))
        else:
            touched=set(owners[start:end]);owner=next(iter(touched)) if len(touched)==1 else -1
        result.append(owner)
    result.extend([-1]*(len(encoded['post'])-len(result)))
    if len(result)!=len(encoded['response']) or any(i>=0 and r for i,r in zip(result,encoded['response'])):
        raise ValueError('option mask overlaps response')
    if any(i not in result for i in range(len(row['choices']))):raise ValueError('each original option label must have query tokens')
    return result


def body_metadata(row,dataset,encoded):
    """Complete BPE tokens containing body nonspace characters, never pure labels."""
    value,owners=provenance(row,body_only=True)
    value,owners=normalize(value,owners)
    if value!=dataset.text_preprocessor(row['input']):raise ValueError('body provenance normalization differs from native')
    prompt=value+dataset.response_prefix;owners.extend([-1]*len(dataset.response_prefix))
    tokens=dataset.tokenizer(prompt,return_offsets_mapping=True)
    ids=tokens['input_ids'];mapped=[dataset.reverse_map[i] for i in ids] if dataset.reverse_map else ids
    start=encoded['response'].index(1)
    if mapped!=encoded['post'][:start]:raise ValueError('body offsets changed native prompt tokens')
    bodies=[]
    for j,(left,right) in enumerate(tokens['offset_mapping']):
        touched={owners[k] for k in range(left,right) if not prompt[k].isspace() and owners[k]>=0}
        if len(touched)>1:raise ValueError('BPE token overlaps two option bodies')
        owner=next(iter(touched)) if touched else -1
        if owner>=0 and encoded['option_ids'][j]!=owner:raise ValueError('body token belongs to a different prompt region')
        bodies.append(owner)
    bodies.extend([-1]*(len(encoded['post'])-len(bodies)))
    ends=[max((j for j,owner in enumerate(bodies) if owner==i),default=-1) for i in range(len(row['choices']))]
    if any(p>=start or (p>=0 and encoded['response'][p]) for p in ends):raise ValueError('body-last query overlaps answer')
    if len({p for p in ends if p>=0})!=sum(p>=0 for p in ends):raise ValueError('two option bodies share one last BPE token')
    return bodies,ends
