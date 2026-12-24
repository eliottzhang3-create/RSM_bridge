"""Question/body ownership through the exact native full-prompt BPE."""
from .option_spans import normalize
from mizar_s3_data_prepare.mapping import norm

POLICY='prompt_question_and_choice_bodies_no_label_exact_native_bpe_v1'
FORMAT=-2
QUESTION=-1


def query_regions(row,dataset,encoded):
    chunks=[row['question']];owners=[QUESTION]*len(row['question'])
    for i,choice in enumerate(row['choices']):
        label=' '+chr(97+i)+') '
        chunks.extend([label,choice]);owners.extend([FORMAT]*len(label));owners.extend([i]*len(choice))
    canonical=''.join(chunks);value=row['input']
    if norm(canonical)!=norm(value):raise ValueError('structured prompt and input disagree')
    chars=[];labels=[]
    for c,owner in zip(canonical,owners):
        for x in c.casefold():
            if not x.isspace():chars.append(x);labels.append(owner)
    cursor=0;mapped=[]
    for c in value:
        expanded=[x for x in c.casefold() if not x.isspace()]
        if not expanded:mapped.append(FORMAT);continue
        if expanded!=chars[cursor:cursor+len(expanded)]:raise ValueError('ambiguous prompt provenance')
        touched=set(labels[cursor:cursor+len(expanded)]);cursor+=len(expanded)
        if len(touched)!=1:raise ValueError('Unicode expansion crosses prompt regions')
        mapped.append(next(iter(touched)))
    if cursor!=len(chars):raise ValueError('incomplete prompt provenance')
    value,mapped=normalize(value,mapped)
    if value!=dataset.text_preprocessor(row['input']):raise ValueError('query normalization differs from native')
    prompt=value+dataset.response_prefix;mapped.extend([FORMAT]*len(dataset.response_prefix))
    tokens=dataset.tokenizer(prompt,return_offsets_mapping=True)
    ids=tokens['input_ids'];ids=[dataset.reverse_map[i] for i in ids] if dataset.reverse_map else ids
    start=encoded['response'].index(1)
    if ids!=encoded['post'][:start]:raise ValueError('query offsets changed native prompt tokens')
    result=[]
    for left,right in tokens['offset_mapping']:
        touched={mapped[k] for k in range(left,right) if not prompt[k].isspace() and mapped[k]>=QUESTION}
        if len(touched)>1:raise ValueError('BPE token crosses question/two candidate bodies')
        result.append(next(iter(touched)) if touched else FORMAT)
    result.extend([FORMAT]*(len(encoded['post'])-len(result)))
    if len(result)!=len(encoded['response']) or any(q>=QUESTION and r for q,r in zip(result,encoded['response'])):
        raise ValueError('query overlaps answer')
    if any(q>=len(row['choices']) or q<FORMAT for q in result):raise ValueError('invalid query region')
    return result
