"""Exact native after-audio BPE spans; no fragment re-tokenization."""
from .config import INSTRUCTION
PLACEHOLDER='<|audio_start|><|audio_pad|><|audio_end|>'


def build(question, choices, processor):
    if not isinstance(question,str) or not question.strip() or not isinstance(choices,list) or not 2<=len(choices)<=26:
        raise ValueError('invalid original question/options')
    pieces=[question.strip()];groups=['question']*len(pieces[0]);valid=[]
    for i, choice in enumerate(choices):
        if not isinstance(choice,str): raise ValueError('original option must be text')
        body=choice.strip();valid.append(bool(body));part=f'{chr(97+i)}) '+body
        pieces.extend((' ',part));groups.extend(['separator']+['option:'+str(i) if body else 'empty:'+str(i)]*len(part))
    if sum(valid)<2: raise ValueError('at least two valid options required')
    base=''.join(pieces);pieces.extend((' ',INSTRUCTION));groups.extend(['separator']+['instruction']*len(INSTRUCTION))
    prompt=''.join(pieces)
    if '<|' in prompt or '|>' in prompt: raise ValueError('model control tokens in source text')
    messages=[dict(role='user',content=[dict(type='audio_url',audio_url=dict(url='frozen_audio.wav')),
                                      dict(type='text',text=prompt)])]
    text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    if text.count(PLACEHOLDER)!=1: raise ValueError('expected one native audio placeholder')
    before, after=text.split(PLACEHOLDER)
    if not after.startswith(prompt): raise ValueError('native text placement changed')
    tok=processor.tokenizer
    encoded=tok(after,add_special_tokens=False,return_offsets_mapping=True)
    ids=encoded['input_ids'];offsets=encoded['offset_mapping'];groups+=['chat']*(len(after)-len(prompt))
    if ids!=tok.encode(after,add_special_tokens=False): raise ValueError('native complete tokenization differs')
    positions=[[] for _ in choices]
    for index,(start,end) in enumerate(offsets):
        touched={groups[j] for j in range(start,end) if not after[j].isspace()}
        if len(touched)>1: raise ValueError('BPE crosses semantic groups')
        group=next(iter(touched)) if touched else 'separator'
        if group.startswith('option:'): positions[int(group.split(':')[1])].append(index)
    candidates=[];whole=tok.encode(text,add_special_tokens=False)
    for i,enabled in enumerate(valid):
        if not enabled: candidates.append(None);continue
        label=chr(97+i);target=tok.encode(label,add_special_tokens=False)
        if (len(target)!=1 or target[0] in tok.all_special_ids or not positions[i]
                or tok.encode(text+label,add_special_tokens=False)!=whole+target
                or tok.encode(after+label,add_special_tokens=False)!=ids+target):
            raise ValueError('candidate is not one prefix-preserving ordinary token')
        candidates.append(target[0])
    if len({v for v in candidates if v is not None})!=sum(valid): raise ValueError('candidate collision')
    if tok.decode(ids[-1:],clean_up_tokenization_spaces=False)!='\n\n':
        raise ValueError('expected original post-empty-think double-newline readout')
    return dict(base_prompt=base,prompt=prompt,template_text=text,
        template_parts_ids=[tok.encode(before,add_special_tokens=False),ids],
        after_audio_offsets=[list(p) for p in offsets],option_after_positions=positions,
        option_after_union=sorted(p for slot in positions for p in slot),
        choice_valid_mask=valid,candidate_token_ids=candidates,readout_token_id=ids[-1])


def expand(record, audio_tokens):
    if type(audio_tokens) is not int or audio_tokens<=0: raise ValueError('positive dynamic audio count required')
    before,after=record['template_parts_ids'];start=len(before)+1;offset=start+audio_tokens+1
    options=[offset+i for i in record['option_after_union']];length=offset+len(after)
    if not options or not all(offset<=i<length-1 for i in options): raise ValueError('invalid option/readout spans')
    return dict(record,audio_tokens=audio_tokens,audio_positions=list(range(start,start+audio_tokens)),
                option_union=options,readout=length-1,sequence_length=length)
