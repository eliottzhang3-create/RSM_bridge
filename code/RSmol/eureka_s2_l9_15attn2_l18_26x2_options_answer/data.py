"""Sealed S2 rows, newly tokenized native Eureka chat and full-recording audio."""
from __future__ import annotations
import json
import mmap
import os
from pathlib import Path
import struct
import tempfile
import re
from mizar_s3_data_prepare.io_utils import canonical,iter_rows,publish,sha256_file,sync
from samsone_s2_data_prepare.prepare import verify_dataset,resolve_audio
from samsone_s2_data_prepare.audio import AudioAuditor
from samsone_s2_data_prepare.schema import FORMAT,validate_s2
from eureka_audio import common
from .contract import code_identity,digest,load_sealed,seal_json

PLACEHOLDER = '<|audio_start|><|audio_pad|><|audio_end|>'


def messages(prompt):
    return [{'role':'user','content':[
        {'type':'audio_url','audio_url':{'url':'index_audio_placeholder.wav'}},
        {'type':'text','text':prompt}]}]


def encode_record(row,processor):
    validate_s2(row)
    prompt,target = row['input'],row['answer']
    chat = messages(prompt)
    prefix = processor.apply_chat_template(chat,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    if prefix.count(PLACEHOLDER) != 1 or not prefix.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'):
        raise ValueError('native nonthinking assistant/audio prefix differs')
    # The Omni template renders completed assistant history differently from
    # add_generation_prompt with multimodal user content. Teacher forcing must
    # continue the exact native inference prefix, including its masked empty
    # think block; appending an assistant history message would drop that block.
    before,after = prefix.split(PLACEHOLDER)
    tok = processor.tokenizer
    before_ids,after_ids = [tok.encode(x,add_special_tokens=False) for x in (before,after)]
    # Use S2's validated question token count, not a regex search for "a)"
    # (the question itself can mention labels). Keep raw case/whitespace.
    words = list(re.finditer(r'\S+',prompt))
    question_words = row['question'].split()
    if [m.group().casefold() for m in words[:len(question_words)]] != [w.casefold() for w in question_words]:
        raise ValueError('original S2 question prefix differs from its metadata')
    if len(words) <= len(question_words) or words[len(question_words)].group().casefold() != 'a)':
        raise ValueError('S2 question/first option boundary cannot be determined')
    if after.count(prompt) != 1:
        raise ValueError('native template must contain the original full prompt exactly once')
    character = after.index(prompt)+words[len(question_words)].start()
    encoded = tok(after,add_special_tokens=False,return_offsets_mapping=True)
    if encoded['input_ids'] != after_ids:
        raise ValueError('offset tokenization changed the native input IDs')
    candidates = [j for j,(start,end) in enumerate(encoded['offset_mapping']) if start <= character < end]
    if len(candidates) != 1:
        raise ValueError('first option has no unique full-segment BPE boundary')
    options_offset = candidates[0]
    start,end = encoded['offset_mapping'][options_offset]
    if after[start:character].strip() or not 0 < options_offset < len(after_ids)-1:
        raise ValueError('BPE boundary would include question content in the option suffix')
    answer = tok.encode(target,add_special_tokens=False)+[common.EOS]
    if len(answer) < 2 or answer.count(common.EOS) != 1 or common.PAD in answer:
        raise ValueError('answer must be complete nonempty text and a single EOS')
    option_ids = []
    normalize = lambda text: ' '.join(text.split()).casefold()
    gold = [bool(c.strip()) and normalize(c) == normalize(row['gold_choice']) for c in row['choices']]
    for slot,choice in enumerate(row['choices']):
        ids = tok.encode(chr(97+slot),add_special_tokens=False)
        if (len(ids) != 1 or ids[0] in tok.all_special_ids
                or tok.encode(after+chr(97+slot),add_special_tokens=False) != after_ids+ids):
            raise ValueError('native first option letter must be one prefix-preserving token')
        option_ids.append(ids[0] if choice.strip() else -1)
    valid = [x for x in option_ids if x >= 0]
    if (len(valid) < 2 or len(set(valid)) != len(valid) or not gold[row['gold_option_index']]
            or answer[0] != option_ids[row['gold_option_index']]
            or tok.encode(after+target,add_special_tokens=False) != after_ids+answer[:-1]):
        raise ValueError('native complete answer/first gold letter boundary differs')
    return dict(option_token_ids=option_ids,gold_option_mask=gold,remaining_answer_tokens=len(answer)-1,
        sample_key=row['sample_key'],source_dataset=row['source_dataset'],prompt=prompt,target=target,
        metadata_sha256=digest(row),before_audio=before_ids,after_audio=after_ids,answer_ids=answer,
        options_offset=options_offset,options_character=character,
        answer_readout_offset=len(after_ids)-1)


def verify_index(root,binding=None):
    root = Path(root)
    seal = load_sealed(root/'index.json')
    if (seal.get('status') != 'PASS' or seal.get('binding',{}).get('training_data_format') != FORMAT
            or seal['binding'].get('input_format') != 'eureka_native_audioKV_three_exit_logitnorm_v2'
            or (binding is not None and seal['binding'] != binding)):
        raise ValueError('index belongs to different data/tokenizer/code/input format')
    if set(seal['files']) != {'records.jsonl','offsets.u64'}:
        raise ValueError('invalid index inventory')
    for name,entry in seal['files'].items():
        path = root/name
        if path.stat().st_size != entry['bytes'] or sha256_file(path) != entry['sha256']:
            raise ValueError(f'index changed: {path}')
    if (root/'offsets.u64').stat().st_size != (seal['rows']+1)*8:
        raise ValueError('index offset count differs')
    return seal


def build_index(data_dir,model_dir,cache_root,*,processor=None):
    from eureka_audio.assets import processor_check
    data_dir,model_dir = Path(data_dir).resolve(),Path(model_dir).resolve()
    data = verify_dataset(data_dir)
    processor = processor if processor is not None else processor_check(model_dir)
    assets = {p.name:sha256_file(p) for p in sorted(model_dir.glob('*.json'))}
    binding = dict(training_data_format=FORMAT,input_format='eureka_native_audioKV_three_exit_logitnorm_v2',
        dataset_seal=data['seal_sha256'],dataset_dir=str(data_dir),tokenizer_files=assets,code=code_identity())
    cache = Path(cache_root).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    target = cache/digest(binding)
    if target.exists():
        verify_index(target,binding)
        return target
    lock = target.with_suffix('.lock')
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.close(fd)
        stage = Path(tempfile.mkdtemp(prefix=target.name+'.building-',dir=cache))
        stamps = {x['resolved_path']:x['stat'] for x in iter_rows(data_dir/'audio_audit.jsonl')}
        paths = json.loads((data_dir/'audio_path_map.json').read_text(encoding='utf-8'))
        count,maximum,sources,probes = 0,0,{},{}
        with (stage/'records.jsonl').open('wb') as records,(stage/'offsets.u64').open('wb') as offsets:
            for row in iter_rows(data_dir/'train.json'):
                item = encode_record(row,processor)
                path = str(resolve_audio(row,paths))
                item.update(row_index=count,path=path,stat=stamps[path])
                offsets.write(struct.pack('<Q',records.tell()))
                records.write((canonical(item)+'\n').encode('utf-8'))
                sources[row['source_dataset']] = sources.get(row['source_dataset'],0)+1
                probes.setdefault(row['source_dataset'],count)
                maximum = max(maximum,len(item['before_audio'])+len(item['after_audio'])+len(item['answer_ids'])+3)
                count += 1
                if count % 10000 == 0:
                    print(f'[eureka-ft] indexed {count:,}/{data["rows"]:,}; no audio decoding',flush=True)
            offsets.write(struct.pack('<Q',records.tell()))
            sync(records);sync(offsets)
        if count != data['rows'] or maximum > processor.tokenizer.model_max_length:
            raise ValueError('wrong S2 coverage or text exceeds native context; no truncation')
        if verify_dataset(data_dir)['seal_sha256'] != data['seal_sha256'] or code_identity() != binding['code']:
            raise ValueError('dataset/code changed while indexing')
        if {p.name:sha256_file(p) for p in sorted(model_dir.glob('*.json'))} != assets:
            raise ValueError('model/tokenizer assets changed while indexing')
        seal_json(stage/'index.json',dict(status='PASS',binding=binding,rows=count,
            max_text_tokens_with_minimal_audio=maximum,source_counts=sources,probe_rows=probes,
            decode_status='NOT_CHECKED',files={n:dict(bytes=(stage/n).stat().st_size,
                sha256=sha256_file(stage/n)) for n in ('records.jsonl','offsets.u64')}))
        verify_index(stage,binding)
        publish(stage,target)
        return target
    finally:
        lock.unlink()


class Records:
    def __init__(self,root):
        self.root = Path(root)
        self.seal = load_sealed(self.root/'index.json')
        self.offsets = (self.root/'offsets.u64').read_bytes()
        self.handle = (self.root/'records.jsonl').open('rb')
        self.mapping = mmap.mmap(self.handle.fileno(),0,access=mmap.ACCESS_READ)

    def __len__(self):
        return self.seal['rows']

    def __getitem__(self,index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start,end = struct.unpack_from('<QQ',self.offsets,index*8)
        return json.loads(self.mapping[start:end])

    def close(self):
        self.mapping.close();self.handle.close()


class AudioDataset:
    def __init__(self,records,instance,stage_root=None):
        self.records,self.instance = records,instance
        self.stage_root,self.local = Path(stage_root) if stage_root else None,False

    def __getitem__(self,index):
        import torch
        from eureka_audio.inputs import NativeInputs
        from .staging import local_name
        item = self.records[index]
        path = self.stage_root/local_name(item['path']) if self.local else Path(item['path'])
        try:
            if self.local:
                if path.stat().st_size != item['stat']['bytes']:
                    raise ValueError('short staged audio')
            else:
                AudioAuditor.verify_saved_stat(path,item['stat'])
            # A fresh builder per item prevents audio_info races across loader threads.
            builder = NativeInputs(self.instance.processor,self.instance.model_dir)
            prepared,detail = builder.prepare(path,item['prompt'])
            n = detail['audio_tokens']
            expected = item['before_audio']+[151669]+[151675]*n+[151670]+item['after_audio']
            if prepared['input_ids'][0].tolist() != expected:
                raise ValueError('indexed text differs from original native preparation')
            answer = torch.tensor([item['answer_ids']],dtype=torch.long)
            ids = torch.cat((prepared['input_ids'],answer),dim=1)
            if ids.shape[1] > self.instance.model.config.max_position_embeddings:
                raise ValueError('full audio+prompt+answer exceeds context; no truncation')
            labels = ids.clone();labels[:,:len(expected)] = -100
            options_start = len(item['before_audio'])+n+2+item['options_offset']
            answer_start = len(expected)-1
            if (answer_start != len(item['before_audio'])+n+2+item['answer_readout_offset']
                    or not 0 < options_start < answer_start or types_invalid(prepared['token_type_ids'],options_start)):
                raise ValueError('expanded options/readout boundaries invalid')
            types = torch.cat((prepared['token_type_ids'],torch.zeros_like(answer)),dim=1)
            if not self.local:
                AudioAuditor.verify_saved_stat(path,item['stat'],context='audio changed during decode')
            return dict(input_ids=ids,token_type_ids=types,attention_mask=torch.ones_like(ids),
                labels=labels,mel_batch_list=prepared['mels'],
                option_token_ids=torch.tensor([item['option_token_ids']],dtype=torch.long),
                gold_option_mask=torch.tensor([item['gold_option_mask']],dtype=torch.bool),
                options_start=torch.tensor([options_start]),answer_start=torch.tensor([answer_start]))
        except Exception as error:
            raise RuntimeError(f'native Eureka input failed: sample={item["sample_key"]} row={index} audio={path}: {error}') from error


def collate(items,tokenizer=None):
    if len(items) != 1:
        raise ValueError('fixed production microbatch=1; audios must never be mixed across rows')
    return items[0]


def types_invalid(types,start):
    return bool((types[:,start:] == 3).any())
