"""Evaluation-only answer instruction; native inference and analysis stay separate."""
from eureka_audio import common, data

INSTRUCTION = "Reply only with the correct option's letter and exact text, without any explanation or discussion of other options."

def build(base):
    if not isinstance(base,str) or not base.strip():
        raise ValueError('benchmark question/options prompt must be nonempty text')
    return base+'\n'+INSTRUCTION

def sample(value):
    return dict(value,benchmark_prompt=value['prompt'],prompt=build(value['prompt']))

def prepare(args,mode='eval'):
    if mode!='eval': raise ValueError('answer instruction belongs to full MMAU/MMAR eval')
    records,audit,catalog=data.prepare(args,mode)
    return records,audit,[sample(row) for row in catalog]

def iterate(args,mode,records):
    if mode!='eval': raise ValueError('answer instruction belongs to full MMAU/MMAR eval')
    for row in data.iterate(args,mode,records): yield sample(row)

def protocol(limit=512):
    value=common.protocol(limit)
    value.update(schema=3,prompt='fixed_order_a_labels_eureka_native_chat_template_reply_only',
                 answer_instruction=INSTRUCTION,instruction_placement='user_text_after_question_and_options_newline')
    return value

def resolve(args):
    if args.output_dir is None:
        args.output_dir=common.REMOTE/'outputs/RSmol'/f'eureka_instruct_eval_bf16_sdpa_t{args.max_new_tokens}_reply_only_v1'/args.benchmark
    return common.resolve(args,'eval')
