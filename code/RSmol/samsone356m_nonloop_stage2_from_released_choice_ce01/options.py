"""Exact four-slot S2 labels; metadata only, no prompt/answer rewriting."""
from samsone_s2_data_prepare.schema import validate_s2


def option_record(row,dataset,post,start):
    validate_s2(row)
    ids=[]
    for letter in 'abcd':
        encoded=dataset.tokenizer.encode(letter,add_special_tokens=False)
        if (len(encoded)!=1 or encoded[0] in dataset.tokenizer.all_special_ids
                or encoded[0] not in dataset.reverse_map):
            raise ValueError('candidate letter must be a single retained ordinary token: '+row['sample_key'])
        ids.append(dataset.reverse_map[encoded[0]])
    prompt=dataset.text_preprocessor(row['input'])+' answer: '
    prefix=[dataset.reverse_map[x] for x in dataset.tokenizer.encode(prompt,add_special_tokens=True)]
    gold=row['gold_option_index']
    if (len(set(ids))!=4 or prefix!=post[:start] or not 0<start<len(post)-1
            or post[start]!=ids[gold] or row['gold_letter']!='abcd'[gold]):
        raise ValueError('native prefix/explicit gold/first-letter boundary differs: '+row['sample_key'])
    # Explicit original gold index stays unique even if option texts repeat.
    return dict(token_ids=ids,gold_index=gold,first_target_post=start)
