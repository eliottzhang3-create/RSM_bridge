"""The fixed prompt plus only three source input fields and the output format."""
import json
from . import common as c


def messages(row, repair_error=None):
    definition = c.PACKAGE.joinpath('prompt.txt').read_text(encoding='utf-8')
    source = {k: row[k] for k in ('question', 'choices', 'unstructured_cot')}
    example = dict(removed_final_sentence='', steps=[dict(stage=s, text='...') for s in c.STAGES])
    text = ('INPUT JSON\n' + json.dumps(source, ensure_ascii=False) + '\n\nOUTPUT FORMAT\n' +
            json.dumps(example, ensure_ascii=False))
    if repair_error:
        text += '\n\nThe previous output was invalid: ' + repair_error + '. Return a complete valid JSON object.'
    return [dict(role='system', content=definition), dict(role='user', content=text)]
