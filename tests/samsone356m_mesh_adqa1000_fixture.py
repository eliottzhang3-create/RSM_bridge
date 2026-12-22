"""Explicit reduced-cohort fixtures; real old/v3 producers, no production assets."""
from contextlib import contextmanager, ExitStack
import copy
import io
import contextlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from test_samsone_s2_data_prepare import Fixture as ParentFixture
from test_mizar_s3_data_prepare import annotation
from samsone_s2_adqa_upgrade import prepare as producer
from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import dataset_contract


@contextmanager
def small_contract():
    # Only test dimensions: production is fixed1000 replacements / ADQA3000.
    with patch.object(dataset_contract,'COUNT',2),patch.object(dataset_contract,'ADQA_ROWS',4):
        yield


def fixture(folder,rows=9):
    if rows<5:raise ValueError('mixed fixture needs at least five rows')
    parent=ParentFixture(folder)
    parent.rows=parent.rows[:2]
    for i in range(3):
        row=copy.deepcopy(parent.rows[1]);row.update(id=f'avqa-{i}',sample_key=f'avqa-{i}',source_sample_key=f'avqa_train_{185+i:08}')
        row.update(filepath1=f'/old/chunks/avqa_train_{185+i:08}__chunk1.wav',filepath2=f'/old/chunks/avqa_train_{185+i:08}__chunk2.wav')
        parent.rows.append(row);parent.annotations.append(annotation(185+i))
    for i in range(rows-5):
        row=copy.deepcopy(parent.rows[0]);row.update(id=f'extra-{i}',sample_key=f'extra-{i}')
        parent.rows.append(row)
    parent.save();parent.run()
    root=Path(folder)/'ADQA';(root/'eval_audios').mkdir(parents=True)
    from test_mizar_s3_data_prepare import wav
    variants=[(['train','car'],'train'),(['','yes','no'],'yes'),(['rain','rain','bird','wind'],'rain'),(['a flat','a','b','c','d'],'a flat')]
    adqa=[]
    for i,(choices,answer) in enumerate(variants):
        path=root/f'eval_audios/eval_{i}.wav';wav(path,rate=8000 if i%2 else 22050,channels=2 if i%2 else 1)
        adqa.append(dict(id=f'eval_{i}',audio_path=f'eval_audios/eval_{i}.wav',question_text='What is heard?',answer=answer,multi_choice=choices))
    producer.jsonl(root/'eval.jsonl',adqa)
    output=Path(folder)/'v3 sealed'
    rank_sample=producer.rank_sample
    def reduced_rank(items,seed,stream,key,count=2):return rank_sample(items,seed,stream,key,count)
    with patch.object(producer,'COUNT',2),patch.object(producer,'ADQA_ROWS',4),patch.object(producer,'rank_sample',side_effect=reduced_rank),contextlib.redirect_stdout(io.StringIO()):
        producer.execute(parent.output,root,parent.ann,output)
    return SimpleNamespace(output=output,filtered=output,parent=parent,adqa_root=root,adqa=adqa,rows=parent.rows)
