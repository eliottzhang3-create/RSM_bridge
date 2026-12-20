"""Real Parquet/filesystem/CLI tests; no production data or model fixtures."""
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mmau_pro_mcq_prepare import manifest as target


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='mmau-pro-mcq-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'MMAUpro'
        self.root.mkdir()
        self.parquet = self.root/'test.parquet'
        self.output = self.root/'manifests/mcq_textmatch_v1'
        for name in ('data/one.wav', 'data/nested/one.wav', 'data/三段.wav'):
            path = self.root/name
            path.parent.mkdir(exist_ok=True, parents=True)
            with wave.open(str(path), 'wb') as f:
                f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                f.writeframes(b'\0\0'*32)
        self.rows = [
            self.row('s0', 'sound', ['Tea', 'Coffee']),
            self.row('s1', 'open', []),
            self.row('s2', 'instruction following', ['Tea', 'Coffee']),
            self.row('s3', 'music', None),
            self.row('s4', 'speech', []),
            self.row('s5', 'speech', ['Tea']),
            self.row('s6', 'sound-music', ['', 'Tea', 'Tea', 'Coffee'],
                     ['data/nested/one.wav', 'data/one.wav', 'data/三段.wav']),
            self.row('s7', 'other-closed', [f'option {i}' for i in range(11)], answer='unmatched original GT'),
        ]
        self.save()

    def row(self, sample_id, category, choices, paths=None, answer='Tea'):
        return dict(id=sample_id, category=category, choices=choices,
                    question='  What is heard?  ', answer=answer,
                    audio_path=paths or ['data/one.wav'], length_type='long',
                    perceptual_skills=['Timbre'], reasoning_skills=[],
                    transcription='DO NOT FEED THIS TRANSCRIPT',
                    task_identifier=None, kwargs={'N': None}, **{'sub-cat': None})

    def save(self):
        pq.write_table(pa.Table.from_pylist(self.rows), self.parquet, row_group_size=2)

    def prepare(self):
        with redirect_stdout(io.StringIO()):
            return target.prepare(self.parquet, self.root, self.output)

    def verify(self, root=None, parquet=None):
        with redirect_stdout(io.StringIO()):
            return target.verify(parquet or self.parquet, root or self.root, self.output)

    def manifest(self):
        return target.loads((self.output/'manifest.json').read_text(encoding='utf-8'))

    def test_real_parquet_selection_original_order_and_complete_exclusions(self):
        source = self.parquet.read_bytes()
        report = self.prepare()
        self.assertEqual(report['status'], 'MCQ_MANIFEST_READY')
        rows = target.read_jsonl(self.output/'manifest.jsonl')
        self.assertEqual([r['id'] for r in rows], ['s0', 's6', 's7'])
        self.assertEqual([r['source_row_index'] for r in rows], [0, 6, 7])
        self.assertEqual([r['row_index'] for r in rows], [0, 1, 2])
        excluded = target.read_jsonl(self.output/'excluded.jsonl')
        self.assertEqual([r['source_row_index'] for r in excluded], [1, 2, 3, 4, 5])
        self.assertEqual(report['statistics']['source_rows'], 8)
        self.assertEqual(report['statistics']['selected_rows']+report['statistics']['excluded_rows'], 8)
        self.assertEqual(self.parquet.read_bytes(), source)
        self.assertEqual(self.verify()['status'], 'MCQ_MANIFEST_VERIFIED')

    def test_preserves_full_records_empty_duplicate_choices_and_nonunique_gold(self):
        self.prepare()
        rows = target.read_jsonl(self.output/'manifest.jsonl')
        for item in rows:
            original = self.rows[item['source_row_index']]
            self.assertEqual(item['original_record'], original)
            self.assertEqual(item['source_record_sha256'], target.digest(original))
            self.assertEqual(item['record_sha256'], target.digest({k:v for k,v in item.items() if k!='record_sha256'}))
        self.assertEqual(rows[1]['choices'], ['', 'Tea', 'Tea', 'Coffee'])
        self.assertEqual(rows[2]['answer'], 'unmatched original GT')
        self.assertIn('k) option 10', rows[2]['model_input']['prompt'])

    def test_model_input_has_no_answer_transcript_or_hidden_metadata(self):
        self.prepare()
        for row in target.read_jsonl(self.output/'manifest.jsonl'):
            self.assertEqual(set(row['model_input']), {'prompt', 'audio_paths'})
            self.assertNotIn('DO NOT FEED THIS TRANSCRIPT', row['model_input']['prompt'])
        item = target.read_jsonl(self.output/'manifest.jsonl')[1]
        self.assertEqual(item['model_input']['prompt'], 'What is heard? a)  b) Tea c) Tea d) Coffee')

    def test_multi_audio_order_relative_paths_and_duplicate_audio_references(self):
        self.rows[0]['audio_path'] = ['data/one.wav', 'data/one.wav']
        self.save(); self.prepare()
        rows = target.read_jsonl(self.output/'manifest.jsonl')
        self.assertEqual(rows[0]['audio_paths'], ['data/one.wav', 'data/one.wav'])
        self.assertEqual(rows[1]['audio_paths'], self.rows[6]['audio_path'])
        self.assertEqual(len(target.read_jsonl(self.output/'audio_inventory.jsonl')), 3)
        self.assertEqual(rows[1]['audio'][0]['relative_path'], 'data/nested/one.wav')

    def test_preparation_and_verify_never_open_audio_contents(self):
        original_open = Path.open
        def guarded(path, *a, **kw):
            if path.suffix == '.wav':
                raise AssertionError('audio content must not be opened')
            return original_open(path, *a, **kw)
        with patch.object(Path, 'open', guarded):
            self.prepare(); self.verify()

    def test_missing_audio_reports_error_without_silently_shrinking_subset(self):
        (self.root/'data/nested/one.wav').unlink()
        with self.assertRaisesRegex(ValueError, 'invalid inputs'):
            self.prepare()
        self.assertFalse(self.output.exists())
        stages = list(self.output.parent.glob('.mcq_textmatch_v1.building-*'))
        self.assertEqual(len(stages), 1)
        errors = target.read_jsonl(stages[0]/'errors.jsonl')
        self.assertEqual(errors[0]['source_row_index'], 6)
        self.assertTrue((stages[0]/'failure_report.json').is_file())
        self.assertFalse((stages[0]/'manifest.json').exists())

    def test_zero_audio_and_invalid_choices_fail_instead_of_being_filtered(self):
        (self.root/'data/one.wav').write_bytes(b'')
        with self.assertRaises(ValueError): self.prepare()
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, 'list or null'):
            target.exclusion_reason(dict(category='sound', choices='a,b'))
        self.rows[0]['choices'] = ['Tea', None]
        self.save()
        with self.assertRaises(ValueError): self.prepare()

    def test_duplicate_source_ids_fail_even_if_one_row_is_excluded(self):
        self.rows[1]['id'] = self.rows[0]['id']; self.save()
        with self.assertRaises(ValueError): self.prepare()
        self.assertFalse(self.output.exists())

    def test_paths_reject_absolute_traversal_windows_drive_and_backslash(self):
        for path in ('../outside.wav', '/data/one.wav', 'data/../one.wav', 'data//one.wav',
                     'C:/data/one.wav', 'data\\one.wav', './data/one.wav', ''):
            with self.subTest(path=path), self.assertRaises(ValueError): target.relative_path(path)

    def test_missing_columns_and_empty_or_no_mcq_sources_fail(self):
        pq.write_table(pa.table({'id':['x']}), self.parquet)
        with self.assertRaisesRegex(ValueError, 'missing required columns'): self.prepare()
        self.rows = [self.row('open-only', 'open', [])]; self.save()
        with self.assertRaisesRegex(ValueError, 'invalid inputs'): self.prepare()
        self.assertFalse(self.output.exists())

    def test_completed_prepare_is_read_only_and_wrong_output_is_not_overwritten(self):
        self.prepare()
        before = {p.name:p.read_bytes() for p in self.output.iterdir()}
        again = self.prepare()
        self.assertTrue(again['reused_completed_output'])
        self.assertEqual(before, {p.name:p.read_bytes() for p in self.output.iterdir()})
        (self.output/'manifest.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError): self.prepare()
        self.assertEqual((self.output/'manifest.json').read_text(), '{}')

    def test_verify_is_portable_to_another_mount_root(self):
        self.prepare()
        other = Path(self.temp.name)/'other-mount'; shutil.copytree(self.root, other)
        report = self.verify(other, other/'test.parquet')
        self.assertEqual(report['rows'], 3)
        manifest_text = (self.output/'manifest.jsonl').read_text(encoding='utf-8')
        self.assertNotIn(str(self.root), manifest_text)

    def test_source_or_audio_size_change_is_rejected(self):
        self.prepare()
        path = self.root/'data/one.wav'; original = path.read_bytes()
        path.write_bytes(original+b'changed')
        with self.assertRaisesRegex(ValueError, 'differs'): self.verify()
        path.write_bytes(original)
        self.rows[0]['question'] += ' changed'; self.save()
        with self.assertRaisesRegex(ValueError, 'Parquet content'): self.verify()

    def test_corrupt_artifact_or_resealed_wrong_selection_is_rejected(self):
        self.prepare()
        path = self.output/'manifest.jsonl'; original = path.read_bytes()
        path.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, 'artifact changed'): self.verify()
        path.write_bytes(original)
        rows = target.read_jsonl(path); rows[0]['model_input']['prompt'] = 'wrong prompt'
        path.unlink(); target.write_jsonl(path, rows)
        manifest = self.manifest(); manifest['files']['manifest.jsonl'] = target.content_identity(path)
        manifest.pop('seal_sha256'); manifest['seal_sha256'] = target.digest(manifest)
        target.write_json(self.output/'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'selection/order'): self.verify()

    def test_busy_lock_and_unknown_nonempty_output_preserve_existing_files(self):
        self.output.parent.mkdir(parents=True)
        lock = self.output.parent/('.'+self.output.name+'.lock'); lock.write_text('another owner')
        with self.assertRaises(FileExistsError): self.prepare()
        self.assertEqual(lock.read_text(), 'another owner'); lock.unlink()
        self.output.mkdir(); marker=self.output/'keep'; marker.write_text('user data')
        with self.assertRaises(FileNotFoundError): self.prepare()
        self.assertEqual(marker.read_text(), 'user data')

    def test_full_5305_synthetic_rows_and_dynamic_subset_denominator(self):
        self.rows = [self.row(f'id-{i}', ('sound','open','instruction following','sound-music')[i%4], ['Tea','Coffee']) for i in range(5305)]
        self.save(); report = self.prepare()
        expected = sum(i%4 in (0,3) for i in range(5305))
        self.assertEqual(report['statistics']['source_rows'], 5305)
        self.assertEqual(report['statistics']['selected_rows'], expected)
        self.assertEqual(report['statistics']['excluded_rows'], 5305-expected)
        self.assertEqual(self.verify()['rows'], expected)

    def test_no_ml_or_arrow_import_needed_for_real_cli_preview(self):
        entry = ROOT/'code/RSmol/prepare_mmau_pro_mcq_manifest.py'
        script = '''import builtins,os,runpy,sys
sys.path.insert(0,sys.argv[1]);entry=sys.argv[2]
original=builtins.__import__
def guarded(name,*a,**k):
    if name.split('.')[0] in ('torch','torchaudio','transformers','soundfile','pyarrow','pandas','numpy'):
        raise AssertionError('preview imported forbidden library: '+name)
    return original(name,*a,**k)
builtins.__import__=guarded
sys.argv=[entry,'prepare','--check-args']
try:runpy.run_path(entry,run_name='__main__')
except SystemExit as e:
    assert e.code==0
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
'''
        result = subprocess.run([sys.executable, '-I', '-S', '-c', script, str(ROOT/'code/RSmol'), str(entry)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['gpu_used'])

    def test_cli_prepare_verify_and_failure_exit_code(self):
        entry=ROOT/'code/RSmol/prepare_mmau_pro_mcq_manifest.py'
        for mode in ('prepare','verify'):
            result=subprocess.run([sys.executable,'-B',str(entry),mode,'--dataset-dir',str(self.root)], capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('MCQ_MANIFEST_',json.loads(result.stdout.splitlines()[-1])['status'])
        result=subprocess.run([sys.executable,'-B',str(entry),'verify','--dataset-dir',str(self.root/'absent')],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)

    def archive(self):
        path=self.root/'data.zip'
        with zipfile.ZipFile(path,'w') as archive:
            for audio in sorted((self.root/'data').rglob('*.wav')):
                archive.write(audio,audio.relative_to(self.root).as_posix())
        return path

    def test_zip_central_directory_and_extracted_sizes_without_decompression(self):
        archive=self.archive()
        with patch.object(zipfile.ZipFile,'open',side_effect=AssertionError('no audio decompression')):
            with redirect_stdout(io.StringIO()):
                target.prepare(self.parquet,self.root,self.output,archive)
                target.verify(self.parquet,self.root,self.output,archive)
        self.assertIsNotNone(self.manifest()['source_zip'])
        self.assertIn('archive_crc32',target.read_jsonl(self.output/'audio_inventory.jsonl')[0])
        with self.assertRaisesRegex(ValueError,'ZIP source identity'):self.verify()

    def test_partial_extracted_audio_is_rejected_against_zip_size(self):
        archive=self.archive();(self.root/'data/one.wav').write_bytes(b'nonempty partial')
        with self.assertRaisesRegex(ValueError,'invalid inputs'):
            with redirect_stdout(io.StringIO()):target.prepare(self.parquet,self.root,self.output,archive)
        self.assertFalse(self.output.exists())

    def test_duplicate_zip_members_are_rejected(self):
        archive=self.archive()
        with zipfile.ZipFile(archive,'a') as z:
            with self.assertWarns(UserWarning):z.writestr('data/one.wav',b'duplicate')
        with self.assertRaisesRegex(ValueError,'duplicate ZIP'):target.zip_metadata(archive)

    def test_cli_automatically_binds_existing_data_zip(self):
        self.archive()
        entry=ROOT/'code/RSmol/prepare_mmau_pro_mcq_manifest.py'
        result=subprocess.run([sys.executable,'-B',str(entry),'prepare','--dataset-dir',str(self.root)],capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIsNotNone(self.manifest()['source_zip'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
