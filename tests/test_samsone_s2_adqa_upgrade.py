"""Real parent producer + full 3000/1000 replacement, standard library only."""
from collections import Counter
import contextlib
import copy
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code/RSmol'), str(ROOT/'tests')]
from mizar_s3_data_prepare.io_utils import canonical, digest, iter_rows, sha256_file, write_json
from samsone_s2_data_prepare.prepare import verify_dataset as verify_parent
from samsone_s2_adqa_upgrade import prepare as impl
from samsone_s2_adqa_upgrade.schema import adapt_adqa, canonical_location, validate_adqa
from test_samsone_s2_data_prepare import Fixture as ParentFixture, s2_row
from test_mizar_s3_data_prepare import annotation


def stamps(folder):
    return {p.relative_to(folder).as_posix(): (sha256_file(p), p.stat().st_mtime_ns)
            for p in folder.rglob('*') if p.is_file()}


def reseal(folder, name):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    manifest['files'][name] = dict(bytes=(folder/name).stat().st_size, sha256=sha256_file(folder/name))
    manifest.pop('seal_sha256')
    manifest['seal_sha256'] = digest(manifest)
    write_json(folder/'manifest.json', manifest)


class UpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='s2-adqa-suite-', dir=os.environ.get('RSMOL_TEST_TMPDIR'))
        cls.base = Path(cls.temp.name)
        pf = ParentFixture(cls.base)
        cls.annotations = []
        pf.rows = [s2_row('strong-first', 'AudioCaps', '42')]
        for i in range(1200):
            if i == 600:
                pf.rows.append(s2_row('strong-middle', 'AudioCaps', '42'))
            pf.rows.append(s2_row(f'avqa-{i:04}', source_id=f'avqa_train_{10000+i:08}'))
            raw = annotation(10000+i)
            raw['question_relation'] = 'Sound' if i < 100 else 'Both'
            cls.annotations.append(raw)
        pf.rows.append(s2_row('strong-last', 'AudioCaps', '42'))
        pf.annotations = cls.annotations
        pf.save()
        pf.run()
        cls.parent, cls.old_audio = pf.output, {pf.avwav.resolve(), pf.mcqwav.resolve()}
        assert verify_parent(cls.parent, check_audio=False)['rows'] == 1203
        cls.adqa_rows = []
        variants = [(['same', 'same', 'Other', 'four'], 'same'),
                    (['', 'Entered', 'Did not enter'], 'Entered'),
                    (['A♭', 'A', 'A#', 'B', 'C'], 'A♭'),
                    (['yes', 'no'], 'no'),
                    (['red', 'Blue', 'blue', 'yellow'], 'blue')]
        for i in range(3000):
            choices, answer = variants[i % len(variants)]
            cls.adqa_rows.append(dict(id=f'eval_{i+1:04}', audio_path='eval_audios/shared.wav',
                question_text=f'What sound is heard {i}?', multi_choice=choices, answer=answer,
                extra={'original': ['É', i]}))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='case-', dir=self.base)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'old sealed S2'
        shutil.copytree(self.parent, self.source)
        self.adqa = self.root/'ADQA'
        (self.adqa/'eval_audios').mkdir(parents=True)
        # Intentionally opaque nonempty bytes: stat-only must accept without decoding.
        (self.adqa/'eval_audios/shared.wav').write_bytes(b'not decodable audio: stat only')
        impl.jsonl(self.adqa/'eval.jsonl', self.adqa_rows)
        self.ann = self.root/'AVQA metadata.jsonl'
        impl.jsonl(self.ann, self.annotations)
        self.output = self.root/'new v3'

    def run_upgrade(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return impl.execute(self.source, self.adqa, self.ann, self.output, **kwargs)

    def context(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return impl.context(self.source, self.adqa, self.ann, kwargs.get('seed', 1234))

    def alter_parent_selection(self, change):
        items = list(iter_rows(self.source/'selection.jsonl'))
        for x in items:
            change(x)
        impl.jsonl(self.source/'selection.jsonl', items)
        reseal(self.source, 'selection.jsonl')

    def test_full_pipeline_preserves_parent_and_exact_original_row_positions(self):
        before = stamps(self.source)
        audio_before = {p: (sha256_file(p), p.stat().st_mtime_ns) for p in self.old_audio}
        originals = list(iter_rows(self.source/'train.json'))
        result = self.run_upgrade()
        rows = list(iter_rows(self.output/'train.json'))
        self.assertEqual(result['rows'], 1203)
        self.assertEqual(Counter(r['source_dataset'] for r in rows), {'AudioCaps':3,'AVQA':200,'ADQA':1000})
        changes = [i for i,(a,b) in enumerate(zip(originals,rows)) if a != b]
        self.assertEqual(len(changes), 1000)
        self.assertTrue(all(originals[i]['source'] == 'avqa' for i in changes))
        pairs = list(iter_rows(self.output/'replacement_pairs.jsonl'))
        self.assertEqual(changes, [p['row_index'] for p in pairs])
        self.assertTrue(all(p['avqa']['relation'] == 'both' for p in pairs))
        self.assertEqual(before, stamps(self.source))
        self.assertEqual(audio_before, {p: (sha256_file(p),p.stat().st_mtime_ns) for p in self.old_audio})
        report = json.loads((self.output/'dataset_report.json').read_text())
        self.assertFalse(report['audio_content_read'])
        self.assertFalse(report['training_loader_integrated'])

    def test_unlabelled_fallback_only_when_saved_and_original_labels_absent(self):
        self.alter_parent_selection(lambda x: x['evidence'].pop('question_relation', None))
        annotations = copy.deepcopy(self.annotations)
        for r in annotations:
            r.pop('question_relation')
        impl.jsonl(self.ann, annotations)
        self.run_upgrade()
        report = json.loads((self.output/'dataset_report.json').read_text())
        self.assertEqual(report['labels']['mode'], 'all_avqa_no_labels')
        self.assertEqual(report['labels']['candidate_rows'], 1200)

    def test_missing_saved_labels_recovered_by_exact_original_id(self):
        self.alter_parent_selection(lambda x: x['evidence'].pop('question_relation', None))
        ctx = self.context()
        self.assertEqual(len(ctx['pool']), 1100)
        self.assertTrue(all(x['label_source'] == 'original_annotation' for x in ctx['pool']))

    def test_partial_labels_never_replace_unknown_or_sound(self):
        self.ann.unlink()
        self.alter_parent_selection(lambda x: x['evidence'].pop('question_relation', None)
                                    if x['sample_key'] == 'avqa-0100' else None)
        ctx = self.context()
        self.assertEqual(ctx['labels']['relation_counts'], {'sound':100,'both':1099,'unknown':1})
        self.assertNotIn('avqa-0100', {x['sample_key'] for x in ctx['pool']})

    def test_insufficient_both_fails_without_sound_top_up(self):
        anns = copy.deepcopy(self.annotations)
        for r in anns:
            r['question_relation'] = 'Sound'
        impl.jsonl(self.ann, anns)
        self.alter_parent_selection(lambda x: x['evidence'].update(question_relation='Sound') if x['sample_key'].startswith('avqa') else None)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            self.run_upgrade()
        self.assertFalse(self.output.exists())

    def test_conflicting_saved_and_original_label_rejected(self):
        anns = copy.deepcopy(self.annotations)
        anns[0]['question_relation'] = 'Both'
        impl.jsonl(self.ann, anns)
        with self.assertRaisesRegex(ValueError, 'label conflict'):
            self.run_upgrade()

    def test_original_options_gold_and_duplicate_annotation_id_rejected(self):
        for mode in ('options', 'duplicate'):
            with self.subTest(mode=mode):
                anns = copy.deepcopy(self.annotations)
                if mode == 'options':
                    anns[0]['multi_choice'] = list(reversed(anns[0]['multi_choice']))
                else:
                    anns.append(copy.deepcopy(anns[0]))
                impl.jsonl(self.ann, anns)
                with self.assertRaises(ValueError):
                    self.run_upgrade()

    def test_unknown_label_and_unrelated_annotation_labels_do_not_enable_fallback(self):
        anns = copy.deepcopy(self.annotations)
        anns[0]['question_relation'] = 'Visual'
        impl.jsonl(self.ann, anns)
        with self.assertRaisesRegex(ValueError, 'non-audio'):
            self.run_upgrade()
        self.alter_parent_selection(lambda x: x['evidence'].pop('question_relation', None))
        for r in anns:
            r.pop('question_relation', None)
        extra = annotation(999999)
        anns.append(extra)
        impl.jsonl(self.ann, anns)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            self.run_upgrade()

    def test_original_variable_slots_unicode_multiple_gold_and_no_fake_audio_hash(self):
        self.run_upgrade()
        rows = [r for r in iter_rows(self.output/'train.json') if r['source'] == 'adqa']
        self.assertEqual({len(r['choices']) for r in rows}, {2,3,4,5})
        self.assertTrue(any(not all(r['option_valid_mask']) for r in rows))
        duplicate = next(r for r in rows if r['source_row_index'] % 5 == 0)
        self.assertEqual(duplicate['gold_option_indices'], [0,1])
        self.assertEqual(duplicate['answer'], 'a) same')
        exact = next(r for r in rows if r['source_row_index'] % 5 == 4)
        self.assertEqual(exact['gold_option_indices'], [1,2])
        self.assertEqual(exact['gold_option_index'], 2)
        for row in rows:
            self.assertNotIn('audio_identity', row)
            raw = row['original_metadata']
            self.assertEqual(row['choices'], raw['multi_choice'])
            self.assertEqual(raw, self.adqa_rows[row['source_row_index']])

    def test_adqa_metadata_errors_block_without_resampling(self):
        for mode in ('duplicate','gold','traversal','missing_row','blank_line'):
            rows = copy.deepcopy(self.adqa_rows)
            if mode == 'duplicate': rows[1]['id'] = rows[0]['id']
            if mode == 'gold': rows[1]['answer'] = 'absent'
            if mode == 'traversal': rows[1]['audio_path'] = '../outside.wav'
            if mode == 'missing_row': rows.pop()
            impl.jsonl(self.adqa/'eval.jsonl', rows)
            if mode == 'blank_line':
                with (self.adqa/'eval.jsonl').open('a') as out: out.write('\n')
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.run_upgrade()
            self.assertFalse(self.output.exists())

    def test_selected_missing_audio_fails_without_substitute(self):
        ctx = self.context()
        i, _ = ctx['selected'][0]
        rows = copy.deepcopy(self.adqa_rows)
        rows[i]['audio_path'] = 'eval_audios/missing.wav'
        impl.jsonl(self.adqa/'eval.jsonl', rows)
        with self.assertRaises(FileNotFoundError): self.run_upgrade()
        self.assertFalse(self.output.exists())
        self.assertTrue(list(self.root.glob('.new v3.building-*/failure.json')))

    def test_sampling_is_id_stable_independent_and_reproducible(self):
        rows = list(enumerate(self.adqa_rows))
        a = impl.rank_sample(rows,1234,'adqa_add',lambda x:x[1]['id'])
        b = impl.rank_sample(list(reversed(rows)),1234,'adqa_add',lambda x:x[1]['id'])
        c = impl.rank_sample(rows,1235,'adqa_add',lambda x:x[1]['id'])
        self.assertEqual(a,b)
        self.assertNotEqual({x[0] for x in a},{x[0] for x in c})
        self.run_upgrade()
        selected = list(iter_rows(self.output/'adqa_selected.jsonl'))
        remaining = list(iter_rows(self.output/'adqa_reference_remaining.jsonl'))
        self.assertEqual(len(selected),1000); self.assertEqual(len(remaining),2000)
        self.assertEqual({r['source_row_index'] for r in selected+remaining}, set(range(3000)))

    def test_reuse_verify_are_read_only_and_changed_seed_rejected(self):
        self.run_upgrade()
        before = stamps(self.output)
        self.run_upgrade(); self.run_upgrade(verify_only=True)
        self.assertEqual(before,stamps(self.output))
        with self.assertRaisesRegex(ValueError,'binding'): self.run_upgrade(seed=1235)
        self.assertEqual(before,stamps(self.output))

    def test_corrupted_artifact_and_resealed_wrong_row_rejected_without_overwrite(self):
        self.run_upgrade()
        train = self.output/'train.json'
        rows = list(iter_rows(train)); rows[0]['answer'] = 'changed StrongAC'
        write_json(train,rows)
        before = stamps(self.output)
        with self.assertRaisesRegex(ValueError,'artifact changed'): self.run_upgrade()
        self.assertEqual(before,stamps(self.output))
        reseal(self.output,'train.json')
        with self.assertRaisesRegex(ValueError,'row/order'): self.run_upgrade()

    def test_resealed_split_and_report_tampering_rejected(self):
        self.run_upgrade()
        report_path = self.output/'dataset_report.json'
        report = json.loads(report_path.read_text()); report['added_adqa'] = 999
        write_json(report_path, report); reseal(self.output,'dataset_report.json')
        with self.assertRaisesRegex(ValueError,'counts/report'): self.run_upgrade()
        report['added_adqa'] = 1000
        write_json(report_path, report); reseal(self.output,'dataset_report.json')
        rows = list(iter_rows(self.output/'adqa_selected.jsonl')); rows.reverse()
        impl.jsonl(self.output/'adqa_selected.jsonl',rows); reseal(self.output,'adqa_selected.jsonl')
        with self.assertRaisesRegex(ValueError,'partition'): self.run_upgrade()

    def test_input_output_overlap_unknown_output_and_lock_refused(self):
        for target in (self.source,self.source/'nested',self.adqa,self.root):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError,'overlaps'):
                impl.execute(self.source,self.adqa,self.ann,target)
        self.output.mkdir(); (self.output/'user.txt').write_text('keep')
        with self.assertRaises(FileNotFoundError): self.run_upgrade()
        self.assertEqual((self.output/'user.txt').read_text(),'keep')
        lock = self.output.with_name(self.output.name+'.lock'); lock.write_text('other process')
        with self.assertRaises(FileExistsError): self.run_upgrade()
        self.assertEqual(lock.read_text(),'other process')

    def test_publish_failure_retains_diagnostics_new_retry_and_input_changes_block(self):
        with patch.object(impl,'publish',side_effect=RuntimeError('interrupted before publish')):
            with self.assertRaisesRegex(RuntimeError,'interrupted'): self.run_upgrade()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name(self.output.name+'.lock').exists())
        self.run_upgrade()
        self.assertTrue((self.output/'manifest.json').is_file())

    def test_metadata_changed_during_build_prevents_publication(self):
        original = impl.products
        def changed(*args,**kwargs):
            value = original(*args,**kwargs)
            with (self.adqa/'eval.jsonl').open('a') as stream: stream.write('\n')
            return value
        with patch.object(impl,'products',side_effect=changed), self.assertRaisesRegex(ValueError,'changed'):
            self.run_upgrade()
        self.assertFalse(self.output.exists())

    def test_stat_only_never_opens_audio_or_restats_old_audio(self):
        original_open, original_stat = Path.open, Path.stat
        def safe_open(path,*args,**kwargs):
            if path.suffix == '.wav': raise AssertionError('audio content read')
            return original_open(path,*args,**kwargs)
        def safe_stat(path,*args,**kwargs):
            if path.absolute() in self.old_audio: raise AssertionError('old audio stat scan')
            return original_stat(path,*args,**kwargs)
        with patch.object(Path,'open',safe_open), patch.object(Path,'stat',safe_stat):
            self.run_upgrade(); self.run_upgrade(verify_only=True)

    def test_saved_stat_size_changes_fail_and_mount_alias_is_narrow(self):
        self.run_upgrade()
        (self.adqa/'eval_audios/shared.wav').write_bytes(b'changed size')
        with self.assertRaisesRegex(ValueError,'expected'): self.run_upgrade()
        self.assertEqual(canonical_location('/mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/x'),
                         '/hpc_stor03/sjtu_home/jinwei.zhang/data/x')
        self.assertEqual(canonical_location('/other/data/x'), '/other/data/x')

    def test_actual_isolated_cli_forbids_ml_audio_imports_reads_and_submissions(self):
        code = r'''
import builtins, pathlib, runpy, sys
sys.path.insert(0, sys.argv.pop(1))
original_import=builtins.__import__
forbidden={'torch','torchaudio','soundfile','numpy','transformers','tokenizers','pyarrow','openai','samsone','samsone_stage1'}
def guarded(name,*a,**kw):
    if name.split('.')[0] in forbidden: raise AssertionError('forbidden import '+name)
    return original_import(name,*a,**kw)
builtins.__import__=guarded
original_open=pathlib.Path.open
def safe_open(path,*a,**kw):
    if path.suffix=='.wav': raise AssertionError('audio read')
    return original_open(path,*a,**kw)
pathlib.Path.open=safe_open
import subprocess
def no_submit(*a,**kw): raise AssertionError('scheduler subprocess forbidden')
subprocess.Popen=no_submit
sys.argv=['prepare']+sys.argv[1:]
runpy.run_module('samsone_s2_adqa_upgrade',run_name='__main__')
'''
        args = ['--source-dir',str(self.source),'--adqa-root',str(self.adqa),
                '--avqa-metadata',str(self.ann),'--output-dir',str(self.output)]
        cmd = [sys.executable,'-I','-S','-B','-c',code,str(ROOT/'code/RSmol'),*args]
        for flags,event in ((['--check-args'],'CHECK_ARGS'),([], 'S2_ADQA_UPGRADE_READY'),(['--verify-only'],'S2_ADQA_UPGRADE_VERIFIED')):
            result = subprocess.run(cmd+flags,capture_output=True,text=True,encoding='utf-8',cwd=ROOT)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn(event,result.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
