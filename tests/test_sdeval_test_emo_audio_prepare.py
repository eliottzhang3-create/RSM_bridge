"""Actual WAV/TAR/Parquet integration with explicit SoundFile/FFmpeg fixtures.

No production audio, CUDA, or network. PyArrow and NumPy are real. The SoundFile
interface is a small independent PCM16/FLOAT RIFF reader/writer, FFmpeg supplies
an explicit stereo FP32 fixture. These are not a production codec validation.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO/'code/RSmol'
sys.path.insert(0, str(PACKAGE))
import audit_sdeval_test_emo as auditor
import prepare_sdeval_test_emo_audio as target


def wav(data, rate=48000, floating=False):
    samples = np.asarray(data)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    bits, encoding = (32, 3) if floating else (16, 1)
    pcm = samples.astype('<f4' if floating else '<i2').tobytes()
    fmt = struct.pack('<HHIIHH', encoding, channels, rate, rate*channels*bits//8, channels*bits//8, bits)
    return b'RIFF'+struct.pack('<I', 36+len(pcm))+b'WAVEfmt '+struct.pack('<I', 16)+fmt+b'data'+struct.pack('<I', len(pcm))+pcm


class SoundFileFixture(types.ModuleType):
    __version__ = 'explicit-RIFF-test-fixture'
    __libsndfile_version__ = 'not-libsndfile'
    def parse(self, source):
        data = source.getvalue() if isinstance(source, io.BytesIO) else Path(source).read_bytes()
        if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
            raise ValueError('not a fixture WAV; exercise FFmpeg M4A branch')
        position, fmt, pcm = 12, None, None
        while position+8 <= len(data):
            kind, size = data[position:position+4], struct.unpack_from('<I', data, position+4)[0]
            chunk = data[position+8:position+8+size]
            if kind == b'fmt ':
                fmt = struct.unpack_from('<HHIIHH', chunk)
            if kind == b'data':
                pcm = chunk
            position += 8+size+(size%2)
        encoding, channels, rate, _, _, bits = fmt
        if encoding == 3 and bits == 32:
            array = np.frombuffer(pcm, dtype='<f4').copy()
            subtype = 'FLOAT'
        elif encoding == 1 and bits == 16:
            array = np.frombuffer(pcm, dtype='<i2').astype('float32')/32768
            subtype = 'PCM_16'
        else:
            raise ValueError('unsupported fixture WAV')
        return array.reshape(-1, channels), rate, subtype
    def read(self, source, **kwargs):
        a, rate, _ = self.parse(source)
        return a, rate
    def info(self, source):
        a, rate, subtype = self.parse(source)
        return types.SimpleNamespace(format='WAV', subtype=subtype, samplerate=rate, channels=a.shape[1], frames=a.shape[0])
    def write(self, path, data, samplerate, **kwargs):
        assert kwargs == dict(format='WAV', subtype='FLOAT', endian='LITTLE')
        Path(path).write_bytes(wav(data, samplerate, floating=True))


STEREO = np.array([[.1, -.2], [.3, .4], [-.5, .6], [1.2, -1.1]]*800, dtype='<f4')


def decoder_fixture(command, **kwargs):
    if '-version' in command:
        return types.SimpleNamespace(stdout=b'explicit-decoder-fixture-v1\n', returncode=0)
    if '-show_streams' in command:
        if Path(command[-1]).read_bytes() != b'M4A-TEST-CODEC-FIXTURE':
            raise ValueError('unexpected encoded M4A fixture')
        result = dict(streams=[dict(codec_type='audio', sample_rate='48000', channels=2,
                                   duration=str(len(STEREO)/48000), codec_name='fixture-aac')])
        return types.SimpleNamespace(stdout=json.dumps(result).encode(), returncode=0)
    if not ('-ar' not in command and '-ac' not in command and '-af' not in command):
        raise AssertionError('conversion must not resample/downmix/normalize')
    return types.SimpleNamespace(stdout=STEREO.tobytes(), returncode=0)


class OrdinaryScratch:
    # Windows sandbox mkdtemp(mode0700) ACL workaround, for audit fixture only.
    def __init__(self, prefix, dir):
        self.path = Path(dir)/(prefix+uuid.uuid4().hex)
    def __enter__(self):
        self.path.mkdir()
        return str(self.path)
    def __exit__(self, *args):
        (self.path/'current_audio.m4a').unlink(missing_ok=True)
        self.path.rmdir()


class PreparationTests(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get('SDEVAL_TEST_TMP', tempfile.gettempdir())).resolve()
        self.home = base/('sdeval-conversion-fixture-'+uuid.uuid4().hex)
        self.home.mkdir(parents=True)
        self.root = self.home/'SDeval'
        for name in ('1/audios', '2', '3/MEAD/M005'):
            (self.root/name).mkdir(parents=True)
        self.output = self.root/'prepared/test_emo_audio_v1'
        self.audit = self.root/'audit_reports/passed'
        self.sf = SoundFileFixture('soundfile')
        self.patches = [patch.dict(sys.modules, {'soundfile':self.sf}),
                        patch.object(auditor.tempfile, 'TemporaryDirectory', OrdinaryScratch),
                        patch.object(target.shutil, 'which', side_effect=lambda c:c),
                        patch.object(target.subprocess, 'run', side_effect=decoder_fixture)]
        for item in self.patches:
            item.start()
        self.create_inputs()
        with redirect_stdout(io.StringIO()):
            report = auditor.run_audit(self.root, self.root/'test-emo.json', self.audit, expected=3)
        self.assertEqual(report['status'], 'AUDIT_READY')
        self.policy = dict(target.POLICY, rows=3, counts={'RAVDESS':1,'JL-Corpus':1,'MEAD':1},
                           metadata_sha256=target.file_sha(self.root/'test-emo.json'))
    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        resolved = self.home.resolve()
        base = Path(os.environ.get('SDEVAL_TEST_TMP', tempfile.gettempdir())).resolve()
        if resolved.parent != base or not resolved.name.startswith('sdeval-conversion-fixture-') or self.home.is_symlink():
            raise ValueError('unsafe fixture cleanup target')
        shutil.rmtree(resolved)
    def create_inputs(self):
        self.rav = self.root/'1/audios/03-01-04-02-01-01-01.wav'
        self.rav.write_bytes(wav(np.arange(4800, dtype='<i2')-2400))
        self.jlbytes = wav(np.arange(4400, dtype='<i2')-2200, rate=44100)
        self.parquet = self.root/'2/actual.parquet'
        pq.write_table(pa.Table.from_pylist([{'index':'female1_angry_2a_2',
            'audio':{'bytes':self.jlbytes, 'path':None}, 'audio_len':4400/44100}]), self.parquet)
        self.archive = self.root/'3/MEAD/M005/audio.tar'
        with tarfile.open(self.archive, 'w') as stream:
            member = tarfile.TarInfo('audio/disgusted/level_3/009.m4a')
            data = b'M4A-TEST-CODEC-FIXTURE'
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
        self.meta = []
        for i, path in enumerate(['RAVDESS-Speech/Actor_01/03-01-04-02-01-01-01.wav',
                'JL_corpus/female1_angry_2a_2.wav', 'MEAD/MEAD_wav/M005/audio/disgusted/level_3/009.wav']):
            self.meta.append(dict(utt_id=Path(path).stem, wav_path=path, transcript=f'Original statement {i}',
                info='sad', dataset_name=['RAVDESS-Speech','JL-Corpus','MEAD'][i],
                target=[dict(reply=f'Original reference {j}') for j in range(5)]))
        (self.root/'test-emo.json').write_text(json.dumps(self.meta), encoding='utf-8')
    def run_it(self):
        with redirect_stdout(io.StringIO()):
            return target.prepare(self.root, self.audit, self.output, policy=self.policy)
    def inputs(self):
        return [json.loads(line) for line in (self.output/'inputs.jsonl').read_text(encoding='utf-8').splitlines()]
    def change_summary(self, fn):
        path = self.audit/'summary.json'
        report = json.loads(path.read_text())
        fn(report)
        path.write_text(json.dumps(report))
    def test_real_parquet_tar_and_float_wav_exact_samples_source_unchanged(self):
        original = {str(p):p.read_bytes() for p in [self.rav,self.parquet,self.archive,self.root/'test-emo.json']}
        report = self.run_it()
        self.assertEqual(report['status'], 'AUDIO_READY')
        self.assertEqual(report['newly_materialized_audio_files'], 2)
        rows = self.inputs()
        self.assertEqual([r['row_index'] for r in rows], [0,1,2])
        self.assertEqual(rows[0]['prepared_audio']['storage'], 'source_root')
        self.assertEqual((self.output/rows[1]['prepared_audio']['path']).read_bytes(), self.jlbytes)
        decoded, rate = self.sf.read(self.output/rows[2]['prepared_audio']['path'])
        self.assertEqual(rate, 48000)
        self.assertEqual(decoded.shape, STEREO.shape)
        self.assertTrue(np.array_equal(decoded, STEREO))
        self.assertGreater(float(decoded.max()), 1.)  # no PCM16 clipping/quantization
        self.assertEqual(rows[2]['target'], self.meta[2]['target'])
        for path, data in original.items():
            self.assertEqual(Path(path).read_bytes(), data)
    def test_verify_uses_no_parquet_tar_or_ffmpeg(self):
        self.run_it()
        self.parquet.unlink()
        self.archive.unlink()
        with (patch.object(target, 'SourceReader', side_effect=AssertionError('source container forbidden')),
              patch.object(target.subprocess, 'run', side_effect=AssertionError('FFmpeg forbidden'))):
            report = target.verify(self.output, self.root, self.policy)
        self.assertEqual(report['status'], 'AUDIO_VERIFIED')
    def test_completed_run_reused_without_new_decode(self):
        self.run_it()
        with patch.object(target, 'decode', side_effect=AssertionError('new decode forbidden')):
            report = self.run_it()
        self.assertEqual(report['newly_processed_rows'], 0)
        self.assertEqual(report['newly_materialized_audio_files'], 0)
    def test_interruption_and_partial_journal_resume(self):
        original = target.append_journal
        def fail_on_second(path, row, binding):
            if row['row_index'] == 1:
                with path.open('ab') as stream:
                    stream.write(b'{"incomplete":')
                raise RuntimeError('explicit interruption after publishing JL')
            original(path, row, binding)
        with patch.object(target, 'append_journal', side_effect=fail_on_second):
            with self.assertRaisesRegex(RuntimeError, 'explicit interruption'):
                self.run_it()
        jl = self.output/'audio/JL-Corpus/000001.wav'
        before = jl.stat().st_mtime_ns
        report = self.run_it()
        self.assertEqual(report['reused_rows'], 1)
        self.assertEqual(report['newly_materialized_audio_files'], 1)
        self.assertEqual(jl.stat().st_mtime_ns, before)
        self.assertTrue(list(self.output.glob('progress.jsonl.before-repair-*.bak')))
    def test_corrupt_complete_journal_row_rejected(self):
        original = target.append_journal
        def stop(path, row, binding):
            original(path,row,binding)
            raise RuntimeError('stop')
        with patch.object(target,'append_journal',side_effect=stop):
            with self.assertRaises(RuntimeError): self.run_it()
        with (self.output/'progress.jsonl').open('ab') as stream: stream.write(b'broken\n')
        with self.assertRaisesRegex(ValueError,'corrupt complete'): self.run_it()
    def test_changed_metadata_rejected(self):
        (self.root/'test-emo.json').write_bytes(b'[]')
        with self.assertRaisesRegex(ValueError, 'content differs'): self.run_it()
    def test_nonready_audit_rejected(self):
        self.change_summary(lambda x:x.update(status='REVIEW_REQUIRED'))
        with self.assertRaisesRegex(ValueError, 'completed approved'): self.run_it()
    def test_wrong_source_counts_rejected(self):
        self.change_summary(lambda x:x.update(passed_by_source={'RAVDESS':3}))
        with self.assertRaisesRegex(ValueError, 'counts'): self.run_it()
    def test_audit_records_sha_mismatch_rejected(self):
        with (self.audit/'records.jsonl').open('ab') as stream: stream.write(b'{}\n')
        with self.assertRaisesRegex(ValueError, 'content differs'): self.run_it()
    def test_changed_source_container_stat_rejected(self):
        self.archive.write_bytes(self.archive.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError, 'size/mtime changed'): self.run_it()
    def test_same_stat_changed_rav_bytes_rejected(self):
        before = self.rav.stat()
        data = bytearray(self.rav.read_bytes()); data[-1] ^= 1; self.rav.write_bytes(data)
        os.utime(self.rav, ns=(before.st_atime_ns,before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, 'encoded audio bytes differ'): self.run_it()
    def test_decoder_version_change_rejected(self):
        self.change_summary(lambda x:x['dependencies'].update(ffmpeg='different version'))
        with self.assertRaisesRegex(ValueError, 'version differs'): self.run_it()
    def test_decoded_sample_change_rejected(self):
        original = decoder_fixture
        def different(command, **kwargs):
            result = original(command, **kwargs)
            if 'pipe:1' in command:
                a = STEREO.copy(); a[0,0] += .01
                return types.SimpleNamespace(stdout=a.tobytes(),returncode=0)
            return result
        with patch.object(target.subprocess,'run',side_effect=different):
            with self.assertRaisesRegex(ValueError,'decoded samples'): self.run_it()
    def test_prepared_file_tamper_rejected(self):
        self.run_it()
        path = self.output/self.inputs()[2]['prepared_audio']['path']
        data = bytearray(path.read_bytes()); data[-1] ^= 1; path.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'encoded audio changed'):
            target.verify(self.output,self.root,self.policy)
    def test_nonempty_unknown_output_refused(self):
        self.output.mkdir(parents=True)
        (self.output/'unrelated.txt').write_text('user file')
        with self.assertRaisesRegex(ValueError,'nonempty output'): self.run_it()
    def test_output_inside_source_refused(self):
        with self.assertRaisesRegex(ValueError,'overlaps'):
            target.prepare(self.root,self.audit,self.root/'3/unsafe',policy=self.policy)
    def test_locator_wrong_mead_level_rejected(self):
        records = self.audit/'records.jsonl'
        rows = [json.loads(x) for x in records.read_text().splitlines()]
        rows[2]['locator']['member'] = 'audio/disgusted/level_2/009.m4a'
        records.write_bytes(b''.join(target.canonical(x)+b'\n' for x in rows))
        self.change_summary(lambda x:x.update(records_sha256=target.file_sha(records)))
        with self.assertRaisesRegex(ValueError,'intensity/clip'): self.run_it()
    def test_source_root_relocation_portable(self):
        original = self.root
        moved = self.home/'different_mount_spelling'
        self.root.rename(moved)
        self.root = moved
        self.audit = self.root/'audit_reports/passed'
        self.output = self.root/'prepared/test_emo_audio_v1'
        report = self.run_it()
        self.assertEqual(report['status'],'AUDIO_READY')
        self.assertNotIn(str(original), (self.output/'inputs.jsonl').read_text())
    def test_no_ml_or_network_in_preview(self):
        with (patch.object(target,'validate_inputs',side_effect=AssertionError('assets forbidden')),
              patch.object(target,'load_dependencies',side_effect=AssertionError('imports forbidden')),
              redirect_stdout(io.StringIO())):
            self.assertEqual(target.main(['--check-args']),0)
    def test_output_lock_rejects_second_writer(self):
        self.output.mkdir(parents=True)
        with target.output_lock(self.output):
            with self.assertRaises(OSError):
                with target.output_lock(self.output):
                    self.fail('second writer acquired active lock')
    def test_same_stat_changed_jl_audio_bytes_rejected(self):
        before = self.parquet.stat()
        item = pq.read_table(self.parquet).to_pylist()[0]
        audio = bytearray(item['audio']['bytes']); audio[-1] ^= 1
        item['audio']['bytes'] = bytes(audio)
        pq.write_table(pa.Table.from_pylist([item]),self.parquet)
        # Stat check is isolated here to exercise selected content SHA.
        with patch.object(target,'check_source_stats',return_value=None):
            with self.assertRaisesRegex(ValueError,'encoded audio bytes differ'): self.run_it()
    def test_invalid_orphan_file_is_not_overwritten(self):
        original = target.append_journal
        def stop_after_first(path, row, binding):
            original(path,row,binding)
            raise RuntimeError('stop')
        with patch.object(target,'append_journal',side_effect=stop_after_first):
            with self.assertRaises(RuntimeError): self.run_it()
        folder = self.output/'audio/JL-Corpus'
        folder.mkdir(parents=True)
        orphan = folder/'000001.wav'
        orphan.write_bytes(b'corrupt orphan output')
        with self.assertRaisesRegex(ValueError,'not a fixture WAV|encoding was altered'): self.run_it()
        self.assertEqual(orphan.read_bytes(),b'corrupt orphan output')
    def test_provenance_change_fails_verify(self):
        self.run_it()
        (self.output/'provenance/test-emo.json').write_bytes(b'[]')
        with self.assertRaisesRegex(ValueError,'provenance changed'):
            target.verify(self.output,self.root,self.policy)
    def test_full_1289_control_flow_and_counts(self):
        # Synthetic media for all 1289 entries; genuine Parquet and TAR IO.
        rows, jl = [], []
        def row(path, source):
            return dict(utt_id=PurePathStem(path),wav_path=path,transcript='Unchanged fixture statement',info='sad',
                dataset_name=source,target=[{'reply':'Fixture reference'} for _ in range(5)])
        self.rav.unlink()
        for i in range(80):
            stem = f'03-01-04-02-{i//40+1:02d}-{i%40+1:02d}-01'
            (self.rav.parent/(stem+'.wav')).write_bytes(wav(np.arange(480,dtype='<i2')-240))
            rows.append(row(f'RAVDESS-Speech/Actor_01/{stem}.wav','RAVDESS-Speech'))
        for i in range(384):
            stem = f'female1_angry_{i+1}a_1'
            jl.append({'index':stem,'audio':{'bytes':self.jlbytes,'path':None},'audio_len':4400/44100})
            rows.append(row('JL_corpus/'+stem+'.wav','JL-Corpus'))
        pq.write_table(pa.Table.from_pylist(jl),self.parquet,row_group_size=32)
        with tarfile.open(self.archive,'w') as stream:
            for i in range(825):
                clip = f'{i+1:04d}'
                member = tarfile.TarInfo('audio/disgusted/level_3/'+clip+'.m4a')
                data = b'M4A-TEST-CODEC-FIXTURE'; member.size=len(data)
                stream.addfile(member,io.BytesIO(data))
                rows.append(row('MEAD/MEAD_wav/M005/audio/disgusted/level_3/'+clip+'.wav','MEAD'))
        # MEAD utterance IDs need corpus coordinates to remain globally unique.
        for i, item in enumerate(rows):
            if i >= 464: item['utt_id']='M005_disgusted_level3_'+item['utt_id']
        (self.root/'test-emo.json').write_text(json.dumps(rows))
        self.audit = self.root/'audit_reports/full1289'
        with redirect_stdout(io.StringIO()):
            report=auditor.run_audit(self.root,self.root/'test-emo.json',self.audit)
        self.assertEqual(report['status'],'AUDIT_READY')
        self.policy=dict(target.POLICY,metadata_sha256=target.file_sha(self.root/'test-emo.json'))
        report=self.run_it()
        self.assertEqual(report['rows'],1289)
        self.assertEqual(report['counts'],target.COUNTS)
        self.assertEqual(report['newly_materialized_audio_files'],1209)
        self.assertEqual(len(list((self.output/'audio/MEAD').glob('*.wav'))),825)
        self.assertEqual(len(list((self.output/'audio/JL-Corpus').glob('*.wav'))),384)
        self.assertFalse((self.output/'audio/RAVDESS').exists())
        self.assertEqual([r['row_index'] for r in self.inputs()],list(range(1289)))


def PurePathStem(path):
    return Path(path).stem


if __name__ == '__main__':
    unittest.main(verbosity=2)
