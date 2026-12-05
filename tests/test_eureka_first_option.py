"""Standalone rescoring uses only saved rows and Python's standard library."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'code/RSmol/scripts/rescore_eureka_first_option.py'
spec=importlib.util.spec_from_file_location('eureka_first_option',SCRIPT)
scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)

class FirstOptionTests(unittest.TestCase):
    def test_normalized_leading_label_and_common_headings(self):
        for text in ('B','b) text','(B) text','[b]','Ｂ．正文','**B**. text','`B`',
                     'Answer: B','The correct option is B.','Option: (B)','答案是：Ｂ','- B. text'):
            self.assertEqual(scorer.first_option(text)[0],'b',text)
        for text in ('','Because the sound is b','Blue sound','The sound is a bell','<think>B</think> A'):
            self.assertIsNone(scorer.first_option(text)[0],text)

    def test_first_option_wins_even_when_later_option_differs_or_first_is_invalid(self):
        self.assertEqual(scorer.first_option('B or A')[0],'b')
        self.assertEqual(scorer.first_option('D. wrong\nA. right')[0],'d')
        self.assertEqual(scorer.first_option('Z, then B')[0],'z')

    def test_gold_uses_original_slots_and_rejects_ambiguity(self):
        self.assertEqual(scorer.gold_option(' BLUE ',['Red','','Blue'])[0],2)
        self.assertEqual(scorer.gold_option('B',['Red','Blue'])[0],1)
        self.assertEqual(scorer.gold_option('b) Blue',['Red','Blue'])[0],1)
        self.assertEqual(scorer.gold_option('B',['B','Other'])[0],0)
        self.assertIsNone(scorer.gold_option('Red',['Red','red'])[0])
        self.assertIsNone(scorer.gold_option('b) Red',['Red','Blue'])[0])
        self.assertIsNone(scorer.gold_option('B',['Red','','Blue'])[0])

    def fixture(self,root,task,n=1000):
        path=root/task/'raw_generations.jsonl';path.parent.mkdir(parents=True)
        options=['Red','','Blue'] if task=='mmar' else ['Red','Blue']
        texts=('A','b) Red','Answer: A. Definitely not Blue.','Blue')
        with path.open('w',encoding='utf-8') as f:
            for i in range(n):
                row=dict(row_index=i,sample=dict(id=f'{task}:{i}',row_index=i,choices=options,answer='Red',
                    prompt='irrelevant'),generation={'generated_text':texts[i%4]})
                f.write(json.dumps(row)+'\n')
        return path

    def test_both1000_full_denominator_and_text_is_never_scored(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for task in ('mmau','mmar'):
                path=self.fixture(root,task)
                report,rows=scorer.score_file(path,task)
                self.assertEqual(report['total'],1000)
                self.assertEqual(report['correct'],500)
                self.assertEqual(report['accuracy_percent'],50.)
                self.assertTrue(rows[2]['correct'])  # Distractor text after A is ignored.
                self.assertFalse(rows[1]['correct'])  # Text Red cannot rescue label B.
                self.assertEqual(report['unparseable_predictions'],250)
                self.assertEqual(report['empty_slot_predictions'],250 if task=='mmar' else 0)

    def test_invalid_first_slot_and_unmapped_gold_remain_in_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.fixture(Path(folder),'mmar',4)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            for row,text in zip(rows,('Z A','B A','','C')):row['generation']['generated_text']=text
            rows[-1]['sample']['answer']='unmapped answer'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            report,_=scorer.score_file(path,'mmar',4)
            self.assertEqual(report['correct'],0);self.assertEqual(report['total'],4)
            self.assertEqual(report['out_of_range_predictions'],1)
            self.assertEqual(report['empty_slot_predictions'],1)
            self.assertEqual(report['unparseable_predictions'],1)
            self.assertEqual(report['unmapped_gold'],1)

    def test_bad_json_duplicate_or_incomplete_coverage_fail_without_repairing_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.fixture(Path(folder),'mmau',4)
            with self.assertRaises(ValueError):scorer.score_file(path,'mmau')
            text=path.read_text();path.write_text(text+'{partial')
            with self.assertRaises(ValueError):scorer.score_file(path,'mmau',4)
            self.assertEqual(path.read_text(),text+'{partial')
            rows=[json.loads(line) for line in text.splitlines()];rows[1]['sample']['id']=rows[0]['sample']['id']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):scorer.score_file(path,'mmau',4)

    def test_fresh_cpu_cli_blocks_model_imports_and_preserves_official_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for task in ('mmau','mmar'):
                self.fixture(root,task)
                for name in ('official_evaluation.txt','evaluation_report.json','run_config.json'):
                    (root/task/name).write_text('original must remain unchanged')
            before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
            code=('import runpy,sys; '
                  "guard=type('Guard',(),{'find_spec':lambda self,name,*a,**k: "
                  "(_ for _ in ()).throw(AssertionError('model import forbidden')) "
                  "if name.split('.')[0] in ('torch','transformers','numpy','soundfile') else None}); "
                  'sys.meta_path.insert(0,guard()); '
                  "script=sys.argv[1]; sys.argv=sys.argv[1:]; runpy.run_path(script,run_name='__main__')")
            result=subprocess.run([sys.executable,'-I','-B','-c',code,str(SCRIPT),'--root',str(root)],
                capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('mmau: 500/1000 = 50.00%',result.stdout)
            self.assertIn('mmar: 500/1000 = 50.00%',result.stdout)
            for p,digest in before.items():self.assertEqual(hashlib.sha256(Path(p).read_bytes()).hexdigest(),digest)
            output=root/'first_option_scores_v1'
            summary=json.loads((output/'first_option_summary.json').read_text())
            self.assertEqual(summary['status'],'PASS')
            self.assertEqual(summary['benchmarks']['mmar']['accuracy_percent'],50.)
            self.assertEqual(len((output/'mmar_first_option_details.jsonl').read_text().splitlines()),1000)

if __name__=='__main__':unittest.main()
