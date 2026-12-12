from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
old=(ROOT/'tests/test_samsone356m_logitnorm_eval.py').read_text()
s=old[:old.index('class Restoration(')]
s=s.replace('samsone356m_logitnorm_eval','samsone356m_logitnorm_multistep_eval')
s=s.replace('def actual_payload(wrapped,init_sha=contract.RELEASED_SHA256):','def actual_payload(wrapped,init_sha=contract.RELEASED_SHA256,step=12789):')
s=s.replace('checkpoint.payload(wrapped,optimizer,c,12789,[],','checkpoint.payload(wrapped,optimizer,c,step,[],')
s=s.replace('data.AdmissionError','data.adqa_data.AdmissionError')
(ROOT/'tests/test_samsone356m_logitnorm_multistep_eval.py').write_text(s,encoding='utf8',newline='\n')
s=(ROOT/'tests/validate_samsone356m_logitnorm_eval.py').read_text().replace('samsone356m_logitnorm_eval','samsone356m_logitnorm_multistep_eval')
s=s.replace('Actual schema101 model-only restoration;', 'Both step8526 and step12789 schema101 model-only restoration;')
s=s.replace('full MMAU1000 and MMAR1000 official scoring', 'four full8000 MMAU/MMAR/ADQA unchanged scoring')
(ROOT/'tests/validate_samsone356m_logitnorm_multistep_eval.py').write_text(s,encoding='utf8',newline='\n')
print('Prepared numerical controls and validation launcher.')
