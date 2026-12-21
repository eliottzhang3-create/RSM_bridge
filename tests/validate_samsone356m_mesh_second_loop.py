"""Run this machine's existing offline workspace validator; never submit remote jobs."""
import argparse
from pathlib import Path
import runpy
import sys

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--workspace',type=Path,default=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis'))
    a,remaining=p.parse_known_args()
    path=a.workspace/'validate_second_loop.py'
    if not path.is_file():p.error('specify the local result-analysis workspace containing validate_second_loop.py')
    sys.argv=[str(path),'--deployed',*remaining]
    runpy.run_path(str(path),run_name='__main__')
