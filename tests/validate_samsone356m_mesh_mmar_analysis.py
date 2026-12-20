"""Validate the deployed code using this project's existing local analysis workspace."""
import argparse
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,default=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis'))
    a,remaining = p.parse_known_args()
    launcher = a.workspace/'validate_experiment.py'
    if not launcher.is_file():
        p.error('local workspace validator missing; specify --workspace')
    sys.argv = [str(launcher),'--deployed',*remaining]
    runpy.run_path(str(launcher),run_name='__main__')
