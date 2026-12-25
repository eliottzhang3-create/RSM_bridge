"""Independent CPU rescore of one completed model-task directory."""
import argparse
import json
from pathlib import Path
from . import scoring,storage


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-output-dir',type=Path,required=True)
    p.add_argument('--evaluation-script',type=Path)
    a=p.parse_args(argv)
    with storage.output_lock(a.source_output_dir):result=scoring.rescore(a.source_output_dir,a.evaluation_script)
    print(json.dumps(result,ensure_ascii=False));return int(result['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
