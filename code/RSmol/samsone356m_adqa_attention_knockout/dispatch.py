"""One user command per path; submit Original and full S2 as separate jobs."""
import argparse
from . import config,submit


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('intervention',choices=config.PATHS)
    p.add_argument('--model',choices=(*config.MODELS,'both'),default='both')
    a,rest=p.parse_known_args(argv)
    if a.model=='both' and any(x.split('=')[0] in ('--output-dir','--report','--checkpoint') for x in rest):
        p.error('per-model checkpoint/output-dir/report requires --model original or full_s2')
    codes=[]
    for model in config.MODELS if a.model=='both' else (a.model,):
        codes.append(submit.main([model,a.intervention,*rest]))
    return int(any(codes))


if __name__=='__main__':raise SystemExit(main())
