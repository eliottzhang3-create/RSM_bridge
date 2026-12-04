import json
from .arguments import parse
from .coordinator import reanalyze
def main():
    a=parse();result=reanalyze(a);print(json.dumps(result,ensure_ascii=False))
    return int(result['status'] not in ('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE','SELECTION_ONLY_PASS'))
if __name__=='__main__': raise SystemExit(main())
