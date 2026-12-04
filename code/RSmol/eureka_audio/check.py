import json
from . import common, environment

def main():
    args = common.parser('CPU environment and Eureka asset check').parse_args()
    report = environment.preflight(args)
    if args.report:
        common.write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False))
    return int(report['status'] != 'READY_FOR_GPU')

if __name__ == '__main__':
    raise SystemExit(main())
