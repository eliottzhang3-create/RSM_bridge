"""CPU-only recomputation from complete saved outputs. No model/audio assets needed."""
import json
from samsone_stage1 import common
from . import arguments, results


def analyze(directory):
    report, details = results.summarize(directory)
    destination = results.write(directory, report, details)
    from .plot import render
    plots = render(destination, report)
    final = dict(report, plots=plots, status='PASS' if plots['status']=='PASS' else 'PASS_NUMERIC_PLOTS_UNAVAILABLE')
    common.write_json(destination/'analysis_report.json', final)
    return final


def main(argv=None):
    a = arguments.parse(argv)
    report = analyze(a.output_dir)
    print(json.dumps(dict(status=report['status'],output_dir=str(a.output_dir/'analysis'),plots=report['plots'])))
    return 0 if report['status']=='PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
