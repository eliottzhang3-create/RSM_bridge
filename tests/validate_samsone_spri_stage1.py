"""Offline SPRI CPU/native30/Gloo verification; remote CUDA/production data not run."""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency-dir",type=Path,action="append",default=[])
    parser.add_argument("--test",action="append",help="specific unittest name; default entire new suite")
    parser.add_argument("--report-path",type=Path,default=ROOT/"audit_reports/samsone_spri_stage1_v4_validation.json")
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.path[:0]=[str(p.resolve()) for p in args.dependency_dir]+[str(ROOT/"tests"),str(ROOT/"code/RSmol")]
    spec=importlib.util.spec_from_file_location("code",Path(sysconfig.get_path("stdlib"))/"code.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules["code"]=module
    original=importlib.util.find_spec
    with patch("importlib.util.find_spec",lambda name,*a,**kw:None if name=="torchaudio.lib._torchaudio" else original(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    started=time.monotonic()
    from samsone_spri_stage1.contract import code_identity,RECIPE
    starting_identity=code_identity()
    suite=unittest.TestSuite()
    for name in args.test or ["test_samsone_spri_stage1"]:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    package=ROOT/"code/RSmol/samsone_spri_stage1"
    parent=json.loads((package/"parent_sources.json").read_text())
    protected=all(hashlib.sha256((package.parent/p).read_bytes()).hexdigest()==sha for p,sha in parent["sha256"].items())
    before=json.loads((ROOT/"audit_reports/samsone_spri_stage1_v4_before.json").read_text())
    protected_v4=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in before["protected_sha256"].items())
    for p in [*package.glob("*.py"),Path(__file__),*ROOT.glob("tests/*samsone_spri_stage1*.py")]:
        ast.parse(p.read_text(encoding="utf-8"),feature_version=(3,10))
    bash="C:/Program Files/Git/bin/bash.exe" if os.name=="nt" else "bash"
    for p in [package/"run.sh",package.parent/"run_samsone_spri_stage1_3090.sh"]:
        subprocess.run([bash,"-n",str(p)],check=True)
    import re
    blocks=re.findall(r"```bash\n(.*?)```",(package/"README.md").read_text(encoding="utf-8"),re.S)
    for block in blocks:subprocess.run([bash,"-n"],input=block,text=True,check=True)
    entries=(package/"sync_files.txt").read_text(encoding="utf-8").splitlines()
    missing=[p for p in entries if not (ROOT/p).is_file()]
    ignored=subprocess.run(["git","check-ignore","--stdin"],input="\n".join(entries)+"\n",text=True,capture_output=True)
    if missing or ignored.returncode!=1 or ignored.stdout:raise ValueError((missing,ignored.stdout,ignored.stderr))
    stable=starting_identity==code_identity()
    report={"status":"PASS_LOCAL_CPU" if result.wasSuccessful() and not result.skipped and protected and protected_v4 and stable else "FAILED",
            "tests":result.testsRun,"skipped":len(result.skipped),"seconds":round(time.monotonic()-started,2),
            "failures":[{"test":str(t),"traceback":v} for t,v in result.errors+result.failures],
            "protected_parent_unchanged":protected,"protected_producers_and_prior_training_unchanged":protected_v4,
            "protected_v4_file_count":len(before["protected_sha256"]),"tested_code_identity":code_identity(),"recipe":RECIPE,
            "source_stable_during_tests":stable,"delivery_checks":{"sync_paths":len(entries),"readme_bash_blocks":len(blocks),"python310_syntax":"PASS","bash_syntax":"PASS"},
            "versions":{"torch":str(torch.__version__),"transformers":transformers.__version__,"soundfile":soundfile.__version__},
            "scope":"real native30 width16/34111 vocab, production576/1536/30 meta inventory; full tokenizer and real WAV/16k preprocessing; sealed v2->v3->v4 six-view full-answer index and one-SVD artifact; >500 full CoT native forward, context overflow rejection without truncation, standalone v4 admission without audio stat/open, missing file-size resolution during staging; independent CE/.01 LB/z/gradient ratio references, plus two actual Gloo ranks with forced rank/micro-dependent sparse routes, GA and empty-rank tail; production train and bitwise model/AdamW boundary resume; old schema41 rejection; phaseA/B smoke exact state/RNG restore; staging bytes/capacity/owner; real Bash with conda/vc fixtures. Audio encoder/features are tiny fixtures. Local torchaudio ABI adapter is test-only.",
            "probe_regression":"reported 3.27e-5 drift passes; material prefix change and NaN/Inf fail; native30 integration and first-token argmax guard",
            "production_checkpoint":"REMOTE_ONLY_NOT_RUN","production_data":"REMOTE_ONLY_NOT_RUN","cuda_nccl":"NOT_RUN","vc_submission":"NOT_RUN"}
    output=args.report_path
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({k:report[k] for k in ("status","tests","skipped","seconds","protected_parent_unchanged")}))
    return int(report["status"]!="PASS_LOCAL_CPU")


if __name__=="__main__":raise SystemExit(main())
