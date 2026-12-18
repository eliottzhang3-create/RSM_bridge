"""Offline CPU/Gloo checks; production checkpoints/audio/CUDA remain remote-only."""
import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("loop","nonloop","both"),default="both")
    p.add_argument("--dependency-dir",type=Path,action="append",default=[])
    p.add_argument("--test",action="append")
    p.add_argument("--skip-delivery",action="store_true",help="development checks only; not delivery PASS")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT/"tests"),str(ROOT/"code/RSmol")]
    sys.path.extend(str(x.resolve()) for x in args.dependency_dir)
    spec = importlib.util.spec_from_file_location("code",Path(sysconfig.get_path("stdlib"))/"code.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules["code"] = module
    find = importlib.util.find_spec
    with patch("importlib.util.find_spec",lambda name,*a,**kw:None if name=="torchaudio.lib._torchaudio" else find(name,*a,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    arms = ("loop","nonloop") if args.arm=="both" else (args.arm,)
    contracts = {arm:importlib.import_module("samsone_spri_"+arm+"_sft.contract") for arm in arms}
    files = [*ROOT.glob("tests/*samsone_spri_sft*.py")]
    for arm,c in contracts.items():
        files.extend(c.PACKAGE.glob("*.py"))
        files.extend([c.PACKAGE/"run.sh",c.ROOT/("run_samsone_spri_"+arm+"_sft_3090.sh")])
    def hashes(): return {str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    before = hashes(); identities = {arm:c.code_identity() for arm,c in contracts.items()}
    suite = unittest.TestSuite()
    names = args.test or ["test_samsone_spri_sft."+("LoopSFT" if arm=="loop" else "NonloopSFT") for arm in arms]
    for name in names: suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    changed,missing,ignored,blocks_count = [],[],[],0
    for x in files:
        if x.suffix==".py": ast.parse(x.read_text(encoding="utf-8"),feature_version=(3,10))
    if not args.skip_delivery:
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name=="nt" else "bash"
        for arm,c in contracts.items():
            for x in (c.PACKAGE/"run.sh",c.ROOT/("run_samsone_spri_"+arm+"_sft_3090.sh")):
                subprocess.run([bash,"-n",str(x)],check=True)
            blocks = re.findall(r"```bash\n(.*?)```",(c.PACKAGE/"README.md").read_text(encoding="utf-8"),re.S)
            blocks_count += len(blocks)
            for block in blocks: subprocess.run([bash,"-n"],input=block,text=True,check=True)
            entries = (c.PACKAGE/"sync_files.txt").read_text().splitlines()
            missing.extend(x for x in entries if not (ROOT/x).is_file())
            check = subprocess.run(["git","check-ignore","--stdin"],input="\n".join(entries)+"\n",text=True,capture_output=True)
            if check.returncode != 1 or check.stdout: ignored.append(check.stdout or check.stderr)
    for arm,c in contracts.items():
        protected = json.loads((c.PACKAGE/"parent_sources.json").read_text())["protected_sha256"]
        changed.extend(x for x,h in protected.items() if hashlib.sha256((ROOT/x).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h)
    stable = before==hashes() and all(c.code_identity()==identities[arm] for arm,c in contracts.items())
    passed = result.wasSuccessful() and not result.skipped and not changed and not missing and not ignored and stable
    report = {"status":("PASS_LOCAL_CPU_DEVELOPMENT" if args.skip_delivery else "PASS_LOCAL_CPU") if passed else "FAILED",
        "arms":list(arms), "tests":result.testsRun,"skipped":len(result.skipped),"seconds":round(time.monotonic()-started,3),
        "failures":[{"test":str(t),"traceback":v} for t,v in result.errors+result.failures],
        "source_stable_during_tests":stable,"protected_changed":changed,"missing":missing,"ignored":ignored,
        "readme_bash_blocks":blocks_count,"code_identity":identities,"source_raw_sha256":before,
        "geometry":{arm:c.geometry(272824) for arm,c in contracts.items()},
        "versions":{"python":sys.version,"torch":str(torch.__version__),"transformers":transformers.__version__,
                    "soundfile":soundfile.__version__,"torchaudio":torchaudio.__version__},
        "scope":"tiny native30/34111 real tokenizer/WAV and sealed S2; model-only source metadata fixture; actual production loss/trainer/DDP on CPU; test-only torchaudio ABI adapter",
        "production_checkpoints":"REMOTE_ONLY_NOT_RUN","production_audio":"REMOTE_ONLY_NOT_RUN","CUDA_NCCL":"NOT_RUN","vc_submission":"NOT_RUN"}
    output = ROOT/("audit_reports/samsone_spri_"+args.arm+"_sft_validation.json")
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({k:report[k] for k in ("status","arms","tests","skipped","seconds","protected_changed")}),flush=True)
    return int(not passed)


if __name__ == "__main__": raise SystemExit(main())
