"""Unchanged native catalog, regions, cyclic rotations and canonical donor plan."""
import json
from samsone356m_mesh_l1424_mechanisms.data import catalog,describe,rotations,audio_plan,verify_plan
from . import config
def prepare_plan(a,rows):
 path=a.audio_plan_json
 if path is None:
  candidate=a.prior24_root/'joint_mesh'/config.MODELS['l1424']['run']/'step-4264/audio_plan.json'
  if candidate.is_file():path=candidate
 plan=json.loads(path.read_text(encoding='utf-8')) if path else audio_plan(a,rows)
 verify_plan(rows,plan)
 if config.sha(plan)!=config.CANONICAL_PLAN_SHA:raise ValueError('audio plan differs from previous canonical MMAR experiment; do not silently repair/re-pair')
 return plan
