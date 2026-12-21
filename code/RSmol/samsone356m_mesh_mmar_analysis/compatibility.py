"""Read-only reuse of the exact completed v1 baseline after diagnostic repair."""
import ast
import hashlib
import json
from . import config

CHANGED_FILES = {'engine.py','worker.py','storage.py','config.py','pack.py','run.sh'}
ADDED_FILES = {'direct.py','compatibility.py','legacy_source_v1.json'}


def source_pair(mesh_identity,baseline_identity):
    """Accept identical collectors, or this one explicitly recorded revision.

    Never rewrite a completed baseline run_config/report/journal or its SHA.
    Changed model/front-end/tokenizer/metric dependencies cannot use this path.
    """
    left,right = mesh_identity['source_sha256'],baseline_identity['source_sha256']
    if left == right:
        return dict(status='IDENTICAL_SOURCE',mesh_source_sha256=left,baseline_source_sha256=right)
    recorded = json.loads((config.PACKAGE/'legacy_source_v1.json').read_text(encoding='utf-8'))
    current = config.source_manifest();old = recorded['source_manifest']
    if (config.sha(old) != recorded['source_sha256'] or right != recorded['source_sha256']
        or left != config.sha(current) or current['dependencies'] != old['dependencies']):
        raise ValueError('unregistered source revision; completed baseline reuse refused')
    before,after = old['collector'],current['collector']
    added = set(after)-set(before);deleted = set(before)-set(after)
    changed = {name for name in set(before)&set(after) if before[name] != after[name]}
    if deleted or not added.issubset(ADDED_FILES) or not changed.issubset(CHANGED_FILES):
        raise ValueError('changes exceed diagnostic/direct-execution compatibility scope: '+
                         repr(dict(added=sorted(added),deleted=sorted(deleted),changed=sorted(changed))))
    protocol = json.loads(json.dumps(config.protocol()))
    if protocol != recorded['protocol'] or mesh_identity['protocol'] != protocol or baseline_identity['protocol'] != protocol:
        raise ValueError('scientific protocol differs from recorded baseline')
    tree = ast.parse((config.PACKAGE/'engine.py').read_text(encoding='utf-8'))
    klass = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name == 'Engine')
    actual = {node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
              for node in klass.body if isinstance(node,ast.FunctionDef) and node.name in recorded['baseline_engine_ast']}
    if actual != recorded['baseline_engine_ast']:
        raise ValueError('baseline mathematical forward changed; reuse refused')
    return dict(status='RECORDED_DIAGNOSTIC_REVISION_COMPATIBLE',mesh_source_sha256=left,
        baseline_source_sha256=right,baseline_files_rewritten=False,baseline_rerun=False,
        changed_collector_files=sorted(changed),added_collector_files=sorted(added),
        unchanged_dependency_files=len(current['dependencies']),
        unchanged_baseline_forward_methods=sorted(actual),
        legacy_manifest_sha256=config.file_sha(config.PACKAGE/'legacy_source_v1.json'),
        scope='MeSH numeric diagnostics and direct execution; original baseline model/inputs/metrics unchanged')
