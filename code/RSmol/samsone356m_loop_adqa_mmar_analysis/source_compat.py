"""One sealed admission-only repair can pair with its exact prior extraction.

    This does not accept arbitrary previous sources or relabel their outputs.
    All 423 other source/config assets must remain byte-identical; both changed
    files must match this reviewed repair, and statistical function ASTs must
    match the old release. The manifest content is bound by its literal SHA.
"""
import ast
import hashlib
import json
from . import config
from samsone_stage1 import common

LEGACY_SOURCE='5c985d0c08ef89013c3f44895e5e44c64385dd935e2f635e732912d58d3a0acc'
MANIFEST_SHA='5974a7cadab48dd204f3998cd07b2fc86c4fc7f5129f886c0b5287b080a15421'
REPAIRED_FILES={
    'samsone356m_loop_adqa_mmar_analysis/reuse.py':'1692dac585fe90f025e62205212d5829193d6c2509315bafb743332c7cc23b5b',
    'samsone356m_loop_adqa_mmar_analysis/analyze.py':'95a1bcb9574ee171b608f53356849e9188c65ed1a1dc6a3aa867026981356aaa',
}


def portable_ast_sha(node):
    """Stable on supported Python3.10+; 3.12 added empty type_params fields."""
    def value(item):
        if isinstance(item,ast.AST):
            fields=[]
            for name,child in ast.iter_fields(item):
                if name=='type_params':
                    if child:raise ValueError('generic type parameters are outside the Python3.10 contract')
                    continue
                fields.append([name,value(child)])
            return [type(item).__name__,fields]
        if isinstance(item,list):return [value(v) for v in item]
        return item
    return hashlib.sha256(json.dumps(value(node),ensure_ascii=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def check(sources):
    current=config.source_identity()
    if all(value==current for value in sources.values()):
        return dict(policy='exact_current_source',analysis_source_sha256=current,extraction_sources=dict(sources))
    if any(value not in (current,LEGACY_SOURCE) for value in sources.values()):
        raise ValueError('analysis/extraction source identity differs; unregistered historical source: '+repr(sources))
    path=config.PACKAGE/'legacy_source_v1.json'
    if common.file_sha(path)!=MANIFEST_SHA:raise ValueError('sealed legacy source manifest changed')
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest['source_sha256']!=LEGACY_SOURCE or common.sha(manifest['files'])!=LEGACY_SOURCE:
        raise ValueError('legacy source manifest does not reconstruct its recorded identity')
    actual={p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in config.source_files()}
    added='samsone356m_loop_adqa_mmar_analysis/source_compat.py'
    if set(actual)!=set(manifest['files'])|{added}:
        raise ValueError('source graph changed beyond the registered reuse repair')
    for name,digest in manifest['files'].items():
        expected=REPAIRED_FILES.get(name,digest)
        if actual[name]!=expected:raise ValueError('legacy pairing requires unchanged execution or exact reviewed repair: '+name)
    tree=ast.parse((config.PACKAGE/'analyze.py').read_text(encoding='utf-8'))
    if manifest.get('analysis_ast_policy')!='python310_portable_fields_v1':
        raise ValueError('unsupported legacy statistical AST signature policy')
    functions={n.name:portable_ast_sha(n)
        for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name not in ('analyze','main')}
    if functions!=manifest['analysis_function_ast_sha256']:
        raise ValueError('statistical functions changed since legacy extraction')
    return dict(policy='sealed_native_reuse_serialization_fix_v1',analysis_source_sha256=current,
        extraction_sources=dict(sources),legacy_source_sha256=LEGACY_SOURCE,legacy_manifest_sha256=MANIFEST_SHA,
        unchanged_source_files=len(manifest['files'])-len(REPAIRED_FILES),reviewed_repair_files=REPAIRED_FILES,
        runtime_metrics_data_scorers_unchanged=True,statistical_functions_unchanged=True,
        original_extractions_modified=False)
