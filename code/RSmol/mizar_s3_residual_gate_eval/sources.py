"""Use the selected route's current model implementation; no training-source SHA gate."""
import importlib
import importlib.util
from pathlib import Path
import sys
from .registry import ROOT,variant_spec


def route_root(target,cache=None):
    return (ROOT/variant_spec(target)['source_relative']).resolve()


def verify(target,root):
    root=Path(root).resolve()
    if root!=route_root(target):raise ValueError('wrong model implementation directory')
    for name in ('model.py','contract.py','llama_compat.py','models/ced.py','models/ced_offline.py'):
        if not (root/name).is_file():raise FileNotFoundError('missing evaluation model implementation: '+str(root/name))
    return root


def prepare(target,cache=None,revision=None):
    return verify(target,route_root(target))


def import_training(target,cache=None,revision=None):
    root=prepare(target)
    prefixes={'contract','model','assets','llama_compat','training_helpers','models','data','utils'}
    for name in list(sys.modules):
        if name.split('.')[0] in prefixes:del sys.modules[name]
    sys.path.insert(0,str(root))
    modules={name:importlib.import_module(name) for name in
        ('contract','model','assets','data.fixed20','data.audiotext_dataset','training_helpers')}
    for name,module in list(sys.modules.items()):
        location=getattr(module,'__file__',None)
        if name.split('.')[0] in prefixes and location and not Path(location).resolve().is_relative_to(root):
            raise ValueError('model import escaped selected route: '+name)
    return modules


def load_contract(target,cache=None,revision=None):
    spec=importlib.util.spec_from_file_location('_s3_eval_model_contract',prepare(target)/'contract.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
