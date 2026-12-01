"""Per-question native prefixes and raw BF16 clean text states."""
from . import storage


class Cache:
    def __init__(self,directory,identity,runtime):
        self.directory=directory/'cache';self.identity=identity;self.runtime=runtime

    def path(self,r,kind):return self.directory/f'{r["index"]:05d}.{kind}.pt'

    def expected(self,r,kind):
        return dict(run_sha256=self.identity['sha256'],record_sha256=storage.object_sha(r),kind=kind,
                    precision='bfloat16',capture='raw_post_block_before_final_norm' if kind=='text' else 'native_generate_inputs')

    def get(self,r,kind):
        return storage.tensor_read(self.path(r,kind),self.expected(r,kind))[0]

    def put(self,r,kind,value):storage.tensor_write(self.path(r,kind),value,self.expected(r,kind))

    def prefix(self,r):
        path=self.path(r,'prefix')
        if path.with_suffix('.json').exists():value=self.get(r,'prefix')
        else:
            value=self.runtime.prefix(r);self.put(r,'prefix',value)
        self.runtime.validate_prefix(value,r)
        return value

    def text(self,r):
        import torch
        value=self.get(r,'text')
        if (value.dtype!=torch.bfloat16 or value.shape!=(32,len(r['prompt_ids']),self.runtime.lm.config.hidden_size)
                or not bool(torch.isfinite(value).all())):raise ValueError('invalid saved raw clean text states')
        return value
