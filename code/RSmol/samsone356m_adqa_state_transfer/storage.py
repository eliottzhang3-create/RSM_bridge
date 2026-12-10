"""One chronological baseline/conditional-patch journal; authoritative raw + repaired progress."""
import json
from samsone_stage1 import common
from samsone_eval.storage import output_lock,claim_output,recover,append_line
from . import config,metrics


class Cursor:
    def __init__(self,records,rank):
        self.records=records[rank::config.WORLD];self.rank=rank;self.local=0;self.patch=None
        self.sequence=0;self.samples={};self.conditions=config.conditions()

    def expected(self):
        if self.local>=len(self.records):return None
        return self.records[self.local],('baseline' if self.patch is None else self.conditions[self.patch]['id'])

    def accept(self,row):
        expected=self.expected()
        if expected is None:raise ValueError('journal exceeds assigned cohort')
        record,condition=expected
        if (row.get('sequence')!=self.sequence or row.get('row_index')!=record['row_index'] or row.get('id')!=record['id']
                or row.get('condition')!=condition or row.get('record_sha256')!=record['record_sha256']
                or row.get('sha256')!=common.sha({k:v for k,v in row.items() if k!='sha256'})):
            raise ValueError('journal order/identity/checksum differs')
        if condition=='baseline':
            for m in ('full','loop'):metrics.validate(row[m],record)
            if type(row['selected']) is not bool or row['selected']!=row['full']['correct']:raise ValueError('selection is not frozen clean Full correctness')
            self.samples[record['row_index']]=dict(baseline=row,patches=[])
            if row['selected']:self.patch=0
            else:self.local+=1
        else:
            metrics.validate(row['decision'],record);c=self.conditions[self.patch];audit=row['patch_audit']
            required=dict(donor_pass=c['donor_pass'],donor_logical_layer=c['donor_logical_layer'],physical_layer=c['physical_layer'],
                region=c['region'],positions=record['regions'][c['region']],patched_positions=len(record['regions'][c['region']]),
                recipient_suffix=c['recipient_suffix'],final_norm_calls=1,capture=c['capture'])
            if any(audit.get(k)!=v for k,v in required.items()):raise ValueError('patch audit differs from condition')
            for k in ('recipient_norm','donor_norm','delta_norm','relative_delta','cosine'):
                v=audit[k]
                if v is not None:
                    import math
                    if not isinstance(v,(float,int)) or not math.isfinite(v):raise ValueError('nonfinite patch diagnostic')
            self.samples[record['row_index']]['patches'].append(row)
            self.patch+=1
            if self.patch==108:self.patch=None;self.local+=1
        self.sequence+=1

    def complete(self):return self.expected() is None


class Journal(Cursor):
    def __init__(self,folder,records,rank):
        super().__init__(records,rank)
        self.path=folder/'samples.jsonl';self.progress=folder/'progress.jsonl';self.rows=recover(self.path)
        for row in self.rows:self.accept(row)
        progress=recover(self.progress)
        if len(progress)>len(self.rows):raise ValueError('progress exceeds raw')
        for i,p in enumerate(progress):
            if p!=self.event(self.rows[i]):raise ValueError('progress conflicts with raw')
        for row in self.rows[len(progress):]:append_line(self.progress,self.event(row))

    @staticmethod
    def event(row):return {k:row[k] for k in ('sequence','row_index','condition','sha256')}

    def append(self,record,condition,**content):
        row=dict(sequence=self.sequence,row_index=record['row_index'],id=record['id'],condition=condition,
                 record_sha256=record['record_sha256'],**content)
        row['sha256']=common.sha(row)
        # accept validates BEFORE writing. Exceptions stop this worker; raw remains authoritative.
        self.accept(row);append_line(self.path,row);self.rows.append(row);append_line(self.progress,self.event(row))


def read_complete(path,records,rank):
    cursor=Cursor(records,rank)
    with path.open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):raise ValueError('incomplete raw tail')
            cursor.accept(json.loads(line))
    if not cursor.complete():raise ValueError('incomplete baseline/selected108 coverage')
    return cursor
