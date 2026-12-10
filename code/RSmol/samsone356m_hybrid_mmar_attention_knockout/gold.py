"""Filter unmappable GT with a complete exclusion audit; preserve source metadata."""
import json
import re
import unicodedata

def norm(value):return unicodedata.normalize('NFKC',value).strip().casefold()


def slot(answer,choices):
    if (not isinstance(choices,list) or not 2<=len(choices)<=26 or
            any(not isinstance(c,str) for c in choices) or sum(bool(c.strip()) for c in choices)<2):
        raise ValueError('at least two nonempty text options in original slots required')
    if not isinstance(answer,str):raise ValueError('GT must be text')
    matches=[i for i,c in enumerate(choices) if c.strip() and norm(c)==norm(answer)]
    if len(matches)==1:return matches[0]
    if matches:raise ValueError('ambiguous duplicate GT bodies')
    match=re.fullmatch(r'\s*(?:\(([a-zA-Z])\)|([a-zA-Z])(?:[).])?)(?:\s+(.+))?\s*',answer)
    if match:
        i=ord((match[1] or match[2]).lower())-97
        if 0<=i<len(choices) and choices[i].strip() and (match[3] is None or norm(match[3])==norm(choices[i])):
            return i
    raise ValueError('GT does not uniquely identify a valid original option')


class GoldAuditError(ValueError):
    def __init__(self,audit):
        self.gold_audit=audit
        super().__init__('no MMAR questions remain after GT-to-option filtering; inspect gold_audit.excluded')


def audit_rows(rows):
    kept=[];excluded=[]
    for index,row in enumerate(rows):
        try:
            target=slot(row.get('answer'),row.get('choices'))
            kept.append((index,row,target))
        except ValueError as exc:
            excluded.append(dict(id=row.get('id'),source_index=index,question=row.get('question'),
                                 answer=row.get('answer'),choices=row.get('choices'),
                                 original_record=row,reason='gt_not_unique_valid_option',error=str(exc)))
    audit=dict(status='PASS' if kept else 'FAILED',policy='filter_unmatched_gt_v1',source_rows=len(rows),
               retained_rows=len(kept),mapped_rows=len(kept),excluded_rows=len(excluded),excluded=excluded,
               retained_source_indices=[i for i,_,_ in kept],source_metadata_unchanged=True)
    if not kept:raise GoldAuditError(audit)
    return kept,audit


def main(argv=None):
    # Metadata-only audit: no Torch, weights, audio, scorer or environment required.
    from . import arguments
    from samsone_stage1 import common
    a=arguments.parse(argv)
    if a.task!='mmar':raise ValueError('gold audit is for MMAR')
    rows=json.loads(a.metadata_json.read_text(encoding='utf-8-sig'))
    try:_,report=audit_rows(rows)
    except GoldAuditError as exc:report=exc.gold_audit
    if a.report:common.write_json(a.report,report)
    print(json.dumps(report,ensure_ascii=False))
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
