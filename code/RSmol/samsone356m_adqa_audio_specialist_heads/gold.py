"""Original ADQA GT-to-slot audit; repeated non-target choices are retained."""
from samsone356m_attention_knockout.gold import slot, norm


class GoldAuditError(ValueError):
    def __init__(self, audit):
        self.gold_audit = audit
        super().__init__('no ADQA questions remain after GT-to-option filtering; inspect gold_audit.excluded')


def audit_rows(rows):
    retained, excluded = [], []
    for i, row in enumerate(rows):
        try:
            target = slot(row.get('answer'), row['multi_choice'])
            retained.append((i, row, target))
        except ValueError as exc:
            excluded.append(dict(id=row['id'], source_index=i, source_line=i+1,
                                 question=row['question_text'], answer=row.get('answer'),
                                 choices=row['multi_choice'], original_record=row,
                                 reason='gt_not_unique_valid_option', error=str(exc)))
    audit = dict(status='PASS' if retained else 'FAILED', policy='filter_unmatched_gt_v1',
                 source_rows=len(rows), retained_rows=len(retained), excluded_rows=len(excluded),
                 excluded=excluded, retained_source_indices=[i for i, _, _ in retained],
                 source_metadata_unchanged=True,
                 retained_duplicate_distractor_rows=sum(len({norm(c) for c in r['multi_choice'] if c.strip()})
                     < sum(bool(c.strip()) for c in r['multi_choice']) for _, r, _ in retained))
    if not retained:
        raise GoldAuditError(audit)
    return retained, audit
