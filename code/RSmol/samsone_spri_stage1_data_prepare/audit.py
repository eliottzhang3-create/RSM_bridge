"""Bounded-memory accounting for every input row and retained MCQ labels."""
from collections import Counter, defaultdict


class Summary:
    def __init__(self):
        self.actions = Counter()
        self.before = Counter()
        self.after = Counter()
        self.views = Counter()
        self.input_views = Counter()
        self.excluded = Counter()
        self.blocked = Counter()
        self.shuffle = Counter()
        self.warnings = Counter()
        self.original_views = Counter()
        self.converted_cot = 0
        self.lengths = Counter()
        self.candidate_max = 0
        self.candidate_tokens = 0
        self.distributions = defaultdict(lambda: {"before": Counter(), "after": Counter()})

    def add(self, raw, action, row=None, reason=None, *, annotation_disagreement=False):
        label = raw.get("source_dataset") or raw.get("source") or "UNREGISTERED"
        if raw.get("source") == "reasonaqa_oneaudio":
            label = "reasonaqa_oneaudio"
        self.before[str(label)] += 1
        self.input_views[str(raw.get("stageE_variant"))] += 1
        self.actions[action] += 1
        if row and "text_audit" in row:
            self.candidate_tokens += 1
            self.candidate_max = max(self.candidate_max, row["text_audit"]["sequence_tokens"])
        if action != "retained":
            (self.excluded if action == "excluded" else self.blocked)[reason] += 1
            return
        self.after[row["source_dataset"]] += 1
        self.views[row["view"]] += 1
        self.original_views[str(row["original_view"])] += 1
        self.converted_cot += int(row["cot_target_replaced_with_direct_answer"])
        self.shuffle[row["shuffle"]["policy"]] += 1
        if row["duplicate_normalized_choices"]:
            self.warnings["duplicate_normalized_choices_original_slot_preserved"] += 1
        if annotation_disagreement:
            self.warnings["cross_record_annotation_disagreement_original_target_preserved"] += 1
        self.lengths[str(row["text_audit"]["sequence_tokens"])] += 1
        if row["shuffle"]["applied"]:
            self.shuffle["processed_non_yes_no_reasonaqa"] += 1
            self.shuffle["order_changed" if row["shuffle"]["order_changed"] else "identity_random_outcome"] += 1
            self.shuffle["gold_label_changed"] += int(row["gold_option_index"] != row["shuffle"]["original_gold_option_index"])
        key = "|".join([row["source_dataset"], row["view"], str(len(row["choices"])),
                        str(raw.get("audio_contribution", "not_applicable"))])
        distribution = self.distributions[key]
        if row["answer_mode"] == "unlabelled_yes_no":
            old = new = row["gold_choice"]
        else:
            old, new = row["shuffle"]["original_gold_letter"], row["gold_letter"]
        distribution["before"][old] += 1
        distribution["after"][new] += 1

    def snapshot(self):
        return {"input_rows": sum(self.actions.values()), "rows": self.actions["retained"],
                "excluded_rows": self.actions["excluded"], "blocked_rows": self.actions["blocked"],
                "input_source_counts": dict(self.before), "retained_source_counts": dict(self.after),
                "input_view_counts": dict(self.input_views), "retained_view_counts": dict(self.views),
                "excluded_by_reason": dict(self.excluded), "blocked_by_reason": dict(self.blocked),
                "shuffle_counts": dict(self.shuffle), "warnings": dict(self.warnings),
                "retained_original_view_counts": dict(self.original_views),
                "audiomcq_cot_rows_retained_with_direct_target": self.converted_cot}

    def choice_report(self):
        return {"grouping": "source_dataset|view|number_of_choices|audio_contribution",
                "groups": {k: {part: dict(counts) for part, counts in value.items()}
                           for k, value in sorted(self.distributions.items())},
                "exact_label_balance_guaranteed": False}

    def length_report(self, limit):
        return {"max_sequence_tokens": limit, "retained_histogram": dict(self.lengths),
                "retained_max_sequence_tokens": max(map(int, self.lengths), default=0),
                "token_checked_candidates": self.candidate_tokens, "candidate_max_sequence_tokens": self.candidate_max,
                "truncated_rows": 0, "scope": "retained and otherwise eligible mapped candidates; excluded rows are not tokenized"}
