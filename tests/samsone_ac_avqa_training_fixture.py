"""Real published mixed-source fixture, including complete S1 CoT targets."""
from __future__ import annotations

import copy

from test_samsone_ac_avqa_data_prepare import Fixture


def training_fixture(folder, rows=9):
    if rows < 2:
        raise ValueError("fixture needs the two original S2 rows")
    f = Fixture(folder)
    if rows == 2:
        f.rows = f.rows[:2]  # ReasonAQA excluded; direct AC view deduplicated.
    elif rows >= 5:
        for i in range(rows - 5):
            extra = copy.deepcopy(f.rows[1])
            extra.update(id=str(100 + i), question=f"Additional question {i}?",
                         input=f"Additional question {i}? a) Car b) train c) bird d) rain")
            f.rows.append(extra)
    else:
        f.rows = f.rows[:rows]
    f.save()
    result = f.run()
    if result["rows"] != rows:
        raise AssertionError("wrong fixture row coverage")
    f.avwav, f.mcqwav = f.s2.avwav, f.s2.mcqwav
    return f
