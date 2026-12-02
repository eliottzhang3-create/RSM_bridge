"""Published S2 direct-answer fixture; original recording maps, never old chunks."""
import copy
from pathlib import Path

from test_samsone_s2_data_prepare import Fixture


def training_fixture(folder, rows=9):
    if rows < 2:
        raise ValueError("fixture needs AudioMCQ and AVQA")
    Path(folder).mkdir(parents=True, exist_ok=True)
    f = Fixture(folder)
    f.rows = f.rows[:2]
    for i in range(rows - 2):
        row = copy.deepcopy(f.rows[0])
        row.update(sample_key=f"mcq-extra-{i}", id=f"extra-{i}")
        f.rows.append(row)
    f.save()
    result = f.run()
    if result["rows"] != rows:
        raise AssertionError("wrong S2 coverage")
    return f
