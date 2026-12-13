"""Bind source bytes to the pinned input path, independent of node mount views."""
import json
from pathlib import Path

from mizar_s3_data_prepare.io_utils import identity
from .protocol import EXPERIMENTS


def checkpoint_identity(path, key, expected=None):
    requested = Path(path).as_posix()
    pinned = EXPERIMENTS[key]['source_checkpoint']
    if requested != pinned:
        raise ValueError('source checkpoint must be the user-pinned absolute path: '
                         + json.dumps(dict(expected=pinned, actual=requested)))
    # identity() hashes the complete file, checks stat before/after hashing and
    # includes resolve()'s path. Only the latter depends on the node mount view.
    observed = identity(path)
    if expected is not None:
        content_keys = ('bytes', 'sha256')
        if (not isinstance(expected, dict)
                or any(name not in expected or expected[name] != observed[name] for name in content_keys)):
            raise ValueError('source checkpoint content differs from CPU admission: '
                + json.dumps(dict(requested_path=requested, expected=expected, actual=observed), sort_keys=True))
    # The public input remains exactly pinned above. Its resolved physical path
    # is diagnostic metadata, not part of cross-node content equality.
    return {**observed, 'path': pinned}
