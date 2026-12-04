"""Restricted SciPy compatibility for the ONLY calls made by pinned KneeLocator.

Default scipy.signal.argrelextrema: one dimension, order=1, mode='clip'.
Linear interpolation is evaluated at the original nodes by KneeLocator. No
other SciPy API is implemented. Kneedle fitting, normalization, threshold and
online selection code remains in the upstream file, unchanged.
"""
from types import SimpleNamespace
import numpy as np


def argrelextrema(a, comparator):
    a = np.asarray(a)
    if a.ndim != 1 or not len(a): raise ValueError('one-dimensional nonempty extrema only')
    return (np.flatnonzero(comparator(a, np.r_[a[0], a[:-1]]) &
                          comparator(a, np.r_[a[1:], a[-1]])),)


class Linear:
    def __init__(self, x, y):
        self.x, self.y = np.asarray(x), np.asarray(y)
        if self.x.ndim != 1 or self.y.shape != self.x.shape or not np.all(np.diff(self.x) > 0):
            raise ValueError('strictly increasing interpolation nodes required')

    def __call__(self, x):
        x = np.asarray(x)
        if np.any(x < self.x[0]) or np.any(x > self.x[-1]): raise ValueError('interpolation out of bounds')
        return np.interp(x, self.x, self.y)


interpolate = SimpleNamespace(interp1d=Linear)
