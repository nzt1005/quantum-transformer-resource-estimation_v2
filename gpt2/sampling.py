"""Signed row reconstruction and the sampling-only schedule for GPT-2."""

from math import ceil, log

import numpy as np


def shots(d, delta):
    """Samples per row in each stage at the specified design tolerance."""
    return ceil(36 * log(d) / delta**2)


def tomo(y, m, rng):
    """Reconstruct the direction of each nonzero row using two sets of m draws.

    The caller restores the exact norm. The second multinomial pools all
    outcomes other than (0, i) in its last column.
    """
    y = y.astype(np.float64)
    x = y / np.linalg.norm(y, axis=-1, keepdims=True)
    a = np.sqrt(rng.multinomial(m, x * x) / m)
    pos = (x + a) ** 2 / 4
    p = np.column_stack((pos, np.maximum(0, 1 - pos.sum(1))))
    plus = rng.multinomial(m, p / p.sum(1, keepdims=True))[:, :-1]
    return np.where(plus > 0.4 * m * a * a, a, -a).astype(np.float32)


def waves(n, l, m, p):
    """Integer sampling rounds for n positions, l blocks and p engines.

    Each stage ends at a barrier. Only the last position leaves the final block.
    """
    return 2 * ((l - 1) * ceil(n * m / p) + ceil(m / p))


def cap(n, l, p, us, t):
    """Largest m within t seconds when one complete sample takes us microseconds."""
    lo, hi = 0, ceil(t * 1e6 * p / us) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if waves(n, l, mid, p) * us * 1e-6 <= t:
            lo = mid
        else:
            hi = mid
    return lo
