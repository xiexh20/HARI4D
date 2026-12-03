"""Removes spikes from TouchNet's finger rotations. A joint that jumps by spike_deg or more and comes back within a few
frames is a spike; the three joints of its finger are slerped across it."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hari4d import config


def rot6d_to_R(x):
    """6D rotations (..., 6), the first two matrix columns -> rotation matrices (..., 3, 3) in float64."""
    x = np.asarray(x, np.float64)
    shape = x.shape[:-1]
    x = x.reshape(-1, 6)
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], -1).reshape(shape + (3, 3))


def R_to_rot6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def angle_deg(A, B):
    """Geodesic angle between rotation matrices, in degrees."""
    d = np.einsum('...ab,...cb->...ac', A, B)
    return np.degrees(np.arccos(np.clip((np.trace(d, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def spikes(R, lag, spike_deg, ratio):
    """(T, 15) bool: the joint is at least spike_deg away from both frame t - lag and frame t + lag, and those two
    frames are within ratio times that angle of each other."""
    T = len(R)
    out = np.zeros((T, 15), bool)
    if T <= 2 * lag:
        return out
    to_prev = angle_deg(R[lag:T - lag], R[:T - 2 * lag])
    to_next = angle_deg(R[lag:T - lag], R[2 * lag:])
    prev_next = angle_deg(R[:T - 2 * lag], R[2 * lag:])
    jump = np.minimum(to_prev, to_next)
    out[lag:T - lag] = (jump >= spike_deg) & (prev_next <= ratio * jump)
    return out


def runs(mask):
    """(start, end) of each run of True in a 1D mask, both inclusive."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)]


def slerp_fill(R, finger, s, e):
    """In place: slerp the finger's three joints on frames s..e between frames s - 1 and e + 1 (at a clip end, hold the
    neighbouring frame)."""
    T, lo, hi, n = len(R), s - 1, e + 1, e - s + 1
    for j in range(3 * finger, 3 * finger + 3):
        if lo < 0 and hi > T - 1:
            raise RuntimeError('a spike spans the whole clip: nothing to hold')
        if lo < 0:
            R[s:e + 1, j] = R[hi, j]
        elif hi > T - 1:
            R[s:e + 1, j] = R[lo, j]
        else:
            rel = Rotation.from_matrix(R[lo, j].T @ R[hi, j]).as_rotvec()          # shortest arc
            u = (np.arange(1, n + 1) / (n + 1))[:, None]
            R[s:e + 1, j] = R[lo, j][None] @ Rotation.from_rotvec(u * rel[None]).as_matrix()


def despike_hand(p6, spike_deg, ratio, lags, passes):
    """p6 (T, 90) float32, the 15 finger rotations in 6D -> despiked copy. Joint-frames without a spike are copied
    as they are, not round-tripped through rotation matrices."""
    T = len(p6)
    R = rot6d_to_R(p6.reshape(T, 15, 6))
    changed = np.zeros((T, 15), bool)
    for _ in range(passes):
        spike = np.zeros((T, 15), bool)
        for lag in lags:
            spike |= spikes(R, lag, spike_deg, ratio)
        if not spike.any():
            break
        spans = [(f, s, e) for f in range(5) for s, e in runs(spike[:, 3 * f:3 * f + 3].any(1))]
        for f, s, e in spans:
            slerp_fill(R, f, s, e)
            changed[s:e + 1, 3 * f:3 * f + 3] = True
    out = p6.copy()
    t, j = np.where(changed)
    out.reshape(T, 15, 6)[t, j] = R_to_rot6d(R[t, j]).astype(np.float32)
    return out


def despike(work: Path):
    """WORK/human/touchnet_{R,L}.npz -> WORK/human/despiked_{R,L}.npz."""
    for side in ('R', 'L'):
        with np.load(work / 'human' / f'touchnet_{side}.npz') as z:
            hand = {k: z[k] for k in z.files}
        hand['p6'] = despike_hand(hand['p6'], **config.DESPIKE)
        np.savez(work / 'human' / f'despiked_{side}.npz', **hand)
