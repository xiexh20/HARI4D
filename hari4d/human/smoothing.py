"""Gaussian temporal smoothing of SAM 3D Body's joints and mesh and of the SMPL-X fit (sigma in frames)."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hari4d import config

LINEAR = ('joints_cam', 'verts_cam', 'transl', 'betas', 'expression')         # smoothed per component
ROTVEC = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose')  # smoothed as rotations
MIN_RUN = 3                                                                   # shorter runs are left unsmoothed


def smooth_poses(R, t, sigma):
    """Smoothed copies of rotations R (T, 3, 3) and translations t (T, 3). Rotations take the chordal mean (the weighted
    sum projected back onto SO(3) by SVD); the window is cut and renormalised at the clip ends."""
    T = len(R)
    if T < 3:
        return R.copy(), t.copy()
    radius = int(np.ceil(3 * sigma))
    k = np.arange(-radius, radius + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    Rs = np.empty_like(R)
    ts = np.empty_like(t)
    for i in range(T):
        lo, hi = max(0, i - radius), min(T, i + radius + 1)
        ww = w[(lo - i + radius):(hi - i + radius)]
        ww = ww / ww.sum()
        ts[i] = (ww[:, None] * t[lo:hi]).sum(0)
        M = np.einsum('k,kij->ij', ww, R[lo:hi])
        U, _, Vt = np.linalg.svd(M)
        d = np.sign(np.linalg.det(U @ Vt))
        Rs[i] = U @ np.diag([1.0, 1.0, d]) @ Vt
    return Rs, ts


def smooth_traj(X, sigma):
    """Gaussian smoothing of a trajectory (T, ...) along time."""
    T = len(X)
    if T < 3:
        return X.copy()
    radius = int(np.ceil(3 * sigma))
    k = np.arange(-radius, radius + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    out = np.empty_like(X)
    for i in range(T):
        lo, hi = max(0, i - radius), min(T, i + radius + 1)
        ww = w[(lo - i + radius):(hi - i + radius)]
        ww = ww / ww.sum()
        out[i] = np.tensordot(ww, X[lo:hi], axes=(0, 0))
    return out


def runs(frames, good):
    """Row ranges [a, b) of at least MIN_RUN consecutive frames that are all in `good`."""
    out, a = [], None
    for i, f in enumerate(frames):
        if a is not None and (f not in good or f != frames[i - 1] + 1):
            out.append((a, i))
            a = None
        if a is None and f in good:
            a = i
    if a is not None:
        out.append((a, len(frames)))
    return [(a, b) for a, b in out if b - a >= MIN_RUN]


def smooth_linear(X, spans, sigma):
    out = X.copy()
    for a, b in spans:
        out[a:b] = smooth_traj(X[a:b].astype(np.float64), sigma).astype(X.dtype)
    return out


def smooth_rotvec(W, spans, sigma):
    """Axis-angle poses (T, 3J), smoothed joint by joint as rotations."""
    out = W.copy()
    Wj, oj = W.reshape(len(W), -1, 3), out.reshape(len(W), -1, 3)
    for a, b in spans:
        for j in range(Wj.shape[1]):
            R = Rotation.from_rotvec(Wj[a:b, j].astype(np.float64)).as_matrix()
            Rs, _ = smooth_poses(R, np.zeros((b - a, 3)), sigma)
            oj[a:b, j] = Rotation.from_matrix(Rs).as_rotvec().astype(W.dtype)
    return out


def load_inputs(clip: Path) -> dict:
    """The clip's SAM 3D Body joints and mesh and its SMPL-X fit, keyed by the file names they are saved under."""
    def load(name):
        with np.load(clip / name) as z:
            return {k: z[k] for k in z.files}
    joints = load('body_joints_sam3d.npz')
    del joints['arm_grots']                                    # not used downstream
    body, hands = load('body_sam3d.npz'), load('hands_sam3d.npz')
    mesh = dict(frame=body['frame'], valid=body['valid'], verts_cam=body['verts_cam'], faces=body['faces'],
                K_pred=np.asarray(body['K'], np.float64), reproj_med_px=hands['reproj_med_px'])
    return {'body_joints.npz': joints, 'body_sam3d.npz': mesh, 'smplx_params.npz': load('smplx_params.npz')}


def smooth(work: Path, sigma=config.HUMAN_SMOOTH_SIGMA_FRAMES):
    """WORK/clip -> WORK/human/smoothed/{body_joints,body_sam3d,smplx_params}.npz. Only frames valid in all three files
    are smoothed; the kernel never crosses a gap, and runs shorter than MIN_RUN frames are copied as they are."""
    files = load_inputs(work / 'clip')
    frames = {name: (z['frame'] if 'frame' in z else z['frames']).astype(int) for name, z in files.items()}
    valid = [frames[n][z['valid'].astype(bool)] if 'valid' in z else frames[n] for n, z in files.items()]
    good = set.intersection(*(set(v.tolist()) for v in valid))
    out = work / 'human' / 'smoothed'
    out.mkdir(parents=True, exist_ok=True)
    for name, z in files.items():
        spans = runs(frames[name].tolist(), good)
        for k in z:
            if k in LINEAR:
                z[k] = smooth_linear(z[k], spans, sigma)
            elif k in ROTVEC:
                z[k] = smooth_rotvec(z[k], spans, sigma)
        np.savez_compressed(out / name, **z)
