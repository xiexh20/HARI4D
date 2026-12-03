"""Occlusion fill of the object track: rows where the object is far behind the pelvis or barely overlaps its mask are
re-interpolated relative to the pelvis from the trusted rows around them."""
import json
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from hari4d import config

GRID = 4                  # the footprint grid is 1/4 of the mask resolution
HALF = GRID * GRID // 2   # a grid cell is on when >= 8 of its 16 pixels are
N_MIN, N_REACH, N_POOL_MAX = 6000, 50000, 1000000    # footprint points: per-row floor, pool minimum, pool maximum
C_DENS = 4.0              # footprint points per cell-sized patch
Z_NEAR = 0.05             # points closer than this to the camera plane are dropped (m)
Z_DENS_MIN = 0.3          # depth floor of the density rule (m)
GAP_MAX, MIN_RUN = 2, 2   # flagged runs merge over gaps <= GAP_MAX; a span needs a run of >= MIN_RUN rows
SMPLX_KEYS = ('global_orient', 'body_pose', 'transl', 'betas', 'expression', 'left_hand_pose', 'right_hand_pose')


# ------------------------------------------------------------------------------------------------ pelvis
def smplx_forward(model, prm, bs=128):
    """SMPL-X forward pass on the CPU in batches of bs. Returns float32 vertices (N, 10475, 3) and joints (N, 55, 3)."""
    N = len(prm['global_orient'])
    A = lambda k, sl: torch.as_tensor(np.ascontiguousarray(prm[k][sl]), dtype=torch.float32)  # noqa: E731
    Vs, Js = [], []
    with torch.no_grad():
        for lo in range(0, N, bs):
            sl = slice(lo, min(lo + bs, N))
            z3 = torch.zeros(sl.stop - sl.start, 3)
            o = model(global_orient=A('global_orient', sl), body_pose=A('body_pose', sl), transl=A('transl', sl),
                      betas=A('betas', sl), left_hand_pose=A('left_hand_pose', sl),
                      right_hand_pose=A('right_hand_pose', sl), jaw_pose=z3, leye_pose=z3, reye_pose=z3,
                      expression=A('expression', sl))
            Vs.append(o.vertices.numpy())
            Js.append(o.joints.numpy()[:, :55])
    return np.concatenate(Vs), np.concatenate(Js)


def smoothed_pelvis(fit, frames):
    """Pelvis of the smoothed SMPL-X fit at `frames`, float32 values returned as float64. The fill interpolates the
    object relative to it."""
    row = {int(f): i for i, f in enumerate(np.asarray(fit['frames'], np.int64))}
    rows = np.array([row[int(f)] for f in frames], np.int64)
    model = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False, flat_hand_mean=True)
    _, J = smplx_forward(model, {k: np.asarray(fit[k])[rows].astype(np.float32) for k in SMPLX_KEYS})
    return np.asarray(np.asarray(J, np.float64)[:, 0].astype(np.float32), np.float64)


def raw_pelvis(fit, rows, bs=500):
    """Pelvis of SAM 3D Body's own SMPL-X fit at `rows`, in batches of bs on one torch thread."""
    out = np.empty((len(rows), 3))
    models = {}
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for b0 in range(0, len(rows), bs):
            rr = rows[b0:b0 + bs]
            nb = len(rr)
            if nb not in models:              # smplx sizes its landmark buffers by the model's batch size
                models[nb] = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False,
                                         flat_hand_mean=True, batch_size=nb)
            g = {k: torch.as_tensor(np.asarray(fit[k][rr], np.float32)) for k in SMPLX_KEYS}
            z3 = torch.zeros(nb, 3)
            with torch.no_grad():
                o = models[nb](**g, jaw_pose=z3, leye_pose=z3, reye_pose=z3)
            out[b0:b0 + nb] = o.joints[:, 0].numpy().astype(np.float64)
    finally:
        torch.set_num_threads(n_threads)
    return out


# ------------------------------------------------------------------------------------------------ signals
def footprint(pts, nrm, K, H, W, T, n):
    """Grid cells hit by the camera-facing points among the first n of the object's point pool at pose T."""
    R, t = T[:3, :3], T[:3, 3]
    X = pts[:n] @ R.T + t
    X = X[np.einsum('ij,ij->i', nrm[:n] @ R.T, X) < 0.0]          # normal toward the camera (at the origin)
    cells = np.zeros((H // GRID, W // GRID), bool)
    if not len(X):
        return cells
    z = X[:, 2]
    ok = z > Z_NEAR
    zz = z[ok]
    pu = np.floor(K[0, 0] * X[ok, 0] / zz + K[0, 2] + 0.5)
    pv = np.floor(K[1, 1] * X[ok, 1] / zz + K[1, 2] + 0.5)
    inb = (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    cells[(pv[inb] // GRID).astype(np.intp), (pu[inb] // GRID).astype(np.intp)] = True
    return cells


def cell_on(m):
    """Grid cells of a mask (H, W) with at least half of their pixels set."""
    H, W = m.shape
    return m.reshape(H // GRID, GRID, W // GRID, GRID).sum(axis=(1, 3)) >= HALF


def visible_share(T, f0, V, F, K, H, W, mask_paths):
    """Per row i, the share of the footprint of the pose tracked just before it (forward from f0, then backward) that
    lies on row i's object mask; NaN at f0 and where that footprint is empty. Also returns the object centres."""
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    centre = np.einsum('nij,j->ni', T[:, :3, :3], V.mean(0)) + T[:, :3, 3]
    focal = 0.5 * (K[0, 0] + K[1, 1]) / GRID
    need = np.ceil(C_DENS * float(mesh.area) * (focal / np.maximum(centre[:, 2], Z_DENS_MIN)) ** 2)
    n_pool = int(np.clip(need.max(), N_REACH, N_POOL_MAX))
    n_use = np.clip(need, N_MIN, n_pool).astype(np.int64)
    pts, fidx = trimesh.sample.sample_surface(mesh, n_pool, seed=0)
    pts, nrm = np.asarray(pts, np.float64), np.asarray(mesh.face_normals[fidx], np.float64)
    share = np.full(len(T), np.nan, np.float32)
    for i in range(len(T)):
        if i == f0:
            continue
        prev = i - 1 if i > f0 else i + 1
        fp = footprint(pts, nrm, K, H, W, T[prev], int(n_use[prev]))
        if fp.sum():
            mask = cv2.imread(str(mask_paths[i]), cv2.IMREAD_GRAYSCALE) > 127
            share[i] = (fp & cell_on(mask)).sum() / int(fp.sum())
    return share, centre


# ------------------------------------------------------------------------------------------------ the fill
def spans_of(flag):
    """(first, last) spans of flagged rows: runs merged over gaps of at most GAP_MAX rows, kept if one of the runs has
    at least MIN_RUN rows."""
    idx = np.flatnonzero(flag)
    spans = []
    if not len(idx):
        return spans
    breaks = np.flatnonzero(np.diff(idx) - 1 > GAP_MAX)
    for s, e in zip(np.r_[0, breaks + 1], np.r_[breaks, len(idx) - 1]):
        group = idx[s:e + 1]
        run_breaks = np.flatnonzero(np.diff(group) != 1)
        if np.diff(np.r_[-1, run_breaks, len(group) - 1]).max() >= MIN_RUN:
            spans.append((int(group[0]), int(group[-1])))
    return spans


def fill(R, t, pelvis, c0, spans):
    """Inside each span, lerp the object centre relative to the pelvis and slerp R between the trusted rows on either
    side; a span at an end of the clip holds its one trusted neighbour. c0 is the mesh's surface centroid."""
    n = len(R)
    R2, t2 = R.copy(), t.copy()
    rel = np.einsum('kij,j->ki', R, c0) + t - pelvis
    filled = np.zeros(n, bool)
    for a, b in spans:
        lo = a - 1 if a > 0 else None
        hi = b + 1 if b < n - 1 else None
        idx = np.arange(a, b + 1)
        if lo is not None and hi is not None:
            w = (idx - lo) / float(hi - lo)
            rel_i = (1.0 - w)[:, None] * rel[lo] + w[:, None] * rel[hi]
            slerp = Slerp([float(lo), float(hi)], Rotation.from_matrix(np.stack([R[lo], R[hi]])))
            R_i = slerp(idx.astype(np.float64)).as_matrix()
        else:
            j = lo if lo is not None else hi
            rel_i = np.repeat(rel[j][None], len(idx), 0)
            R_i = np.repeat(R[j][None], len(idx), 0)
        t2[idx] = pelvis[idx] + rel_i - np.einsum('kij,j->ki', R_i, c0)
        R2[idx] = R_i
        filled[idx] = True
    return R2, t2, filled


def surface_centroid(V, F):
    """Area-weighted surface centroid of a triangle mesh."""
    tri = V[np.asarray(F, np.int64)]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return (a[:, None] * tri.mean(1)).sum(0) / a.sum()


def fill_track(work: Path, thresholds=config.OCCLUSION_FILL_THRESHOLDS):
    """Write human/filled_track/poses.json: object/track/poses.json with its occluded rows filled. A row is occluded
    when the object centre is >= rel_z behind the raw SAM 3D Body pelvis, or when at most vis_rel_P of the previous
    pose's footprint lies on its object mask (visible_share)."""
    track = work / 'object' / 'track'
    poses = json.loads((track / 'poses.json').read_text())
    f0 = int(json.loads((track / 'run_meta.json').read_text())['f0'])
    cam = json.loads((work / 'clip' / 'camera.json').read_text())
    K = np.asarray(cam['K'], np.float64)
    H, W = (int(x) for x in cam['hw'])
    with np.load(work / 'human' / 'smoothed' / 'smplx_params.npz') as z:
        smoothed = {k: z[k] for k in z.files}
    have = set(np.asarray(smoothed['frames'], np.int64).tolist())
    keep = [f for f in range(len(poses)) if f in have]
    n = len(keep)
    if keep != list(range(n)) or not 0 <= f0 < n:
        raise ValueError(f'the SMPL-X fit covers track frames {keep[:3]}..{keep[-3:]}: '
                         f'not 0..{n - 1} with f0 {f0} inside')
    pelvis_smooth = smoothed_pelvis(smoothed, keep)            # with torch's default thread count
    T = np.stack([np.asarray(poses['%05d' % f], np.float64) for f in keep])
    mesh = trimesh.load(str(work / 'object' / 'object_mesh.obj'), force='mesh', process=False)
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces).astype(np.int64)
    with np.load(work / 'clip' / 'smplx_params.npz') as z:
        raw = {k: z[k] for k in z.files}
    raw_row = {int(x): i for i, x in enumerate(np.asarray(raw['frames']).tolist())}
    rows = np.array([raw_row.get(f, -1) for f in range(n)], np.int64)
    pelvis_raw = np.full((n, 3), np.nan)
    if (rows >= 0).any():
        pelvis_raw[rows >= 0] = raw_pelvis(raw, rows[rows >= 0])
    masks = [work / 'clip' / 'object_mask' / f'{f:05d}.png' for f in range(n)]
    with np.errstate(invalid='ignore', divide='ignore'):
        share, centre = visible_share(T, f0, V, F, K, H, W, masks)
    rel_z = (centre[:, 2] - pelvis_raw[:, 2]).astype(np.float32).astype(np.float64)
    with np.errstate(invalid='ignore'):                        # a NaN never flags
        flag = (rel_z >= thresholds['rel_z']) | (share.astype(np.float64) <= thresholds['vis_rel_P'])
    spans = spans_of(flag)
    if spans and spans != [(0, n - 1)]:                        # a span covering the whole clip keeps the raw track
        R, t = np.ascontiguousarray(T[:, :3, :3]), np.ascontiguousarray(T[:, :3, 3])
        Rf, tf, filled = fill(R, t, pelvis_smooth, surface_centroid(V, F), spans)
        for k in np.flatnonzero(filled):
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = Rf[k], tf[k]
            poses['%05d' % k] = [[float(x) for x in r] for r in M]
    out = work / 'human' / 'filled_track'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'poses.json').write_text(json.dumps(dict(sorted(poses.items()))))
