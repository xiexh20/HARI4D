"""The views of the result videos, from OUT_DIR/results/ and the input mesh's colours: the ground plane through the
soles (none when the feet are out of view), the input crop with the camera that renders it, and a level close-up of
the hands (its optical axis parallel to the ground) that follows them at a fixed distance, azimuth and focal length.
Usage: python -m hari4d.render.views OUT_DIR (writes OUT_DIR/render/views.npz)"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from hari4d import config

HEIGHT = 720                 # px, every panel
CLOSEUP_WIDTH = 620          # px
MARGIN = 0.05                # of the input crop, per side
HAND_REACH = 0.15            # m: a hand this close to the object is in the close-up (else the nearer hand)
NEAR = 0.06                  # m: object vertices this close to those hands are in the close-up too
SMOOTH = 8.0                 # frames: Gaussian sigma of the close-up's target
FILL = 0.8                   # share of the close-up the hands fill
CAM_UP = np.array([0.0, -1.0, 0.0])
FEET_IN_VIEW = 0.5           # share of the soles that must be in the image for a floor


def load(out: Path) -> dict:
    """The frames found in both smplx.npz and object.npz of OUT_DIR/results/: SMPL-X vertices (T, 10475, 3), the object
    mesh with its rotations and translations, and the camera."""
    res = Path(out) / 'results'
    body, obj = np.load(res / 'smplx.npz'), np.load(res / 'object.npz')   # object.npz 'vertices' is never read
    fb, fo = body['frames'].astype(int), obj['frames'].astype(int)
    in_object = set(fo.tolist())
    frames = np.array([f for f in fb if f in in_object], int)
    rb = {f: i for i, f in enumerate(fb)}
    ro = {f: i for i, f in enumerate(fo)}
    mesh = trimesh.load(res / 'object_mesh.obj', force='mesh', process=False)
    cam = json.loads((res / 'camera.json').read_text())
    return dict(frames=frames, V=body['vertices'][[rb[f] for f in frames]], F=np.asarray(body['faces'], np.int64),
                object_V=np.asarray(mesh.vertices, np.float64), object_F=np.asarray(mesh.faces, np.int64),
                R=obj['R'][[ro[f] for f in frames]].astype(np.float64),
                t=obj['t'][[ro[f] for f in frames]].astype(np.float64),
                K=np.asarray(cam['K'], np.float64), W=int(cam['width']), H=int(cam['height']))


def posed_object(run: dict, i: int) -> np.ndarray:
    return run['object_V'] @ run['R'][i].T + run['t'][i]


# ---------------------------------------------------------------------------------------------------- the ground
def foot_vertices(weights):
    """SMPL-X vertices skinned mostly to an ankle or a foot: [left, right]."""
    joint = weights.argmax(1)
    return [np.flatnonzero(np.isin(joint, [7, 10])), np.flatnonzero(np.isin(joint, [8, 11]))]


def sole_plane(V, up, feet, rounds=4, tol=0.015, seed=0):
    """A plane through the soles of the clip: per frame and foot the mean of its 5 lowest vertices along `up`, a RANSAC
    plane (inliers within tol, normal within 45.6 deg of `up`) refitted on its inliers, `rounds` times from the new up.
    -> (up, height of the plane along up, inliers, soles)."""
    rng = np.random.default_rng(seed)
    u = up / np.linalg.norm(up)
    for _ in range(rounds):
        P = []
        for v in V:
            v = np.asarray(v, np.float64)
            for ids in feet:
                P.append(v[ids][np.argsort(v[ids] @ u)[:5]].mean(0))
        P = np.asarray(P)
        best = np.zeros(len(P), bool)
        for _ in range(3000):
            s = P[rng.choice(len(P), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            n = n if n @ u >= 0 else -n
            if n @ u < 0.7:
                continue
            inliers = np.abs((P - s[0]) @ n) < tol
            if inliers.sum() > best.sum():
                best = inliers
        if best.sum() < 3:
            return u, 0.0, 0, len(P)
        c = P[best].mean(0)
        n = np.linalg.svd(P[best] - c)[2][2]
        u = n if n @ u >= 0 else -n
    return u, float(c @ u), int(best.sum()), len(P)


def ground(V, K, W, H):
    """The ground from the soles of the SMPL-X bodies (camera frame): (up, floor height along up). When fewer than
    FEET_IN_VIEW of the soles are inside the image, there is no floor: (the camera's vertical, nan). The search starts
    from the spine's direction (pelvis to neck) when it is within 60 deg of the camera's vertical. With fewer than half
    of the soles on the plane, or a plane less than 10 cm below the camera, the floor is level with the camera instead,
    at the median height of the soles."""
    with np.load(config.SMPLX_NEUTRAL, allow_pickle=True) as z:
        J_regressor, weights = z['J_regressor'], z['weights']
    spine = []
    for i in range(0, len(V), max(1, len(V) // 60)):
        J = J_regressor @ np.asarray(V[i], np.float64)
        spine.append((J[12] - J[0]) / np.linalg.norm(J[12] - J[0]))
    up = np.mean(spine, 0)
    up /= np.linalg.norm(up)
    feet = foot_vertices(weights)
    lowest = [np.asarray(v, np.float64)[ids] for v in V for ids in feet]
    p = np.array([x[np.argsort(x @ CAM_UP)[:5]].mean(0) for x in lowest]) @ K.T
    seen = (p[:, 2] > 0) & (p[:, 0] >= 0) & (p[:, 0] < W * p[:, 2]) & (p[:, 1] >= 0) & (p[:, 1] < H * p[:, 2])
    if seen.mean() < FEET_IN_VIEW:
        print(f'ground: {seen.sum()} of {len(seen)} soles in the image: no floor, the camera\'s vertical as up',
              flush=True)
        return CAM_UP.copy(), float('nan')
    up, h, inliers, soles = sole_plane(V, up if up @ CAM_UP >= 0.5 else CAM_UP, feet)
    if up @ CAM_UP < 0:
        up, h = -up, -h
    print(f'ground: {inliers} of {soles} soles on the plane, {-h:.3f} m below the camera, '
          f'{np.degrees(np.arccos(np.clip(up @ CAM_UP, -1, 1))):.1f} deg from its vertical', flush=True)
    if inliers < 0.5 * soles or -h < 0.10:
        lows = [np.sort(np.asarray(v, np.float64)[ids] @ CAM_UP)[:5].mean() for v in V for ids in feet]
        up, h = CAM_UP.copy(), float(np.median(lows))
        print(f'ground: level with the camera, at the median sole height {h:.3f} m', flush=True)
    return up, h


# ---------------------------------------------------------------------------------------------------- input crop
def panel_width(run):
    """The width of the input and 'ours' panels (HEIGHT tall): the aspect of the body and object projected on 12 frames,
    within the image, + 5 %, between 0.5 and 1.4."""
    pts = []
    for i in np.linspace(0, len(run['V']) - 1, 12).round().astype(int):
        Vo = posed_object(run, i)
        pts += [np.asarray(run['V'][i], np.float64)[::8], Vo[::max(1, len(Vo) // 4000)]]
    X = np.concatenate(pts)
    X = X[X[:, 2] > 0.05]
    K, W, H = run['K'], run['W'], run['H']
    u = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]
    v = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
    bw, bh = (min(u.max(), W) - max(u.min(), 0)) * 1.05, (min(v.max(), H) - max(v.min(), 0)) * 1.05
    aspect = float(np.clip(bw / bh, 0.5, 1.4))
    return int(round(HEIGHT * aspect / 2)) * 2


def input_crop(run, width):
    """The crop (x0, y0, w, h) of the input frames shown in the input panel: the body and object projections of 8 frames
    (0.2 to 99.8 percentile), + MARGIN per side, widened to the panel's aspect and kept inside the image; and the camera
    K that renders 'ours' pixel-aligned with it."""
    n = len(run['V'])
    K, W, H = run['K'], run['W'], run['H']
    pts = []
    for i in [int(x) for x in np.linspace(0, n - 1, 6).round()] + [n // 3, 2 * n // 3]:
        Vo = posed_object(run, i)
        pts += [np.asarray(run['V'][i], np.float64)[::8], Vo[::max(1, len(Vo) // 4000)]]
    p = np.concatenate(pts) @ K.T
    p = p[:, :2] / p[:, 2:3]
    lo = np.maximum(np.percentile(p, 0.2, axis=0), [0, 0])
    hi = np.minimum(np.percentile(p, 99.8, axis=0), [W, H])
    c, size = (lo + hi) / 2, (hi - lo) * (1 + 2 * MARGIN)
    aspect = width / HEIGHT
    w, h = max(size[0], size[1] * aspect), max(size[1], size[0] / aspect)
    shrink = min(1.0, W / w, H / h)
    w, h = w * shrink, h * shrink
    x0, y0 = min(max(c[0] - w / 2, 0.0), W - w), min(max(c[1] - h / 2, 0.0), H - h)
    s = HEIGHT / h
    K_crop = np.array([[K[0, 0] * s, 0, (K[0, 2] - x0) * s], [0, K[1, 1] * s, (K[1, 2] - y0) * s], [0, 0, 1.0]])
    return np.array([x0, y0, w, h]), K_crop


# ---------------------------------------------------------------------------------------------------- the close-up
def hand_vertices():
    with open(config.MANO_SMPLX_VERTEX_IDS, 'rb') as f:
        ids = pickle.load(f, encoding='latin1')
    return {'R': np.asarray(ids['right_hand'], np.int64), 'L': np.asarray(ids['left_hand'], np.int64)}


def closeup_focus(run, hands):
    """Per frame, the focus of the close-up: the hands within HAND_REACH of the object (else the nearer hand) and the
    object vertices within NEAR of them. -> (target = the focus box centre smoothed over time, the foci, the 90th
    percentile over frames of the focus radius and of the object's radius about the target)"""
    centres, foci = [], []
    for i, v in enumerate(run['V']):
        v = np.asarray(v, np.float64)
        Vo = posed_object(run, i)
        Vs = Vo[::max(1, len(Vo) // 60000)]
        tree = cKDTree(Vs)
        dist = {k: float(tree.query(v[ids])[0].min()) for k, ids in hands.items()}
        near = [k for k, d in dist.items() if d <= HAND_REACH] or [min(dist, key=dist.get)]
        Hv = np.concatenate([v[hands[k]] for k in near])
        focus = np.concatenate([Hv, Vs[cKDTree(Hv).query(Vs)[0] <= NEAR]])
        foci.append(focus)
        centres.append((focus.min(0) + focus.max(0)) / 2)
    centres = np.asarray(centres)
    target = gaussian_filter1d(centres, SMOOTH, axis=0, mode='nearest') if len(centres) > 3 else centres
    r_focus, r_object = [], []
    for i, focus in enumerate(foci):
        Vo = posed_object(run, i)
        r_focus.append(float(np.percentile(np.linalg.norm(focus - target[i], axis=1), 98)))
        r_object.append(float(np.linalg.norm(Vo[::max(1, len(Vo) // 20000)] - target[i], axis=1).max()))
    return target, foci, float(np.percentile(r_focus, 90)), float(np.percentile(r_object, 90))


def horizontal(v, up):
    v = v - up * float(v @ up)
    return v / np.linalg.norm(v)


def look_at(eye, target, up):
    """(R, t) of an OpenCV camera at eye looking at target, its image's down axis along -up."""
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return R, -R @ eye


def closeup_camera(target, up, h0, yaw, dist):
    """The level camera at `dist` from target, at its height, `yaw` deg about up from h0 (the input camera's side)."""
    y = np.deg2rad(yaw)
    return look_at(target + dist * (np.cos(y) * h0 + np.sin(y) * np.cross(up, h0)), target, up)


def fit_focal(points, R, t, w, h, fill):
    """The K of a w x h image that frames the points to `fill` of the image in its tighter direction."""
    X = points @ R.T + t
    xn, yn = X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]
    cx, cy = (xn.min() + xn.max()) / 2, (yn.min() + yn.max()) / 2
    hx, hy = max((xn.max() - xn.min()) / 2, 1e-6), max((yn.max() - yn.min()) / 2, 1e-6)
    f = fill * min((w / 2) / hx, (h / 2) / hy)
    return np.array([[f, 0, w / 2 - f * cx], [0, f, h / 2 - f * cy], [0, 0, 1.0]])


def closeup_focal(foci, cams, w, h):
    """One K for the clip: per frame the focal length that frames the focus (98th percentile) to FILL of the panel,
    the clip's 20th percentile (wider); the principal point at the panel centre."""
    fs = []
    for focus, (R, t) in zip(foci, cams):
        X = focus @ R.T + t
        X = X[X[:, 2] > 0.05]
        hx = max(np.percentile(np.abs(X[:, 0] / X[:, 2]), 98), 1e-6)
        hy = max(np.percentile(np.abs(X[:, 1] / X[:, 2]), 98), 1e-6)
        fs.append(FILL * min((w / 2) / hx, (h / 2) / hy))
    f = float(np.percentile(fs, 20))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


class TriangleIds:
    """The visible triangle of every pixel (index + 1, 0 = background), rasterized with nvdiffrast."""

    def __init__(self):
        import nvdiffrast.torch as dr
        import torch
        self.dr, self.torch, self.ctx = dr, torch, dr.RasterizeCudaContext(device='cuda')

    def __call__(self, meshes, K, w, h, R, t):
        """meshes = [(V, F)] in the input camera frame, faces numbered across meshes in order; (R, t) the view."""
        torch = self.torch
        Vs, Fs, off = [], [], 0
        for V, F in meshes:
            Vs.append(np.asarray(V, np.float64) @ R.T + t)
            Fs.append(np.asarray(F, np.int64).reshape(-1, 3) + off)
            off += len(V)
        V = torch.as_tensor(np.concatenate(Vs), dtype=torch.float32, device='cuda')
        F = torch.as_tensor(np.concatenate(Fs), dtype=torch.int32, device='cuda')
        z = V[:, 2:3].clamp(min=1e-4)
        x = (K[0, 0] * V[:, 0:1] / z + K[0, 2]) / w * 2 - 1
        y = (K[1, 1] * V[:, 1:2] / z + K[1, 2]) / h * 2 - 1
        zn, zf = 0.01, 50.0
        pos = torch.cat([x * z, y * z, ((z - zn) / (zf - zn) * 2 - 1) * z, z], 1)[None]
        rast, _ = self.dr.rasterize(self.ctx, pos.contiguous(), F, resolution=[h, w])
        return rast[0, ..., 3].long().cpu().numpy()


def pick_yaw(run, hands, target, foci, up, h0, dist, w, h):
    """The close-up's azimuth (every 15 deg) that best shows the hands' contact on 6 frames: the visible share of the
    hand faces within 15 mm of the object times the square root of their pixels, plus a little of all hand pixels;
    views from behind the person and views with the torso behind the hands count less. -> (yaw, the 6 best)"""
    raster = TriangleIds()
    n = len(run['V'])
    F = run['F']
    hand_ids = np.concatenate(list(hands.values()))
    hand_faces = np.flatnonzero(np.isin(F, hand_ids).all(1))
    sw, sh = (160, max(16, int(round(160 * h / w)))) if w >= h else (max(16, int(round(160 * w / h))), 160)
    frames = []
    for i in [int(x) for x in np.linspace(0, n - 1, 6).round()]:
        v = np.asarray(run['V'][i], np.float64)
        Vo = posed_object(run, i)
        d = cKDTree(Vo[::max(1, len(Vo) // 60000)]).query(v[hand_ids])[0]
        touching = np.flatnonzero(np.isin(F, hand_ids[d <= 0.015]).any(1) & np.isin(F, hand_ids).all(1))
        frames.append((i, v, Vo, touching if len(touching) else hand_faces))
    scores = []
    for yaw in range(-180, 180, 15):
        score, torso = 0.0, 0.0
        for i, v, Vo, touching in frames:
            R, t = closeup_camera(target[i], up, h0, yaw, dist)
            Kq = fit_focal(foci[i], R, t, sw, sh, FILL)
            ids = raster([(Vo, run['object_F']), (v, F)], Kq, sw, sh, R, t)
            alone = raster([(v, F[touching])], Kq, sw, sh, R, t)
            body = ids - 1 - len(run['object_F'])
            seen, total = np.isin(body, touching).sum(), (alone > 0).sum()
            score += (seen / max(1, total)) * np.sqrt(total) + 0.02 * np.sqrt(np.isin(body, hand_faces).sum())
            torso += ((ids > len(run['object_F'])) & ~np.isin(body, hand_faces)).sum() / float(sw * sh)
        score, torso = score / len(frames), torso / len(frames)
        scores.append((score * (1 - 0.15 * max(0, abs(yaw) - 90) / 60.0) * (1 - 0.5 * torso), yaw))
    scores.sort(key=lambda s: -s[0])
    return scores[0][1], [(int(y), round(float(s), 3)) for s, y in scores[:6]]


# ---------------------------------------------------------------------------------------------------- colours
def object_colors(out, object_V):
    """The per-vertex colours (sRGB, uint8) of the canonical mesh, OUT_DIR/work/clip/object.obj or the one SAM 3D Objects
    made (OUT_DIR/work/object/object_sam3d.obj), when it has them and is the result's mesh up to a scale and a shift (the
    initialization keeps the vertex order); else None."""
    paths = [Path(out) / 'work' / 'clip' / 'object.obj', Path(out) / 'work' / 'object' / 'object_sam3d.obj']
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        return None
    mesh = trimesh.load(path, force='mesh', process=False)
    if mesh.visual.kind != 'vertex' or len(mesh.vertices) != len(object_V):
        return None
    A = np.asarray(mesh.vertices, np.float64)
    A, B = A - A.mean(0), object_V - object_V.mean(0)
    s = (A * B).sum() / max((A * A).sum(), 1e-12)
    if np.abs(s * A - B).max() > 1e-5:
        return None
    return np.asarray(mesh.visual.vertex_colors, np.uint8)[:, :3]


# ---------------------------------------------------------------------------------------------------- the process
def main(out: Path):
    t0 = time.time()
    run = load(out)
    n = len(run['frames'])
    up, floor = ground(run['V'], run['K'], run['W'], run['H'])
    width = panel_width(run)
    crop, K_ours = input_crop(run, width)
    print(f'{n} frames; panels {width} x {HEIGHT} and {CLOSEUP_WIDTH} x {HEIGHT}; input crop '
          f'{np.round(crop, 1).tolist()}', flush=True)

    hands = hand_vertices()
    target, foci, r_focus, r_object = closeup_focus(run, hands)
    dist = max(3.0 * r_focus + 0.05, r_object + 0.30, 0.45)   # outside the object, never closer than 45 cm
    h0 = horizontal(-target[n // 2], up)                     # towards the input camera
    yaw, best = pick_yaw(run, hands, target, foci, up, h0, dist, CLOSEUP_WIDTH, HEIGHT)
    cams = [closeup_camera(target[i], up, h0, yaw, dist) for i in range(n)]
    K_closeup = closeup_focal(foci, cams, CLOSEUP_WIDTH, HEIGHT)
    print(f'close-up: yaw {yaw} deg (best {best}), {dist:.3f} m from the hands, focal {K_closeup[0, 0]:.1f} px',
          flush=True)
    import torch   # loaded by pick_yaw's rasterizer: the free GPU memory decides how many Blender processes run
    torch.cuda.empty_cache()
    gpu_free_gb = torch.cuda.mem_get_info()[0] / 2**30

    colors = object_colors(out, run['object_V'])
    print('object colours: ' + ('the canonical mesh\'s vertex colours' if colors is not None else
                                'none in the canonical mesh, a uniform colour'), flush=True)
    dst = Path(out) / 'render' / 'views.npz'
    dst.parent.mkdir(parents=True, exist_ok=True)
    light_target = np.median(np.asarray(run['V'][::max(1, n // 20)], np.float64).reshape(-1, 3), 0)   # of 'ours'
    np.savez(dst, frames=run['frames'], up=up, floor=floor, width=width, crop=crop, ours_K=K_ours,
             ours_target=light_target,
             closeup_K=K_closeup, closeup_R=np.stack([c[0] for c in cams]), closeup_t=np.stack([c[1] for c in cams]),
             closeup_target=target, yaw=yaw, colors=np.zeros((0, 3), np.uint8) if colors is None else colors,
             gpu_free_gb=gpu_free_gb)
    print(f'views -> {dst} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):   # small matrices: more BLAS threads only cost time
        main(Path(sys.argv[1]))
