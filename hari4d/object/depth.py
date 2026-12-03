"""Hand depth anchor: per frame, the offset dz between the MoGe depth and SAM 3D Body's depth of the hand in contact, so
that MoGe depth minus dz puts that hand at its SAM 3D Body depth. Also an exact CPU z-buffer of the body mesh."""
import json
from pathlib import Path

import numpy as np

from hari4d import config
from hari4d.object.contact import SIDES, NoGateFrame, clip_frames, contact_flags, image_hw, read_mask

HAND_VERTEX_IDS = config.MHR_HAND_VERTEX_IDS
MIN_SAMPLES = 200         # visible vertex samples needed for a dz
SIGMA = 3.0               # Gaussian smoothing of dz over the frames that have one
TOL = 0.01                # m: a vertex within this of the z-buffer is front-most (visible)
DEPTH_VALID = (1e-3, 20.0)
# where a frame's dz comes from (the 'case' of its row in depth_anchor.json)
CASES = ('contact',         # the hand(s) in contact
         'contact_hidden',  # hand(s) in contact hidden while another hand is visible: no dz
         'hands_hidden',    # hand(s) in contact hidden and no other hand visible: the body
         'no_contact',      # no hand in contact: the body
         'no_body',         # no valid SAM 3D Body: no dz
         'no_person_mask')  # no person mask: no dz


def hand_vertices() -> dict:
    """SAM 3D Body vertex ids per hand: the vertices whose dominant skinning joint is in MHR's hand (the wrist-twist
    subtree), precomputed from MHR's LOD1 skinning weights (https://github.com/facebookresearch/MHR)."""
    with np.load(HAND_VERTEX_IDS) as z:
        return {s: np.array(z[f'vert_idx_{s}'], np.int64) for s in SIDES}


# ---------------------------------------------------------------------------------------------------- z-buffer
def raster_depth(P, F, K, hw, chunk=2_000_000) -> np.ndarray:
    """Exact CPU z-buffer of camera-frame vertices P (n, 3) and faces F (m, 3): the z of the front-most triangle
    covering each pixel centre, +inf where none does. No culling; 1/z is interpolated with screen-space barycentrics
    and faces with a vertex at z <= 1e-6 are dropped."""
    H, W = hw
    P = np.asarray(P, np.float64)
    F = np.asarray(F, np.int64)
    z = P[:, 2]
    F = F[(z[F] > 1e-6).all(1)]
    zs = z[F]
    zz = np.where(z > 1e-6, z, 1.0)
    u = K[0, 0] * P[:, 0] / zz + K[0, 2]
    v = K[1, 1] * P[:, 1] / zz + K[1, 2]
    U, V = u[F], v[F]
    x0 = np.maximum(np.ceil(U.min(1) - 0.5), 0).astype(np.int64)
    x1 = np.minimum(np.floor(U.max(1) - 0.5), W - 1).astype(np.int64)
    y0 = np.maximum(np.ceil(V.min(1) - 0.5), 0).astype(np.int64)
    y1 = np.minimum(np.floor(V.max(1) - 0.5), H - 1).astype(np.int64)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    area = (U[:, 1] - U[:, 0]) * (V[:, 2] - V[:, 0]) - (V[:, 1] - V[:, 0]) * (U[:, 2] - U[:, 0])
    idx = np.flatnonzero((nx > 0) & (ny > 0) & (np.abs(area) > 1e-12))
    zbuf = np.full(H * W, np.inf)
    if not len(idx):
        return zbuf.reshape(H, W)
    cnt = nx[idx] * ny[idx]
    cs = np.cumsum(cnt)
    s = 0
    while s < len(idx):                        # chunks of about `chunk` pixel tests
        base = int(cs[s - 1]) if s else 0
        e = max(int(np.searchsorted(cs, base + chunk, side='right')), s + 1)
        t, c = idx[s:e], cnt[s:e]
        rep = np.repeat(np.arange(len(t)), c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        tt = t[rep]
        px = x0[tt] + off % nx[tt]
        py = y0[tt] + off // nx[tt]
        cx, cy = px + 0.5, py + 0.5
        ax, ay, bx, by, qx, qy = U[tt, 0], V[tt, 0], U[tt, 1], V[tt, 1], U[tt, 2], V[tt, 2]
        ar = area[tt]
        w0 = ((bx - cx) * (qy - cy) - (by - cy) * (qx - cx)) / ar
        w1 = ((qx - cx) * (ay - cy) - (qy - cy) * (ax - cx)) / ar
        w2 = 1.0 - w0 - w1
        zi = w0 / zs[tt, 0] + w1 / zs[tt, 1] + w2 / zs[tt, 2]
        ins = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (zi > 0)
        np.minimum.at(zbuf, (py * W + px)[ins], 1.0 / zi[ins])
        s = e
    return zbuf.reshape(H, W)


def raster_camera(K, sx, sy, x0=0, y0=0) -> np.ndarray:
    """K scaled by (sx, sy), with the principal point shifted by +0.5 px (raster_depth samples pixel centres, the
    callers round) and by -(x0, y0), the window origin."""
    K = np.asarray(K, np.float64)
    return np.array([[K[0, 0] * sx, 0.0, K[0, 2] * sx + 0.5 - x0],
                     [0.0, K[1, 1] * sy, K[1, 2] * sy + 0.5 - y0],
                     [0.0, 0.0, 1.0]])


def front_z(V, F, K, sx, sy, hw, x0=0, y0=0) -> np.ndarray:
    """Camera z of the front-most body surface on the hw window with top-left pixel (x0, y0), +inf where no face covers
    it. It matches projecting a vertex X to (round((fx X/Z + cx) sx), round((fy Y/Z + cy) sy))."""
    return raster_depth(V, F, raster_camera(K, sx, sy, x0, y0), hw)


# ---------------------------------------------------------------------------------------------------- the anchor
def choose(samples: dict, body, on: list) -> dict:
    """A frame's dz from the (MoGe - z) samples per side and of the body, given the sides in contact `on`: the pooled
    hands in contact; none if they are too hidden while another hand is visible; else the body.
    Returns dict(case, source, dz, n)."""
    if on:
        pooled = np.concatenate([samples[s] for s in on])
        if pooled.size >= MIN_SAMPLES:
            return dict(case='contact', source=list(on), dz=float(np.median(pooled)), n=int(pooled.size))
        if any(samples[s].size >= MIN_SAMPLES for s in samples if s not in on):
            return dict(case='contact_hidden', source=list(on), dz=None, n=int(pooled.size))
        case = 'hands_hidden'
    else:
        case = 'no_contact'
    n = int(body.size)
    return dict(case=case, source='body', dz=float(np.median(body)) if n >= MIN_SAMPLES else None, n=n)


def anchor(work: Path) -> None:
    """Write object/depth_anchor.json: per frame dz = median(MoGe depth - SAM 3D Body z) over the visible vertices of
    the hands in contact (else of the body without the hands), and dz_smooth, its Gaussian smoothing over the frames
    that have one. Visible means front-most on the body mesh, inside the person mask and outside the object mask."""
    clip = work / 'clip'
    frames = clip_frames(clip)
    img_h, img_w = image_hw(clip)
    body = np.load(clip / 'body_sam3d.npz')
    row_of = {int(x): i for i, x in enumerate(body['frame'])}
    body_ok = body['valid'].astype(bool)
    K = np.asarray(body['K'], float)
    V_all = body['verts_cam']
    faces = np.asarray(body['faces'], np.int64)
    hv = hand_vertices()
    sides = sorted(hv)                         # fixes the order of the per-hand counts in the file
    hands = [hv[s] for s in sides]
    rest = np.setdiff1d(np.arange(V_all.shape[1]), np.concatenate(hands))
    try:
        on, gate_frames = contact_flags(work, frames)
        no_gate = False
    except NoGateFrame as ex:
        print(f'depth anchor: {ex}: the body on every frame', flush=True)
        on, gate_frames, no_gate = {s: np.zeros(len(frames), bool) for s in SIDES}, np.zeros(0, np.int64), True

    raw, n_px, per_hand, extra = [], [], [], []
    for k, f in enumerate(frames):
        in_contact = {s: bool(on[s][k]) for s in sides}
        i = row_of.get(f)
        D = person = None
        if i is not None and body_ok[i]:
            D = np.load(clip / 'moge3_depth' / f'{f:05d}.npy').astype(np.float64)
            person = read_mask(clip / 'human_mask' / f'{f:05d}.png', D.shape)
        if person is None:
            raw.append(np.nan)
            n_px.append(0)
            per_hand.append([0, 0])
            extra.append(dict(contact=in_contact, source=None, case='no_body' if D is None else 'no_person_mask',
                              dz_by_source={**{s: None for s in sides}, 'body': None}, n_px_body=0))
            continue
        H, W = D.shape
        sx, sy = W / float(img_w), H / float(img_h)
        obj = read_mask(clip / 'object_mask' / f'{f:05d}.png', (H, W))
        if obj is None:
            obj = np.zeros_like(person)
        V = V_all[i].astype(np.float64)
        ok = V[:, 2] > 1e-3
        u = np.full(len(V), -1)
        v = np.full(len(V), -1)
        u[ok] = np.round((K[0, 0] * V[ok, 0] / V[ok, 2] + K[0, 2]) * sx).astype(int)
        v[ok] = np.round((K[1, 1] * V[ok, 1] / V[ok, 2] + K[1, 2]) * sy).astype(int)
        inb = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zb = front_z(V, faces, K, sx, sy, (H, W))

        def visible(idx):
            """(MoGe - z) at the visible vertices among idx."""
            idx = idx[inb[idx]]
            uu, vv, zz = u[idx], v[idx], V[idx, 2]
            dd = D[vv, uu]
            vis = ((zz <= zb[vv, uu] + TOL) & person[vv, uu] & ~obj[vv, uu]
                   & (dd > DEPTH_VALID[0]) & (dd < DEPTH_VALID[1]))
            return dd[vis] - zz[vis]
        samples = [visible(idx) for idx in hands]
        per_hand.append([int(x.size) for x in samples])
        body_samples = visible(rest)
        dz_by_source = {s: (float(np.median(x)) if x.size >= MIN_SAMPLES else None) for s, x in zip(sides, samples)}
        dz_by_source['body'] = float(np.median(body_samples)) if body_samples.size >= MIN_SAMPLES else None
        pick = choose(dict(zip(sides, samples)), body_samples, [s for s in sides if in_contact[s]])
        n_px.append(pick['n'])
        raw.append(pick['dz'] if pick['dz'] is not None else np.nan)
        extra.append(dict(contact=in_contact, source=pick['source'], case=pick['case'], dz_by_source=dz_by_source,
                          n_px_body=int(body_samples.size)))

    raw = np.array(raw)
    good = np.isfinite(raw)
    if not good.any():
        raise SystemExit(f'depth anchor: no frame has {MIN_SAMPLES} visible samples of the hand(s) in contact '
                         'or the body')
    # a frame without dz holds the previous one (frames before the first dz take the first)
    held = raw.copy()
    first = int(np.argmax(good))
    held[:first] = raw[first]
    for k in range(first + 1, len(held)):
        if not np.isfinite(held[k]):
            held[k] = held[k - 1]
    idx = np.arange(len(held))
    smooth = np.empty(len(held))
    for k in range(len(held)):
        w = np.exp(-0.5 * ((idx - k) / SIGMA) ** 2) * good
        smooth[k] = float((w * np.nan_to_num(raw)).sum() / w.sum()) if w.sum() > 1e-6 else held[k]

    meta = dict(n=len(frames), n_depth_frames=len(frames), min_samples=MIN_SAMPLES, sigma=SIGMA, tol_m=TOL,
                n_valid=int(good.sum()),
                contact=dict(gate_frames=[int(gate_frames[0]), int(gate_frames[-1])] if len(gate_frames) else None,
                             on_frames={s: int(on[s].sum()) for s in sides}, no_gate_frames=no_gate),
                n_frames_by_case={c: sum(e['case'] == c for e in extra) for c in CASES})
    rows = [dict(frame=f, dz=(None if not np.isfinite(r) else r), n_px=n, n_px_per_hand=p, held=not g, **e)
            for f, r, n, p, g, e in zip(frames, raw.tolist(), n_px, per_hand, good.tolist(), extra)]
    dz_smooth = {str(f): float(x) for f, x in zip(frames, smooth)}
    (work / 'object' / 'depth_anchor.json').write_text(json.dumps(dict(meta=meta, frames=rows, dz_smooth=dz_smooth)))
    print(f'depth anchor: dz on {meta["n_valid"]} of {len(frames)} frames, '
          f'median dz_smooth {np.median(smooth):+.3f} m, frames by case {meta["n_frames_by_case"]}', flush=True)


class AnchoredDepth:
    """Anchored depth map of a frame (float32): MoGe depth minus the frame's dz_smooth, with values below 1 mm, beyond
    20 m or not finite set to 0 (no depth)."""

    def __init__(self, work: Path):
        self.dir = work / 'clip' / 'moge3_depth'
        anchor = json.loads((work / 'object' / 'depth_anchor.json').read_text())
        self.dz = {int(k): float(v) for k, v in anchor['dz_smooth'].items()}

    def __call__(self, frame: int) -> np.ndarray:
        d = np.load(self.dir / f'{frame:05d}.npy').astype(np.float32)
        d = d - self.dz[frame]
        d[(d < 1e-3) | (d > 20.0) | ~np.isfinite(d)] = 0.0
        return d
