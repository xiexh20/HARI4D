"""The pull rule. A hand that is inside the object before TouchNet (PRE, ReachNet's body) and more than 3 mm from it
after TouchNet (POST) has its wrist and finger rotations slerped from PRE toward POST until it is 2.5 mm from the
object. Every other hand keeps POST.

Usage: python -m hari4d.human.pull WORK   (writes WORK/human/body_final.npz)
"""
import os

# CPU only, one thread per library (set before numpy loads): where the bisection stops is sensitive to round-off.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'

import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402   (keep this import order; open3d also loads scipy)
import smplx  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from scipy import ndimage  # noqa: E402

from hari4d import config  # noqa: E402
from hari4d.human.smoothing import smooth_poses  # noqa: E402

torch.set_num_threads(1)

KEYS = ('global_orient', 'body_pose', 'transl', 'betas', 'expression', 'left_hand_pose', 'right_hand_pose')
HANDS = ('L', 'R')
WRIST = {'L': 19, 'R': 20}                 # index in body_pose (SMPL-X joints 20 and 21)
HAND_POSE = {'L': 'left_hand_pose', 'R': 'right_hand_pose'}

SD_PRE_MAX_MM = 0.0      # trigger: inside the object (or on its surface) before TouchNet ...
SD_POST_MIN_MM = 3.0     # ... and beyond the 3 mm contact band after it
STOP_MM = 2.5            # where a pulled hand stops
TOL_MM = 0.02            # bisection tolerance
MAX_IT = 40              # bisection steps per round
MAX_ROUNDS = 4           # moving one hand can push the other hand of its frame out of tolerance: bisect again
GRID = 128               # grid intervals of pass 2's path search
FINAL_TOL_MM = 0.05      # accepted at the end: |sd - 2.5| <= 0.05 and 0 < sd <= 3

# The object solid, as in the evaluation: signed distances within TAU (m) of its box, a voxel fill of VOXEL (m).
TAU = 0.003
VOXEL = 0.005
SEAL_JUMP = 0.5          # use the sealed fill (one closing step) if it adds over 50 % volume (a double-walled shell)
PAD = 2                  # voxels of padding around the grid
# 7 fixed ray directions for the inside test (a rotated Fibonacci sphere: no component near 0, pairs >= 71.6 deg apart)
RAY_DIRS = np.array([[0.602888, 0.752606, 0.264785], [-0.315919, 0.16075, 0.935069],
                     [0.936726, -0.342969, -0.070124], [-0.455997, 0.860979, -0.225347],
                     [-0.292282, -0.873821, 0.388599], [0.250488, -0.037207, -0.967405],
                     [-0.888702, -0.212954, -0.40603]])
RAY_DIRS /= np.linalg.norm(RAY_DIRS, axis=1, keepdims=True)


def mano_hand_vertices():
    """SMPL-X's vertex ids of each MANO hand, {'L', 'R'} -> (778,) int64."""
    with open(config.MANO_SMPLX_VERTEX_IDS, 'rb') as f:
        ids = pickle.load(f, encoding='latin1')
    return {'L': np.asarray(ids['left_hand'], np.int64), 'R': np.asarray(ids['right_hand'], np.int64)}


HAND_VERTICES = mano_hand_vertices()


# ------------------------------------------------------------------------------------------------ rotations
def aa_to_quat(aa):
    """Axis-angle (..., 3) -> unit quaternion (..., 4), [w, x, y, z]."""
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    small = angle < 1e-8
    k = np.where(small, 0.5 - angle * angle / 48.0, np.sin(0.5 * angle) / np.where(small, 1.0, angle))
    return np.concatenate([np.cos(0.5 * angle), aa * k], -1)


def quat_to_aa(q):
    """Unit quaternion (..., 4) -> axis-angle (..., 3), angle in [0, pi]."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., :1])
    small = s < 1e-8
    k = np.where(small, 2.0 / np.maximum(q[..., :1], 1e-12), angle / np.where(small, 1.0, s))
    return q[..., 1:] * k


def slerp(q0, q1, t):
    """Per-row slerp along the shortest arc; t (n,) is broadcast over (n, J, 4)."""
    t = np.asarray(t, np.float64).reshape((-1,) + (1,) * (q0.ndim - 1))
    d = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.clip(np.abs(d), 0.0, 1.0)
    th = np.arccos(d)
    sth = np.sin(th)
    small = sth < 1e-9
    a = np.where(small, 1.0 - t, np.sin((1.0 - t) * th) / np.where(small, 1.0, sth))
    b = np.where(small, t, np.sin(t * th) / np.where(small, 1.0, sth))
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def hand_rotations(W, row, hand):
    """One hand's 16 rotations [wrist, 15 finger joints] in row `row` of the parameters W -> (16, 3) float64."""
    wrist = np.asarray(W['body_pose'][row], np.float64).reshape(21, 3)[WRIST[hand]]
    fingers = np.asarray(W[HAND_POSE[hand]][row], np.float64).reshape(15, 3)
    return np.concatenate([wrist[None], fingers])


def set_hand(P, row, hand, aa):
    """Write one hand's 16 rotations into row `row` of the parameters P (float32, as stored)."""
    a = np.asarray(aa, np.float32)
    j = WRIST[hand]
    P['body_pose'][row, 3 * j:3 * j + 3] = a[0]
    P[HAND_POSE[hand]][row] = a[1:].reshape(45)


# ------------------------------------------------------------------------------------------------ the object solid
def raycasting_scene(V, F):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return scene


def parity_inside(scene, Q):
    """Inside a closed surface: majority vote of the ray-crossing parities along the 7 directions."""
    rays = np.empty((len(Q) * 7, 6), np.float32)
    rays[:, :3] = np.repeat(Q, 7, 0)
    rays[:, 3:] = np.tile(RAY_DIRS, (len(Q), 1))
    hits = scene.count_intersections(o3d.core.Tensor(rays), nthreads=1).numpy().reshape(len(Q), 7)
    return (hits % 2).sum(1) >= 4


def is_closed(F):
    """Every edge is used an even number of times: a closed surface (watertight, or pinched along 4-face edges)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, count = np.unique(e[:, 0] * (int(e.max()) + 1) + e[:, 1], return_counts=True)
    return bool(np.all(count % 2 == 0))


def boundary_loops(F):
    """The boundary half-edges of one component (edges it uses once) and their loops; None unless every boundary vertex
    starts exactly one of them and every loop closes."""
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(he, 1)
    _, inv, count = np.unique(e[:, 0] * (int(F.max()) + 1) + e[:, 1], return_inverse=True, return_counts=True)
    b = he[count[inv.ravel()] == 1]
    if len(b) == 0 or np.unique(b[:, 0], return_counts=True)[1].max() > 1:
        return None
    nxt = {int(u): int(v) for u, v in b}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if v != start:
            return None
        loops.append(loop)
    return b, loops


class ObjectSolid:
    """The object mesh as a solid in the frame of its vertices: signed distances, negative inside.

    Coincident vertices are welded, large open components whose boundary forms clean loops are capped (a fan to each
    loop's centre), and closed shells inside another closed shell are dropped. A point is inside when it falls in the
    filled voxel grid of the surface, or by ray parity near a kept closed shell or a surface that stays open.
    """

    def __init__(self, V, F):
        V = np.asarray(V, np.float64)
        F = np.asarray(F, np.int64)
        # weld the vertices the faces use, on a 1e-8 m grid
        used = np.zeros(len(V), bool)
        used[F] = True
        used = np.flatnonzero(used)
        _, first, inv = np.unique(np.round(V[used] * 1e8).astype(np.int64), axis=0, return_index=True,
                                  return_inverse=True)
        rep = used[first]
        n_welded = len(first)
        welded = np.full(len(V), -1, np.int64)
        welded[used] = inv.ravel()
        Fw = welded[F]
        Vw = V[rep]
        mesh = trimesh.Trimesh(Vw, Fw, process=False)
        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(Fw))
        area = mesh.area_faces
        total = float(area.sum())
        # connected components; cap the large open ones whose boundary loops close it (loop i's centre is n_welded + i)
        loops, comps = [], []
        for c in np.unique(labels):
            fi = np.flatnonzero(labels == c)
            comp = dict(F=Fw[fi], area=float(area[fi].sum()))
            comp['closed'] = is_closed(comp['F'])
            if not comp['closed'] and comp['area'] >= 0.01 * total:
                found = boundary_loops(comp['F'])
                if found is not None:
                    b, comp_loops = found
                    centre = {v: n_welded + len(loops) + i for i, loop in enumerate(comp_loops) for v in loop}
                    caps = np.array([(v, u, centre[u]) for u, v in b], np.int64)
                    if is_closed(np.concatenate([comp['F'], caps])):
                        loops += comp_loops
                        comp.update(F=np.concatenate([comp['F'], caps]), closed=True)
            comps.append(comp)
        Vc = np.concatenate([Vw, np.stack([Vw[loop].mean(0) for loop in loops])]) if loops else Vw
        for comp in comps:
            comp['vid'] = np.unique(comp['F'])
            comp['vol'] = float(trimesh.Trimesh(Vc, comp['F'], process=False).volume) if comp['closed'] else 0.0
        # drop the closed shells that lie inside another closed shell (16 random vertices of each, tested by ray parity)
        closed = [c for c in comps if c['closed'] and abs(c['vol']) >= 1e-9]
        closed.sort(key=lambda c: -np.prod(Vc[c['vid']].max(0) - Vc[c['vid']].min(0)))
        scenes = [raycasting_scene(Vc, c['F']) for c in closed]
        rng = np.random.default_rng(0)
        enclosed = [False] * len(closed)
        for i, c in enumerate(closed):
            test = c['vid'] if len(c['vid']) <= 16 else rng.choice(c['vid'], 16, replace=False)
            for j, other in enumerate(closed):
                if j == i or enclosed[j]:
                    continue
                lo, hi = Vc[other['vid']].min(0), Vc[other['vid']].max(0)
                if np.any(Vc[test].min(0) < lo) or np.any(Vc[test].max(0) > hi):
                    continue
                if parity_inside(scenes[j], Vc[test]).all():
                    enclosed[i] = True
                    break
        kept_closed = [c['F'] for c, e in zip(closed, enclosed) if not e]
        still_open = [c['F'] for c in comps if not c['closed'] and c['area'] >= 0.01 * total]
        keep_F = np.concatenate(kept_closed + [c['F'] for c in comps if not c['closed']]
                                + [c['F'] for c in comps if c['closed'] and abs(c['vol']) < 1e-9])
        all_F = np.concatenate([c['F'] for c in comps])

        self.closed_scenes = []
        for Fk in kept_closed:
            vid = np.unique(Fk)
            self.closed_scenes.append((Vc[vid].min(0), Vc[vid].max(0), raycasting_scene(Vc, Fk)))
        self.open_scene = raycasting_scene(Vc, np.concatenate(still_open)) if still_open else None
        self.dist_scene = raycasting_scene(Vc, keep_F)
        kv = np.unique(keep_F)
        self.lo, self.hi = Vc[kv].min(0), Vc[kv].max(0)

        # the voxel fill of the whole surface, as built and after one closing step
        lo = (np.floor(Vc.min(0) / VOXEL) - 0.5) * VOXEL        # voxel faces at (k + 1/2) * VOXEL: centres at k * VOXEL
        hi = (np.ceil(Vc.max(0) / VOXEL) + 0.5) * VOXEL
        shape = tuple(np.round((hi - lo) / VOXEL).astype(int) + 1)
        tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vc),
                                       o3d.utility.Vector3iVector(all_F.astype(np.int32)))
        grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(tm, VOXEL, lo, hi)
        ijk = np.asarray([v.grid_index for v in grid.get_voxels()], np.int64).reshape(-1, 3)
        surface = np.zeros(shape, bool)
        surface[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        surface = np.pad(surface, PAD)
        filled = ndimage.binary_fill_holes(surface)
        sealed = ndimage.binary_fill_holes(
            ndimage.binary_closing(surface, structure=ndimage.generate_binary_structure(3, 1), iterations=1))
        n0, n1 = int(filled.sum()), int(sealed.sum())
        jump = (n1 / n0 - 1) if n0 else 0.0
        self.voxels = (sealed if jump > SEAL_JUMP else filled) & ~surface
        self.origin = lo + VOXEL / 2 - PAD * VOXEL               # the centre of voxel 0 of the padded grid

    def voxel_inside(self, Q):
        idx = np.floor((Q - self.origin) / VOXEL + 0.5).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.asarray(self.voxels.shape)), 1)
        out = np.zeros(len(Q), bool)
        out[ok] = self.voxels[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return out

    def inside(self, Q):
        ins = self.voxel_inside(Q)
        for lo, hi, scene in self.closed_scenes:
            m = ~ins & np.all((Q >= lo) & (Q <= hi), 1)
            if m.any():
                ins[m] = parity_inside(scene, Q[m])
        if self.open_scene is not None:
            m = ~ins & np.all((Q >= self.lo) & (Q <= self.hi), 1)
            if m.any():
                ins[m] = parity_inside(self.open_scene, Q[m])
        return ins

    def distance(self, Q):
        """Unsigned distance to the surface."""
        Q = o3d.core.Tensor(np.ascontiguousarray(Q, np.float32))
        return self.dist_scene.compute_distance(Q, nthreads=1).numpy().astype(np.float64)

    def sd(self, Q):
        d = self.distance(Q)
        return np.where(self.inside(Q), -d, d)


def min_sd(solid, Q):
    """Smallest signed distance (m) over the points Q, signing only the points within TAU of the solid's box; when no
    point is within TAU of the object, the exact unsigned distance."""
    near = np.all((Q >= solid.lo - TAU) & (Q <= solid.hi + TAU), 1)
    sd = np.full(len(Q), np.inf)
    if near.any():
        sd[near] = solid.sd(Q[near])
    m = float(sd.min())
    if not m <= TAU:
        m = float(solid.distance(Q).min())
    return m


def hand_sd_mm(V, frames, obj_R, obj_t, solid, hands=HANDS):
    """Min signed distance (mm) of each hand of body V[i] to the object posed at frame frames[i] -> (n, len(hands))."""
    out = np.empty((len(frames), len(hands)))
    for i, f in enumerate(frames):
        Q = (np.asarray(V[i], np.float64) - obj_t[f]) @ obj_R[f]          # the body in the object's frame
        for k, h in enumerate(hands):
            out[i, k] = min_sd(solid, Q[HAND_VERTICES[h]]) * 1e3
    return out


# ------------------------------------------------------------------------------------------------ SMPL-X
def smplx_model(batch_size):
    return smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False, flat_hand_mean=True,
                       batch_size=batch_size)


def smplx_vertices(W, model=None):
    """SMPL-X vertices (float32) of every row of the parameters W, jaw and eyes at zero. All rows go in one batch, since
    the batch size changes the last bits; a new model is built unless one is given."""
    n = len(W['frames'])
    if model is None:
        model = smplx_model(n)
    P = {k: torch.as_tensor(np.asarray(W[k], np.float32)) for k in KEYS}
    z3 = torch.zeros(n, 3)
    with torch.no_grad():
        out = model(**P, jaw_pose=z3, leye_pose=z3, reye_pose=z3)
    return out.vertices.numpy()


# ------------------------------------------------------------------------------------------------ the rule
class Refused(Exception):
    """A pass ended with a pulled hand outside the accepted band, or with a hand kept at TouchNet inside the object."""


def pull_pass(pre, post, mesh_V, mesh_F, obj_R, obj_t, search):
    """One pass over the clip -> new parameters (POST's where no hand moved). Pass 1 (search False) bisects each
    triggered hand's slerp from PRE (w = 0) to POST (w = 1). Pass 2 (search True) also searches the slerp path of every
    hand the bisection cannot stop, and keeps a hand at POST when its path has no stop."""
    n_frames = len(post['frames'])
    V_pre = smplx_vertices(pre)
    V_post = smplx_vertices(post)
    solid = ObjectSolid(mesh_V, mesh_F)
    sd_pre = hand_sd_mm(V_pre, range(n_frames), obj_R, obj_t, solid)
    sd_post = hand_sd_mm(V_post, range(n_frames), obj_R, obj_t, solid)
    trig = (sd_pre <= SD_PRE_MAX_MM) & (sd_post > SD_POST_MIN_MM)
    hf = [(r, h) for r in range(n_frames) for k, h in enumerate(HANDS) if trig[r, k]]   # triggered (frame, hand) pairs
    fr = np.array(sorted({r for r, _ in hf}), np.int64)        # frames with a triggered hand
    slot = {int(r): i for i, r in enumerate(fr)}               # frame -> row in the sub-batch
    n = len(hf)
    kept = np.zeros(n, bool)                                   # pass 2 found no stop: the hand keeps POST
    if n:
        base = {k: np.array(post[k][fr], copy=True) for k in KEYS}
        base['frames'] = np.asarray(post['frames'][fr])
        a0 = np.stack([hand_rotations(pre, r, h) for r, h in hf])
        a1 = np.stack([hand_rotations(post, r, h) for r, h in hf])
        q0 = np.stack([aa_to_quat(a) for a in a0])
        q1 = np.stack([aa_to_quat(a) for a in a1])
        sub_model = smplx_model(len(fr))

        def params_at(w):
            """The sub-batch's parameters with hand i at slerp fraction w[i]."""
            P = {k: np.array(v, copy=True) for k, v in base.items()}
            blend = quat_to_aa(slerp(q0, q1, w))
            for i, (r, h) in enumerate(hf):
                set_hand(P, slot[r], h, a1[i] if w[i] == 1.0 else a0[i] if w[i] == 0.0 else blend[i])
            return P

        def stop_sd(w, sel):
            """sd (mm) of the hands `sel`, with every hand at w."""
            V = smplx_vertices(params_at(w), sub_model)
            return np.array([hand_sd_mm(V[[slot[hf[i][0]]]], [hf[i][0]], obj_R, obj_t, solid, hands=(hf[i][1],))[0, 0]
                             for i in sel])

        def path_search(stuck, w):
            """Pass 2: each stuck hand's first stop on its slerp path from POST toward PRE, on a grid of GRID intervals
            (a grid point within the tolerance, or a bisected interval that crosses STOP_MM), the other hands held at w.
            A hand with no stop keeps POST (w = 1). Updates w and kept in place."""
            grid = np.linspace(0.0, 1.0, GRID + 1)
            groups, seen = [[], []], set()                     # a frame's second stuck hand goes to the second group
            for i in stuck:
                groups[1 if hf[i][0] in seen else 0].append(int(i))
                seen.add(hf[i][0])
            for grp in groups:
                if not grp:
                    continue
                sd_grid = np.empty((len(grp), GRID + 1))
                for g in range(GRID + 1):
                    wt = w.copy()
                    wt[grp] = grid[g]
                    sd_grid[:, g] = stop_sd(wt, grp)
                cands = []                                     # each hand's candidate stops, from POST toward PRE
                for a in range(len(grp)):
                    c = []
                    for g in range(GRID, 0, -1):
                        if abs(sd_grid[a, g] - STOP_MM) <= TOL_MM:
                            c.append(('hit', grid[g], grid[g]))
                        elif sd_grid[a, g] > STOP_MM and sd_grid[a, g - 1] < STOP_MM:
                            c.append(('bracket', grid[g - 1], grid[g]))
                    if abs(sd_grid[a, 0] - STOP_MM) <= TOL_MM:
                        c.append(('hit', grid[0], grid[0]))
                    cands.append(c)
                # bisect all current brackets together; when one fails, the hand moves on to its next candidate
                pos, bracket, found, done = [0] * len(grp), [None] * len(grp), [None] * len(grp), [False] * len(grp)
                while True:
                    for a in range(len(grp)):
                        while not done[a] and bracket[a] is None:
                            if pos[a] >= len(cands[a]):
                                done[a] = True
                            elif cands[a][pos[a]][0] == 'hit':
                                found[a], done[a] = float(cands[a][pos[a]][1]), True
                            else:
                                bracket[a] = [cands[a][pos[a]][1], cands[a][pos[a]][2], 0]
                    active = [a for a in range(len(grp)) if not done[a]]
                    if not active:
                        break
                    wt = w.copy()
                    for a in active:
                        wt[grp[a]] = 0.5 * (bracket[a][0] + bracket[a][1])
                    for a, v in zip(active, stop_sd(wt, [grp[a] for a in active])):
                        wm = float(wt[grp[a]])
                        bracket[a][2] += 1
                        if abs(v - STOP_MM) <= TOL_MM:
                            found[a], done[a], bracket[a] = wm, True, None
                        else:
                            if v > STOP_MM:
                                bracket[a][1] = wm
                            else:
                                bracket[a][0] = wm
                            if bracket[a][2] >= MAX_IT:
                                bracket[a] = None
                                pos[a] += 1
                for a, i in enumerate(grp):
                    if found[a] is None:
                        w[i], kept[i] = 1.0, True
                    else:
                        w[i] = found[a]

        lo, hi, w = np.zeros(n), np.ones(n), np.ones(n)
        todo = np.ones(n, bool)
        searched = np.zeros(n, bool)                           # hands that needed the path search keep using it
        for _ in range(MAX_ROUNDS):
            act = todo & ~searched
            lo[act], hi[act] = 0.0, 1.0
            k = 0
            while act.any() and k < MAX_IT:
                k += 1
                w[act] = 0.5 * (lo[act] + hi[act])
                sd = stop_sd(w, range(n))
                ok = np.abs(sd - STOP_MM) <= TOL_MM
                up = act & ~ok & (sd > STOP_MM)
                down = act & ~ok & (sd < STOP_MM)
                hi[up], lo[down] = w[up], w[down]
                act &= ~ok
            stuck = act | (todo & searched)                    # bisection used all MAX_IT steps, or searched before
            if search and stuck.any():
                searched |= stuck
                path_search(np.flatnonzero(stuck), w)
                sd = stop_sd(w, range(n))
            todo = ~(np.abs(sd - STOP_MM) <= TOL_MM) & ~kept   # sd of the last evaluation, every hand at its final w
            if not todo.any():
                break
        P = params_at(w)

    kept_hf = [hf[i] for i in np.flatnonzero(kept)]
    if kept_hf:                                                # the hands kept at POST leave the sub-batch
        hf = [hf[i] for i in np.flatnonzero(~kept)]
        fr_moved = np.array(sorted({r for r, _ in hf}), np.int64)
        P = {k: v[[slot[int(r)] for r in fr_moved]] for k, v in P.items()}
        fr, slot = fr_moved, {int(r): i for i, r in enumerate(fr_moved)}
        n = len(hf)

    # one forward of the new parameters; frames without a moved hand stay POST
    V_out = np.array(V_post, copy=True)
    new = {k: np.array(post[k], copy=True) for k in KEYS}
    new['frames'] = np.asarray(post['frames'])
    if n:
        for k in KEYS:
            new[k][fr] = P[k]
        V_out[fr] = smplx_vertices(new)[fr]
        sd_after = hand_sd_mm(V_out[fr], fr, obj_R, obj_t, solid)
        sd_end = np.array([sd_after[slot[r], HANDS.index(h)] for r, h in hf])
        bad = (np.abs(sd_end - STOP_MM) > FINAL_TOL_MM) | (sd_end <= 0.0) | (sd_end > SD_POST_MIN_MM)
        if bad.any():
            raise Refused(f'{int(bad.sum())} pulled hands end outside {STOP_MM} +- {FINAL_TOL_MM} mm or '
                          f'(0, {SD_POST_MIN_MM}] mm: '
                          f'{[(hf[i], round(float(sd_end[i]), 4)) for i in np.flatnonzero(bad)[:5]]}')
    if kept_hf:
        sd_kept = hand_sd_mm(np.stack([V_out[r] for r, _ in kept_hf]), [r for r, _ in kept_hf], obj_R, obj_t, solid)
        for j, (r, h) in enumerate(kept_hf):
            if sd_kept[j, HANDS.index(h)] <= 0.0:
                raise Refused(f'the hand {h} of frame {r}, kept at TouchNet, ends inside the object '
                              f'(sd {sd_kept[j, HANDS.index(h)]:.4f} mm)')
    print(f'pass {2 if search else 1}: {n} hands pulled' + (f', {len(kept_hf)} kept at TouchNet' if kept_hf else ''),
          flush=True)
    return new


def pull(pre, post, mesh_V, mesh_F, obj_R, obj_t):
    """Pass 1; if it is refused, pass 2 from the start."""
    try:
        return pull_pass(pre, post, mesh_V, mesh_F, obj_R, obj_t, search=False)
    except Refused as e:
        print(f'pass 1 refused: {e}', flush=True)
    return pull_pass(pre, post, mesh_V, mesh_F, obj_R, obj_t, search=True)


# ------------------------------------------------------------------------------------------------ inputs
def object_poses(path, frames, sigma=config.OBJECT_SMOOTH_SIGMA_FRAMES):
    """The filled track's object pose at each of `frames`, smoothed over time -> R (n, 3, 3), t (n, 3)."""
    poses = {int(k): np.asarray(v, np.float64) for k, v in json.loads(Path(path).read_text()).items()}
    frames = [int(f) for f in frames]
    return smooth_poses(np.stack([poses[f][:3, :3] for f in frames]), np.stack([poses[f][:3, 3] for f in frames]),
                        sigma)


def main(work: Path):
    human = work / 'human'
    with np.load(human / 'body_touchnet.npz') as z:
        post = {k: z[k] for k in z.files}
    with np.load(human / 'reachnet.npz') as z:                 # ReachNet's body at POST's frames, float32 like POST
        row = {int(f): i for i, f in enumerate(z['frames'])}
        rows = np.array([row[int(f)] for f in post['frames']])
        pre = {k: np.asarray(z[k])[rows].astype(np.float32) for k in KEYS}
    pre['frames'] = post['frames']
    mesh = trimesh.load(str(work / 'object' / 'object_mesh.obj'), force='mesh', process=False)
    obj_R, obj_t = object_poses(human / 'filled_track' / 'poses.json', post['frames'])
    # float32 vertices, as the evaluation's solid stores them
    new = pull(pre, post, np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32), obj_R, obj_t)
    out = dict(post)                                           # POST's keys, in order, with the new parameters
    out.update({k: np.asarray(new[k], post[k].dtype) for k in KEYS})
    np.savez_compressed(human / 'body_final.npz', **out)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
