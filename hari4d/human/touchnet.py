"""TouchNet on one clip: refines each hand's fingers and wrist rotation against the object surface. The left hand runs
mirrored into the right hand's convention (x -> -x, rotations S R S with S = diag(-1, 1, 1)) and is saved that way."""
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy import ndimage
from scipy.spatial.transform import Rotation

from hari4d import config
from hari4d.human.smoothing import smooth_poses
from hari4d.human.visibility import visible_frames
from hari4d.human.writein import keep_frames
from hari4d.models.touchnet import N_TOKENS, TOKEN_FRAME, SmplxHand, TouchNet, hand_joints, hand_vertex_ids

SIDES = ('R', 'L')
HAND = {'R': 'right', 'L': 'left'}
MIRROR = np.array([-1.0, 1.0, 1.0])
CONJ6 = np.array([1.0, -1.0, -1.0, -1.0, 1.0, 1.0])     # S R S on a 6D rotation (the first two columns of R)
N_SAMPLES = 64          # object samples per token
SURFACE_POINTS = 4000   # samples of the object's outer surface
# Per finger, in SMPL-X hand_pose order (index, middle, pinky, ring, thumb): its three joints and tip in J21.
FINGERS_J21 = ((5, 6, 7, 8), (9, 10, 11, 12), (17, 18, 19, 20), (13, 14, 15, 16), (1, 2, 3, 4))


def run(work: Path):
    """Write WORK/human/touchnet_{R,L}.npz {frames, g6 (wrist rotation, 6D), p6 (15 finger rotations, 6D)}."""
    work = Path(work)
    device = 'cuda'
    ckpt = torch.load(config.CKPT_TOUCHNET, map_location='cpu', weights_only=True)
    net = TouchNet(**ckpt['config'])
    net.load_state_dict(ckpt['model'])
    net.to(device).eval()
    with np.load(config.SMPLX_NEUTRAL, allow_pickle=True) as z:
        smplx = {k: z[k] for k in ('v_template', 'shapedirs', 'J_regressor', 'weights', 'posedirs', 'kintree_table')}
    prototype = np.asarray(json.loads(config.FINGER_PROTOTYPE.read_text())['R'], np.float64)   # (2, 15, 3, 3): R, L

    frames = keep_frames(work)
    R_obj, T_obj = object_track(work, frames)
    mesh = trimesh.load(str(work / 'object' / 'object_mesh.obj'), force='mesh', process=False)
    points, normals = outer_surface(mesh, SolidSDF(mesh, device), device)
    # the outer surface posed on every frame
    surface = (np.einsum('pk,bjk->bpj', points, R_obj) + T_obj[:, None], np.einsum('pk,bjk->bpj', normals, R_obj))
    for side in SIDES:
        g6, p6 = refine_hand(net, work, side, frames, surface, smplx, prototype, device)
        np.savez(work / 'human' / f'touchnet_{side}.npz', frames=np.array(frames), g6=g6.cpu().numpy(),
                 p6=p6.cpu().numpy())


@torch.no_grad()
def refine_hand(net, work, side, frames, surface, smplx, prototype, device):
    """TouchNet on one hand over the whole clip -> g6 (N, 6), p6 (N, 90). `surface` holds the object's outer-surface
    points and normals (N, P, 3) posed on every frame."""
    left = side == 'L'
    n, win = len(frames), net.window

    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.float32)

    def mirrored(x):
        return x * MIRROR if left else x

    # ReachNet's wrist rotation and contact flag, and the SMPL-X wrist position of its body (the anchor arm)
    reach = np.load(work / 'human' / 'reachnet.npz')
    reach_rows = rows_of(reach['frames'], frames)
    R_wr = np.asarray(reach[f'R_wr_{side}'], np.float64)
    g6 = np.concatenate([R_wr[..., 0], R_wr[..., 1]], -1)[reach_rows]
    g6 = gpu((g6 * CONJ6 if left else g6).astype(np.float32))
    contact = gpu(np.asarray(reach[f'con_{side}'], np.float32)[reach_rows])
    with np.load(work / 'human' / 'anchor_arm.npz') as z:
        anchor = gpu(mirrored(z['J'].astype(np.float64)[rows_of(z['clip_frames'], frames), 20 if left else 21]))
    hidden_np = ~np.asarray(visible_frames(work, side, frames), bool)
    hidden = torch.as_tensor(hidden_np, device=device)
    # the smoothed SMPL-X fingers and the clip's own rest hand (betas + expression)
    params = np.load(work / 'human' / 'smoothed' / 'smplx_params.npz')
    rows = rows_of(params['frames'], frames)
    aa = np.asarray(params[f'{HAND[side]}_hand_pose'])[rows].astype(np.float64).reshape(n * 15, 3)
    fingers = torch.as_tensor(Rotation.from_rotvec(aa).as_matrix().reshape(n, 15, 3, 3), device=device,
                              dtype=torch.float32)
    ids = hand_vertex_ids(config.MANO_SMPLX_VERTEX_IDS, HAND[side])
    J0, V0 = (gpu(x) for x in rest_hands(smplx, params['betas'][rows], params['expression'][rows], ids, HAND[side]))
    hand = SmplxHand(smplx, ids, HAND[side]).to(device)
    surf_pts, surf_nrm = gpu(mirrored(surface[0])), gpu(mirrored(surface[1]))

    # g6 and p6 are in the network's (mirrored) space; G_own and R_own in the hand's own convention, which SmplxHand
    # and the finger prototype use
    S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device))
    conj = (lambda R: S @ R @ S) if left else (lambda R: R)
    p6 = R_to_rot6d(conj(fingers).reshape(-1, 3, 3)).reshape(n, 15, 6)
    R_wrist = rot6d_to_R(g6)
    G_own = conj(R_wrist)
    R_own = conj(rot6d_to_R(p6.reshape(-1, 6)).reshape(n, 15, 3, 3))
    # hidden frames: slerp between the visible frames around them, over the whole clip
    proto = torch.as_tensor(prototype[1 if left else 0], device=device, dtype=torch.float32)
    R_own = infill_hidden(R_own, hidden_np, proto)
    p6 = torch.where(hidden[:, None, None], R_to_rot6d(conj(R_own).reshape(-1, 3, 3)).reshape(n, 15, 6), p6)

    # Windows of `win` frames every win // 2 frames, the last one ending on the last frame. A window keeps its middle
    # half (the first and last windows also their outer ends), and each frame averages the windows that keep it.
    starts = list(range(0, max(1, n - win + 1), win // 2))
    if starts[-1] != n - win and n >= win:
        starts.append(n - win)
    disp_sum = torch.zeros(n, N_TOKENS, 3, device=device)
    count = torch.zeros(n, 1, 1, device=device)
    wrist_sum = torch.zeros(n, 3, device=device)
    for st in starts:
        sl = slice(st, st + win)
        m = min(win, n - st)
        J21, A = hand(G_own[sl], R_own[sl], J0[sl], V0[sl])
        R_tok, x_tok = A[:, TOKEN_FRAME, :3, :3], J21[:, 1:]
        wrist = J21[:, :1]
        # the object relative to the body's SMPL-X wrist (anchor), placed at the hand model's wrist
        pts, nrm, near = nearest_samples(surf_pts[sl] - anchor[sl][:, None] + wrist, surf_nrm[sl], x_tok,
                                         net.sensor_radius)
        pts = torch.einsum('bjkc,bjcd->bjkd', pts - x_tok[:, :, None], R_tok)
        nrm = torch.einsum('bjkc,bjcd->bjkd', nrm, R_tok)
        joints = torch.einsum('bjc,bcd->bjd', x_tok - wrist, A[:, 0, :3, :3])
        tok = net.tokens(joints[None], pts[None], nrm[None], near[None])
        hid, con = hidden[sl][None], contact[sl][None]
        if m < win:                     # a clip shorter than the window is padded with hidden frames
            tok = torch.cat([tok, tok.new_zeros((1, win - m) + tuple(tok.shape[2:]))], 1)
            hid = torch.cat([hid, hid.new_ones((1, win - m))], 1)
            con = torch.cat([con, con.new_zeros((1, win - m))], 1)
        disp, v = net(tok, hid, con)
        disp, v = disp[0, :m], v[0, :m]
        disp = torch.einsum('bjc,bjcd->bjd', disp, R_tok.transpose(-1, -2))
        c0 = 0 if st == 0 else win // 4
        c1 = m if st == starts[-1] else win - win // 4
        disp_sum[st + c0:st + c1] += disp[c0:c1]
        wrist_sum[st + c0:st + c1] += v[c0:c1]
        count[st + c0:st + c1] += 1

    D = torch.cat([torch.zeros(n, 1, 3, device=device), disp_sum / count.clamp_min(1)], 1)
    J21, _ = hand(G_own, R_own, J0, V0)
    p6 = rebuild_fingers(R_wrist, p6, J21, D)
    # turn the wrist by the capped axis-angle; where the turn is zero, keep ReachNet's 6D as it is
    w = cap_rotation(wrist_sum / count[:, :, 0].clamp_min(1), net.wrist_cap)
    R_out = R_wrist + R_wrist @ so3_expm1(w)
    g6 = torch.where((w == 0).all(-1)[:, None], g6, R_to_rot6d(R_out))
    print(f'TouchNet {side}: {n} frames, {int(hidden_np.sum())} hidden', flush=True)
    return g6, p6.reshape(n, 90).float()


# ------------------------------------------------------------------------------------------------ inputs
def object_track(work, frames):
    """Smoothed object rotations (N, 3, 3) and translations (N, 3) on `frames`."""
    poses = json.loads((work / 'human' / 'filled_track' / 'poses.json').read_text())
    track = {int(k): np.array(v) for k, v in poses.items()}
    R = np.stack([track[f][:3, :3] for f in frames]).astype(np.float64)
    T = np.stack([track[f][:3, 3] for f in frames]).astype(np.float64)
    return smooth_poses(R, T, config.OBJECT_SMOOTH_SIGMA_FRAMES)


def rows_of(stored, frames):
    """Row of each frame in a saved `frames` array."""
    row = {int(f): i for i, f in enumerate(np.asarray(stored).astype(np.int64))}
    return np.array([row[int(f)] for f in frames])


def rest_hands(smplx, betas, expression, ids, side):
    """Rest-pose hand joints J0 (N, 16, 3) and vertices V0 (N, 778, 3) at each frame's betas and expression, computed in
    float64 and cast to float32 once."""
    joints, _ = hand_joints(smplx, side)
    shapedirs = np.concatenate([smplx['shapedirs'][:, :, :10], smplx['shapedirs'][:, :, 300:310]], -1)
    shapedirs = shapedirs.astype(np.float32).astype(np.float64)
    v_template = np.asarray(smplx['v_template'], np.float64)
    regressor = smplx['J_regressor'].astype(np.float64)
    J0, V0 = [], []
    for b, e in zip(betas, expression):
        coeffs = np.concatenate([np.asarray(b, np.float64).reshape(10), np.asarray(e, np.float64).reshape(10)])
        vt = v_template + np.einsum('vkl,l->vk', shapedirs, coeffs)
        J0.append((regressor @ vt)[list(joints)])
        V0.append(vt[ids])
    return (torch.as_tensor(np.stack(J0), dtype=torch.float32).numpy(),
            torch.as_tensor(np.stack(V0), dtype=torch.float32).numpy())


# ------------------------------------------------------------------------------------------------ object surface
class SolidSDF:
    """Signed distance to the object as a solid (> 0 outside, metres, mesh frame), robust to internal shells and open
    seams: the surface is voxelised, the outside is flood-filled from the grid border, and the rest is inside."""

    def __init__(self, mesh, device):
        sd, lo, vox = solid_grid(mesh)
        self.vol = torch.as_tensor(sd, device=device, dtype=torch.float32)
        self.lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
        self.vox = vox

    def __call__(self, Q):
        """Q (..., 3) -> trilinear signed distance (...); points outside the grid are clamped to it."""
        g = (Q - self.lo) / self.vox
        D = torch.tensor(self.vol.shape, device=Q.device)
        g = g.clamp(min=torch.zeros(3, device=Q.device), max=(D - 1.001).float())
        g0 = g.floor().long()
        f = g - g0.float()
        v = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[..., 0] if dx else 1 - f[..., 0])
                         * (f[..., 1] if dy else 1 - f[..., 1])
                         * (f[..., 2] if dz else 1 - f[..., 2]))
                    v = v + w * self.vol[g0[..., 0] + dx, g0[..., 1] + dy, g0[..., 2] + dz]
        return v


def solid_grid(mesh, vox=None, min_ratio=0.35):
    """-> (signed distance grid (float32), its corner, voxel size). Seams are closed by dilating the surface by 1, 2, 3,
    5 or 8 voxels (and eroding back) until the solid is thick enough; failing that, the convex hull is the solid."""
    if vox is None:
        # ~96 voxels across the smallest extent, clamped to [0.5 mm, 4 mm]; the grid capped near 420^3
        ext = mesh.bounds[1] - mesh.bounds[0]
        vox = float(np.clip(ext.min() / 96.0, 0.0005, 0.004))
        vox = max(vox, float(ext.max() / 420.0))
    lo = mesh.bounds[0] - 10 * vox
    hi = mesh.bounds[1] + 10 * vox
    dims = np.ceil((hi - lo) / vox).astype(int)
    surf = np.zeros(dims, bool)
    n = int(min(mesh.area / (vox * vox) * 24, 12_000_000))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    ijk = np.clip(((pts - lo) / vox).astype(int), 0, dims - 1)
    surf[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    half_min = (hi - lo).min() / 2 - 10 * vox
    for close in (1, 2, 3, 5, 8):
        barrier = ndimage.binary_dilation(surf, iterations=close)
        outside = np.zeros(dims, bool)
        outside[0, :, :] = outside[-1, :, :] = True
        outside[:, 0, :] = outside[:, -1, :] = True
        outside[:, :, 0] = outside[:, :, -1] = True
        outside &= ~barrier
        solid = ~ndimage.binary_propagation(outside, mask=~barrier)
        if close > 1:
            solid = ndimage.binary_erosion(solid, iterations=close - 1)
            solid |= surf
        inner = ndimage.distance_transform_edt(solid, sampling=vox)
        if inner.max() >= min_ratio * half_min:
            break
    if inner.max() < min_ratio * half_min:
        print('warning: the object mesh could not be sealed; its convex hull is used as the solid', flush=True)
        return solid_grid(mesh.convex_hull, vox=vox, min_ratio=0.0)
    outer = ndimage.distance_transform_edt(~solid, sampling=vox)
    return (outer - inner).astype(np.float32), lo, float(vox)


def outer_surface(mesh, sdf, device, n=SURFACE_POINTS):
    """n samples of the outer surface (|sd| < 6 mm, which drops inner shells) with normals from the SDF gradient (the
    mesh's face winding is not reliable) -> points, normals (n, 3) float32."""
    S, _ = trimesh.sample.sample_surface(mesh, n * 4, seed=0)
    sd = sdf(torch.as_tensor(np.asarray(S, np.float32), device=device)[None])[0].cpu().numpy()
    S = np.asarray(S)[np.abs(sd) < 0.006].astype(np.float32)
    if len(S) < n:
        S = np.concatenate([S, S[np.random.RandomState(0).choice(len(S), n - len(S))]])
    S = S[np.random.RandomState(0).choice(len(S), n, replace=False)]
    Sq = torch.as_tensor(S, device=device)
    eps = 0.004
    g = torch.stack([sdf((Sq + eps * torch.eye(3, device=device)[k])[None])[0]
                     - sdf((Sq - eps * torch.eye(3, device=device)[k])[None])[0] for k in range(3)], -1)
    return S, torch.nn.functional.normalize(g, dim=-1).cpu().numpy().astype(np.float32)


def nearest_samples(points, normals, centers, radius, k=N_SAMPLES):
    """points / normals (B, P, 3), centers (B, J, 3) -> the k nearest samples of each center: points and normals
    (B, J, k, 3), and whether each lies within radius (B, J, k)."""
    dk, ik = torch.cdist(centers, points).topk(k, largest=False)
    idx = ik[..., None].expand(-1, -1, -1, 3)
    pts = torch.gather(points[:, None].expand(-1, centers.shape[1], -1, -1), 2, idx)
    nrm = torch.gather(normals[:, None].expand(-1, centers.shape[1], -1, -1), 2, idx)
    return pts, nrm, dk < radius


# ------------------------------------------------------------------------------------------------ rotations
def rot6d_to_R(x):
    """(..., 6) the first two columns -> (..., 3, 3) (Gram-Schmidt)."""
    a, b = x[..., :3], x[..., 3:]
    c1 = torch.nn.functional.normalize(a, dim=-1)
    c2 = torch.nn.functional.normalize(b - (c1 * b).sum(-1, True) * c1, dim=-1)
    return torch.stack([c1, c2, torch.linalg.cross(c1, c2)], -1)


def R_to_rot6d(R):
    return torch.cat([R[..., 0], R[..., 1]], -1)


def skew(k):
    z = torch.zeros_like(k[..., 0])
    return torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1),
                        torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)


def so3_log(R):
    """(..., 3, 3) -> (..., 3) axis-angle (angles below ~179 deg; finger rotations stay far below)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    th = torch.acos(((tr - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = torch.sin(th)
    k = torch.where(s.abs() > 1e-6, th / (2.0 * s.clamp_min(1e-12)), 0.5 + th * th / 12.0)
    return w * k[..., None]


def so3_exp(w):
    """(..., 3) axis-angle -> (..., 3, 3) (Rodrigues)."""
    th = w.norm(dim=-1, keepdim=True)
    K = skew(w / th.clamp_min(1e-12))
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return eye + s * K + (1.0 - c) * (K @ K)


def so3_expm1(w):
    """(..., 3) axis-angle -> exp(skew(w)) - I = A K + B K^2, with K = skew(w), A = sin(t) / t and
    B = (1 - cos(t)) / t^2 (Taylor series for t^2 < 1e-6), so that R + R expm1(w) is exactly R at w = 0."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([torch.stack([o, -z, y], -1), torch.stack([z, o, -x], -1), torch.stack([-y, x, o], -1)], -2)
    t2 = (w * w).sum(-1)[..., None, None]
    small = t2 < 1e-6
    ts = torch.where(small, torch.ones_like(t2), t2)
    t = torch.sqrt(ts)
    A = torch.where(small, 1.0 - t2 / 6.0, torch.sin(t) / t)
    B = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(t)) / ts)
    return A * K + B * (K @ K)


def cap_rotation(v, cap):
    """Soft-caps the wrist head's axis-angle v (..., 3): v * cap * tanh(|v| / cap) / |v| turns by less than cap
    (Taylor series 1 - |v|^2 / (3 cap^2) for |v|^2 < 1e-8)."""
    r2 = (v * v).sum(-1, keepdim=True)
    small = r2 < 1e-8
    r = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    g = torch.where(small, 1.0 - r2 / (3.0 * cap * cap), cap * torch.tanh(r / cap) / r)
    return v * g


def infill_hidden(R, hidden, prototype):
    """R (N, 15, 3, 3) finger rotations, hidden (N,) numpy bool -> R with each hidden frame replaced by the per-joint
    slerp between the visible frames around its span (held at the clip ends), or the prototype if none is visible."""
    if hidden.all():
        return prototype.expand(R.shape).contiguous()
    n = len(hidden)
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(hidden, -1, idx))                  # the last visible frame <= k (-1: none)
    nxt = np.minimum.accumulate(np.where(hidden, n, idx)[::-1])[::-1]        # the first visible frame >= k (n: none)
    k0 = np.where(prev >= 0, prev, nxt)
    k1 = np.where(nxt < n, nxt, prev)
    t = np.where(k1 > k0, (idx - k0) / np.maximum(k1 - k0, 1), 0.0)
    R0, R1 = R[torch.as_tensor(k0, device=R.device)], R[torch.as_tensor(k1, device=R.device)]
    t = torch.as_tensor(t, dtype=R.dtype, device=R.device)[:, None].expand(n, R.shape[1])
    slerp = R0 @ so3_exp(t[..., None] * so3_log(R0.transpose(-1, -2) @ R1))
    return torch.where(torch.as_tensor(k0 == k1, device=R.device)[:, None, None, None], R0, slerp)


def rebuild_fingers(G0, p6, J21, D):
    """Finger rotations from displaced joints. G0 (N, 3, 3) wrist rotation, p6 (N, 15, 6) input fingers, J21 (N, 21, 3)
    their joints, D (N, 21, 3) joint displacements -> p6 (N, 15, 6). Bone by bone from the base: the smallest rotation
    onto the displaced bone (twist kept); a bone whose joints and parent did not move keeps its input rotation."""
    N = len(G0)
    Rs = rot6d_to_R(p6.reshape(-1, 6)).reshape(N, 15, 3, 3).to(J21.dtype)
    p6 = p6.reshape(N, 15, 6).clone()
    k = 0
    for j1, j2, j3, tip in FINGERS_J21:
        Gpar, Gpar_src = G0, G0
        for j, c in ((j1, j2), (j2, j3), (j3, tip)):
            Gsrc = Gpar_src @ Rs[:, k]
            bone = J21[:, c] - J21[:, j]
            b = torch.einsum('tji,tj->ti', Gsrc, bone)
            Gc = Gpar @ Rs[:, k]
            Gj = smallest_rotation(torch.einsum('tij,tj->ti', Gc, b), bone + (D[:, c] - D[:, j])) @ Gc
            same = (D[:, c] == 0).all(-1) & (D[:, j] == 0).all(-1) & (Gpar == Gpar_src).flatten(1).all(-1)
            Rl = Gpar.transpose(1, 2) @ Gj
            p6[:, k] = torch.where(same[:, None], p6[:, k], R_to_rot6d(Rl.float()).to(p6.dtype))
            Gj = torch.where(same[:, None, None], Gsrc, Gj)
            Gpar, Gpar_src = Gj, Gsrc
            k += 1
    return p6


def smallest_rotation(a, b):
    """(N, 3), (N, 3) -> (N, 3, 3): the rotation taking direction a onto direction b, with no twist about the axis."""
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    v = torch.cross(a, b, dim=-1)
    c = (a * b).sum(-1)
    K = torch.zeros(len(a), 3, 3, device=a.device, dtype=a.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    return eye[None] + K + (K @ K) * (1.0 / (1.0 + c).clamp(min=1e-6))[:, None, None]
