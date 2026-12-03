"""ReachNet: refines the body and both arms of a SMPL-X fit over a whole clip, given the tracked object."""
import math
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 256                                     # token width
N_HEADS = 8
N_BLOCKS = 3
ROPE_BASE = 10000.0
MOTION_OFFSETS = (1, 2, 4, 8, 16, 32)       # frames, used with both signs
N_MOTION = 10 * 2 * len(MOTION_OFFSETS)     # per offset: pelvis displacement (dm), relative rotation (6D), validity
GRU_HIDDEN, GRU_LAYERS = 128, 2
NEAREST_CHUNK = 64                          # frames per block of the nearest-point search

# Hand group tokens: the 21 hand joints (the wrist, then three joints and the tip of each finger, thumb to pinky), the
# shoulder, the elbow, a summary token and 32 skin points.
N_HAND_TOKENS = 24
SHOULDER_TOKEN, ELBOW_TOKEN = 21, 22
N_SKIN = 32
FINGER_TOKENS = (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)       # the finger joints, tips excluded
TOKEN_MANO_JOINT = dict(zip(FINGER_TOKENS, (13, 14, 15, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9)))
# MANO's 16 joints (wrist, index, middle, pinky, ring, thumb) reordered to wrist, thumb, index, middle, ring, pinky.
ORDER16 = [0, 13, 14, 15, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9]
# SMPL-X indices of the wrist and the 15 finger joints of each hand
HAND_JOINTS = {'right': (21,) + tuple(range(40, 55)), 'left': (20,) + tuple(range(25, 40))}
TIP_VERTICES = (745, 317, 444, 556, 673)    # thumb, index, middle, ring, pinky tips of the 778-vertex hand

# Body group tokens: joints 0..15, the shoulder, elbow and wrist of the left arm, then of the right arm, 32 surface
# samples and 8 arm patches. The two arms share the embedding rows 16..18.
BODY_TOKEN_JOINTS = tuple(range(16)) + (16, 18, 20, 17, 19, 21)
BODY_EMBEDDING_ROWS = tuple(range(16)) + (16, 17, 18, 16, 17, 18) + tuple(range(19, 51))
N_SAMPLES = 32
N_PATCHES, PATCH_POINTS = 40, 8             # one patch per surface sample, then the 8 arm patches; 8 points each
N_BODY_FREE = 15                            # the body updates the locals of joints 1..15; 16..21 belong to the arms
N_TOKENS = 2 * (N_HAND_TOKENS + N_SKIN) + len(BODY_TOKEN_JOINTS) + N_SAMPLES + (N_PATCHES - N_SAMPLES)    # 174

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)   # SMPL-X body joints 0..21
ARMS = (dict(collar=14, shoulder=17, elbow=19, wrist=21),     # right
        dict(collar=13, shoulder=16, elbow=18, wrist=20))     # left

ARM_STATE = 6 + 6 + 6 + 15 * 6 + 1          # upper arm, forearm, wrist and finger rotations (6D), object slide
ARM_GRU_IN = 2 * ARM_STATE + 3 + 3          # the state, its change in this iteration, wrist and elbow positions
BODY_STATE = 6 + 6 * N_BODY_FREE            # root and locals 1..15


# ------------------------------------------------------------------------------------------------ rotations, FK
def rot6d_to_R(x):
    """(...,6) -> (...,3,3): Gram-Schmidt on the two columns, the third their cross product."""
    a, b = x[..., :3], x[..., 3:]
    c1 = F.normalize(a, dim=-1)
    c2 = F.normalize(b - (c1 * b).sum(-1, True) * c1, dim=-1)
    c3 = torch.linalg.cross(c1, c2)
    return torch.stack([c1, c2, c3], -1)


def R_to_rot6d(R):
    return torch.cat([R[..., 0], R[..., 1]], -1)


def mv(R, x):
    """R x per frame: (B,T,3,3), (B,T,3) -> (B,T,3)."""
    return torch.einsum('btij,btj->bti', R, x)


def mvT(R, x):
    """R^T x per frame."""
    return torch.einsum('btji,btj->bti', R, x)


def rot6(R, q):
    """A 6D rotation rotated by R on the left."""
    return torch.cat([mv(R, q[..., :3]), mv(R, q[..., 3:])], -1)


def rot6T(R, q):
    """A 6D rotation rotated by R^T on the left."""
    return torch.cat([mvT(R, q[..., :3]), mvT(R, q[..., 3:])], -1)


def body_fk(q0, r6, p0, jrest, offsets=None, joints=None):
    """SMPL-X body FK from the root rotation q0 (...,6) at the pelvis p0 (...,3), the locals r6 (...,21,6) and the rest
    joints jrest (...,22,3) -> joint positions (...,22,3), global rotations (...,22,3,3) and, given offsets (...,K,3)
    attached to the joint indices `joints` (K,), the posed surface points (...,K,3) (else None)."""
    R_local = rot6d_to_R(r6)
    G = [rot6d_to_R(q0)]
    P = [p0]
    for j in range(1, 22):
        parent = PARENTS[j]
        P.append(P[parent] + torch.einsum('...ij,...j->...i', G[parent], jrest[..., j, :] - jrest[..., parent, :]))
        G.append(G[parent] @ R_local[..., j - 1, :, :])
    P = torch.stack(P, -2)
    G = torch.stack(G, -3)
    if offsets is None:
        return P, G, None
    return P, G, P[..., joints, :] + torch.einsum('...kij,...kj->...ki', G[..., joints, :, :], offsets)


def arm_fk(p_sh, q_sh, q_el, b1, b2):
    """Elbow and wrist positions and the forearm rotation of an arm: bones b1, b2 along the segments' z axes."""
    R_sh = rot6d_to_R(q_sh)
    R_el = rot6d_to_R(q_el)
    p_el = p_sh + torch.einsum('btij,btj->bti', R_sh, b1)
    p_wr = p_el + torch.einsum('btij,btj->bti', R_el, b2)
    return p_el, p_wr, R_el


# ------------------------------------------------------------------------------------------------ the arm state
# An arm is the tuple (p_sh, q_sh, q_el, q_wr, p6, b1, b2): shoulder position, upper-arm and forearm segment rotations
# (zero twist), the wrist rotation relative to the forearm, the 15 finger rotations (6D), and the two bones.
_Z = torch.tensor([0., 0., 1.])


def align_z(target):
    """The minimal rotation taking +z to the target direction, (...,3) -> (...,3,3)."""
    t = F.normalize(target, dim=-1)
    z = _Z.to(target.device, target.dtype).expand_as(t)
    v = torch.linalg.cross(z, t)
    c = (z * t).sum(-1)
    s = v.norm(dim=-1)
    K = torch.zeros(target.shape[:-1] + (3, 3), device=target.device, dtype=target.dtype)
    vn = v / s.clamp_min(1e-9).unsqueeze(-1)
    K[..., 0, 1], K[..., 0, 2] = -vn[..., 2], vn[..., 1]
    K[..., 1, 0], K[..., 1, 2] = vn[..., 2], -vn[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -vn[..., 1], vn[..., 0]
    ang = torch.atan2(s, c)[..., None, None]
    eye = torch.eye(3, device=target.device, dtype=target.dtype).expand_as(K)
    R = eye + torch.sin(ang) * K + (1 - torch.cos(ang)) * (K @ K)
    flip = (c < -1 + 1e-6)                      # antiparallel: pi about x
    if flip.any():
        Rpi = torch.diag(torch.tensor([1., -1., -1.], device=target.device, dtype=target.dtype)).expand_as(R)
        R = torch.where(flip[..., None, None], Rpi, R)
    return R


def twist_about_z(R):
    """The twist component (rotation about +z) of R, from the quaternion's w and z."""
    w = (1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp_min(1e-9).sqrt() / 2
    qz = (R[..., 1, 0] - R[..., 0, 1]) / (4 * w)
    n = (w ** 2 + qz ** 2).clamp_min(1e-12).sqrt()
    cw, cz = w / n, qz / n
    cos_t = cw ** 2 - cz ** 2
    sin_t = 2 * cw * cz
    T = torch.zeros_like(R)
    T[..., 0, 0], T[..., 0, 1] = cos_t, -sin_t
    T[..., 1, 0], T[..., 1, 1] = sin_t, cos_t
    T[..., 2, 2] = 1
    return T


def zero_twist_arm(p_sh, p_el, p_wr, R_hand):
    """Joint positions and the hand's global rotation -> q_sh, q_el, q_wr (6D) and the bones b1, b2 (along z)."""
    A_el = align_z(p_wr - p_el)
    R_el = A_el @ twist_about_z(A_el.transpose(-1, -2) @ R_hand)
    R_wr = R_el.transpose(-1, -2) @ R_hand
    A_sh = align_z(p_el - p_sh)
    R_sh = A_sh @ twist_about_z(A_sh.transpose(-1, -2) @ R_el)
    b1 = torch.zeros_like(p_sh)
    b1[..., 2] = (p_el - p_sh).norm(dim=-1)
    b2 = torch.zeros_like(p_sh)
    b2[..., 2] = (p_wr - p_el).norm(dim=-1)
    return R_to_rot6d(R_sh), R_to_rot6d(R_el), R_to_rot6d(R_wr), b1, b2


def arm_to_frame(arm, R, t):
    """A camera-frame arm moved into the per-frame pelvis frames (the rows of R are the frame's axes)."""
    p_sh, q_sh, q_el, q_wr, p6, b1, b2 = arm
    return (mv(R, p_sh) + t, rot6(R, q_sh), rot6(R, q_el), q_wr, p6, b1, b2)


def arm_from_frame(new_f, old_f, old_cam, R):
    """Apply the network's update, made in the pelvis frames, to the camera-frame arm: the segment rotations get
    R^T (new - old), the shoulder and the bones stay, and q_wr and the fingers (frame-free) are taken over."""
    return (old_cam[0], old_cam[1] + rot6T(R, new_f[1] - old_f[1]), old_cam[2] + rot6T(R, new_f[2] - old_f[2]),
            new_f[3], new_f[4], old_cam[5], old_cam[6])


def arm_vector(q_sh, q_el, q_wr, p6):
    """The arm GRU's state vector (B,T,109); the last entry, the object's slide along the camera ray, is zero here."""
    B, T = q_sh.shape[:2]
    return torch.cat([q_sh, q_el, q_wr, p6.reshape(B, T, 90),
                      torch.zeros(B, T, 1, device=q_sh.device, dtype=q_sh.dtype)], -1)


def body_vector(q0, r6):
    """The body GRU's state vector (B,T,96): the root and locals 1..15."""
    B, T = q0.shape[:2]
    return torch.cat([q0, r6[:, :, :N_BODY_FREE].reshape(B, T, 6 * N_BODY_FREE)], -1)


# ------------------------------------------------------------------------------------------------ the re-aim
def two_link_ik(sh, el, wr, tgt):
    """Move the wrist of a two-link arm to tgt, keeping both bone lengths and the swivel plane: sh, el, wr, tgt (N,3)
    -> the new elbow and wrist. A target out of reach is moved onto the reachable shell (with a 0.1 mm margin)."""
    l1 = (el - sh).norm(dim=-1)
    l2 = (wr - el).norm(dim=-1)
    v = tgt - sh
    L = v.norm(dim=-1)
    Lc = torch.minimum(torch.maximum(L, (l1 - l2).abs() + 1e-4), l1 + l2 - 1e-4)
    a = v / L.clamp_min(1e-9)[:, None]
    wr2 = sh + a * Lc[:, None]
    cosb = ((l1 ** 2 + Lc ** 2 - l2 ** 2) / (2 * l1 * Lc).clamp_min(1e-9)).clamp(-1, 1)
    sinb = (1 - cosb ** 2).clamp_min(0).sqrt()
    p = el - sh
    n = p - (p * a).sum(-1, keepdim=True) * a
    n_len = n.norm(dim=-1, keepdim=True)
    e = torch.zeros_like(a)                     # any direction perpendicular to a, for a straight arm
    e[..., 0] = 1.0
    alt = torch.zeros_like(a)
    alt[..., 1] = 1.0
    e = torch.where((a[..., 0:1].abs() > 0.9), alt, e)
    perp = e - (e * a).sum(-1, keepdim=True) * a
    perp = perp / perp.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    n = torch.where(n_len > 1e-6, n / n_len.clamp_min(1e-9), perp)
    el2 = sh + l1[:, None] * (cosb[:, None] * a + sinb[:, None] * n)
    return el2, wr2


def rotvec_to_matrix(rv):
    """Rotation vectors (...,3) -> matrices (...,3,3), computed as scipy's Rotation.from_rotvec(rv).as_matrix()."""
    angle = rv.norm(dim=-1, keepdim=True)
    small = angle <= 1e-3
    angle2 = angle ** 2
    small_scale = 0.5 - angle2 / 48 + angle2 ** 2 / 3840
    large_scale = torch.sin(angle / 2) / (angle + small.to(angle.dtype))
    scale = torch.where(small, small_scale, large_scale)
    q = torch.cat([rv * scale, torch.cos(angle / 2)], -1)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    m = [x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw),
         2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw),
         2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2]
    return torch.stack(m, -1).reshape(rv.shape[:-1] + (3, 3))


def rotation_between(u, v):
    """The minimal rotation taking u to v (Rodrigues about u x v), (...,3) -> (...,3,3); the identity for parallel
    vectors, pi about x for antiparallel ones."""
    u = u / u.norm(dim=-1, keepdim=True)
    v = v / v.norm(dim=-1, keepdim=True)
    w = torch.linalg.cross(u, v, dim=-1)
    s = w.norm(dim=-1)
    c = (u * v).sum(-1)
    small = s < 1e-12
    rv = w / torch.where(small, torch.ones_like(s), s)[..., None] * torch.atan2(s, c)[..., None]
    R = rotvec_to_matrix(rv)
    eye = torch.eye(3, dtype=u.dtype, device=u.device).expand(R.shape)
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=u.dtype, device=u.device)).expand(R.shape)
    Rs = torch.where((c > 0)[..., None, None], eye, flip)
    return torch.where(small[..., None, None], Rs, R)


def reaim(arm, p_new):
    """Put the arm on the new shoulder p_new (N,T,3): the upper arm and forearm turn onto the two-link IK solution that
    brings the wrist back to where it was (computed in float64), and the hand keeps its global rotation. Frames whose
    shoulder did not move are left unchanged."""
    p_sh, q_sh, q_el, q_wr, p6, b1, b2 = arm
    moved = (p_new != p_sh).any(-1)
    N, T = p_sh.shape[:2]
    f64 = lambda x: x.to(torch.float64)                                          # noqa: E731
    el32, wr32, Rel32 = arm_fk(p_sh, q_sh, q_el, b1, b2)
    p_sh64, el, wr, Rel = f64(p_sh), f64(el32), f64(wr32), f64(Rel32)
    sh2 = f64(p_new)
    delta = sh2 - p_sh64
    el1, wr1 = el + delta, wr + delta                                             # the arm shifted with the shoulder
    flat = lambda x: x.reshape(N * T, 3)                                          # noqa: E731
    el2, wr2 = two_link_ik(flat(sh2), flat(el1), flat(wr1), flat(wr))
    el2, wr2 = el2.reshape(N, T, 3), wr2.reshape(N, T, 3)
    M_sh = rotation_between(el - p_sh64, el2 - sh2)
    M_el = rotation_between(wr - el, wr2 - el2)
    M_wr = Rel.transpose(-1, -2) @ M_el.transpose(-1, -2) @ Rel
    m = moved[..., None]
    dt = q_sh.dtype
    q_sh2 = rot6(M_sh, f64(q_sh)).to(dt)
    q_el2 = rot6(M_el, f64(q_el)).to(dt)
    q_wr2 = rot6(M_wr, f64(q_wr)).to(dt)
    return (torch.where(m, p_new, p_sh), torch.where(m, q_sh2, q_sh), torch.where(m, q_el2, q_el),
            torch.where(m, q_wr2, q_wr), p6, b1, b2)


def minimal_rotation(a, b):
    """The minimal rotation taking unit a to unit b, (...,3) -> (...,3,3): I + [v]x + [v]x^2 / (1 + c), v = a x b,
    c = a . b; a == -b: pi about an axis perpendicular to a."""
    v = torch.linalg.cross(a, b)
    c = (a * b).sum(-1)
    z = torch.zeros_like(v[..., 0])
    K = torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                     torch.stack([v[..., 2], z, -v[..., 0]], -1),
                     torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)
    eye = torch.eye(3, dtype=a.dtype, device=a.device).expand(K.shape)
    R = eye + K + K @ K / (1.0 + c).clamp_min(1e-12)[..., None, None]
    anti = c < -1.0 + 1e-9
    if bool(anti.any()):
        e0 = torch.zeros_like(a)
        e0[..., 0] = 1.0
        e1 = torch.zeros_like(a)
        e1[..., 1] = 1.0
        p = torch.linalg.cross(a, torch.where((a[..., 0].abs() > 0.9)[..., None], e1, e0))
        p = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-300)
        R = torch.where(anti[..., None, None], 2.0 * p[..., :, None] * p[..., None, :] - eye, R)
    return R


# ------------------------------------------------------------------------------------------------ motion, attention
def motion_features(R, o, valid, offsets):
    """The pelvis frame F_{t+k} seen from F_t for each signed offset k: R_t (o_{t+k} - o_t) in dm, 6D(R_t R_{t+k}^T)
    and a 1, all zero where t + k is outside the clip. R (B,T,3,3), o (B,T,3), valid (B,T) -> (B,T,10 K)."""
    B, T = o.shape[:2]
    idx = torch.arange(T, device=o.device)
    out = []
    for k in [-off for off in reversed(offsets)] + list(offsets):
        j = idx + k
        inside = (j >= 0) & (j < T)
        jc = j.clamp(0, T - 1)
        ok = (valid[:, jc] & valid & inside[None]).to(o.dtype)[..., None]
        dp = mv(R, o[:, jc] - o) * 10.0
        dR = torch.einsum('btij,btkj->btik', R, R[:, jc])
        d6 = torch.cat([dR[..., :, 0], dR[..., :, 1]], -1)
        out.append(torch.cat([dp, d6, torch.ones_like(dp[..., :1])], -1) * ok)
    return torch.cat(out, -1)


def rope_tables(pos, head_dim, base, device, dtype=torch.float32):
    """Frame indices pos (T,) -> RoPE cos, sin (T, head_dim / 2), computed in float64."""
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim)
    angle = pos.to(device=device, dtype=torch.float64)[:, None] * inv_freq[None]
    return torch.cos(angle).to(dtype), torch.sin(angle).to(dtype)


def apply_rope(x, cos, sin):
    """x (...,T,dh): each pair (2i, 2i+1) rotated by pos * theta_i."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


def banded_attention(q, k, v, W, key_ok):
    """Softmax attention of each query t over the valid keys t' with |t - t'| <= W (and always itself); q (already
    scaled), k, v (N,H,T,dh), key_ok (N,T). Clips of up to 3W frames use one masked score matrix, longer ones blocks of
    W queries against 3W keys."""
    N, H, T, dh = q.shape
    if T <= 3 * W:
        i = torch.arange(T, device=q.device)
        allowed = (((i[:, None] - i[None, :]).abs() <= W)[None] & key_ok[:, None, :]) | (i[:, None] == i[None, :])[None]
        s = torch.einsum('nhqd,nhkd->nhqk', q, k)
        s.masked_fill_(~allowed[:, None], float('-inf'))
        return torch.einsum('nhqk,nhkd->nhqd', torch.softmax(s, dim=-1), v)
    Bq = W
    nb = -(-T // Bq)
    Tp = nb * Bq
    K = Bq + 2 * W
    qb = F.pad(q, (0, 0, 0, Tp - T)).reshape(N, H, nb, Bq, dh)
    kp = F.pad(k, (0, 0, W, Tp - T + W))
    vp = F.pad(v, (0, 0, W, Tp - T + W))
    okp = F.pad(key_ok, (W, Tp - T + W), value=False)
    kw = kp.unfold(2, K, Bq)                                     # (N,H,nb,dh,K)
    vw = vp.unfold(2, K, Bq)
    okw = okp.unfold(1, K, Bq)                                   # (N,nb,K)
    s = torch.einsum('nhbqd,nhbdk->nhbqk', qb, kw)
    i = torch.arange(Bq, device=q.device)[:, None]
    j = torch.arange(K, device=q.device)[None, :]
    rel = j - i                                                  # key = query - W + rel
    band = (rel >= 0) & (rel <= 2 * W)
    allowed = (band[None, None] & okw[:, :, None, :]) | (rel == W)[None, None]
    s.masked_fill_(~allowed[:, None], float('-inf'))
    o = torch.einsum('nhbqk,nhbdk->nhbqd', torch.softmax(s, dim=-1), vw)
    return o.reshape(N, H, Tp, dh)[:, :, :T]


def band_attention(h, mha, band):
    """mha(h, h, h) with RoPE on q and k and the attention limited to the band; h (N,T,d)."""
    W, cos, sin, key_ok = band
    N, T, d = h.shape
    H = mha.num_heads
    dh = d // H
    w_q, w_k, w_v = mha.in_proj_weight.chunk(3)
    b_q, b_k, b_v = mha.in_proj_bias.chunk(3)
    q = F.linear(h, w_q, b_q).view(N, T, H, dh).transpose(1, 2)
    k = F.linear(h, w_k, b_k).view(N, T, H, dh).transpose(1, 2)
    v = F.linear(h, w_v, b_v).view(N, T, H, dh).transpose(1, 2)
    q = apply_rope(q, cos, sin) * math.sqrt(1.0 / float(dh))
    k = apply_rope(k, cos, sin)
    o = banded_attention(q, k, v, W, key_ok)
    o = o.transpose(1, 2).reshape(N, T, d)
    return F.linear(o, mha.out_proj.weight, mha.out_proj.bias)


def nearest(A, P):
    """(BT,n,3), (BT,m,3) -> (BT,n): the index of the nearest point of P, a block of frames at a time."""
    return torch.cat([torch.cdist(A[i:i + NEAREST_CHUNK], P[i:i + NEAREST_CHUNK]).argmin(-1)
                      for i in range(0, A.shape[0], NEAREST_CHUNK)], 0)


# ------------------------------------------------------------------------------------------------ modules
def mlp(*dims):
    """Linear layers with GELU between them."""
    layers = []
    for a, b in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


class FourierFeatures(nn.Module):
    """Learned Fourier features of a 3-vector (the raw vector included), 64-d."""

    def __init__(self, n=16, dout=64):
        super().__init__()
        self.freqs = nn.Parameter(torch.zeros(3, n))
        self.proj = nn.Linear(3 + 2 * n, dout)

    def forward(self, x):
        h = 2 * torch.pi * x @ self.freqs
        return self.proj(torch.cat([x, torch.sin(h), torch.cos(h)], -1))


class Block(nn.Module):
    """Temporal band attention per token, then spatial attention over all tokens of a frame, each followed by an MLP."""

    def __init__(self):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(D, N_HEADS, batch_first=True)
        self.spatial_attn = nn.MultiheadAttention(D, N_HEADS, batch_first=True)
        self.norm1, self.norm2, self.norm3, self.norm4 = (nn.LayerNorm(D) for _ in range(4))
        self.temporal_mlp = mlp(D, 4 * D, D)
        self.spatial_mlp = mlp(D, 4 * D, D)

    def forward(self, x, band):
        B, T, J, d = x.shape
        y = x.permute(0, 2, 1, 3).reshape(B * J, T, d)
        y = y + band_attention(self.norm1(y), self.temporal_attn, band)
        y = y + self.temporal_mlp(self.norm2(y))
        y = y.reshape(B, J, T, d).permute(0, 2, 1, 3).reshape(B * T, J, d)
        n = self.norm3(y)
        y = y + self.spatial_attn(n, n, n)[0]
        y = y + self.spatial_mlp(self.norm4(y))
        return y.reshape(B, T, J, d)


class ClipGRU(nn.Module):
    """A bidirectional GRU over the whole clip: per-frame inputs and the pelvis motion -> a residual on the state."""

    def __init__(self, din, dout):
        super().__init__()
        self.proj_in = nn.Linear(din, GRU_HIDDEN)
        self.motion = nn.Linear(N_MOTION, GRU_HIDDEN, bias=False)
        self.gru = nn.GRU(GRU_HIDDEN, GRU_HIDDEN, num_layers=GRU_LAYERS, bidirectional=True, batch_first=True)
        self.proj_out = nn.Linear(2 * GRU_HIDDEN, dout)

    def forward(self, x, motion):
        h = torch.relu(self.proj_in(x) + self.motion(motion))
        y, _ = self.gru(h)
        return self.proj_out(y)


class Hand(nn.Module):
    """The SMPL-X hand of one side posed on a per-frame rest shape, with SMPLX_NEUTRAL's finger pose blend shapes and
    skinning weights (the forearm's weight moved to the wrist). Built from the body-model files, not the checkpoint."""

    def __init__(self, smplx_npz, hand_ids_pkl, side):
        super().__init__()
        with open(hand_ids_pkl, 'rb') as f:
            ids = np.asarray(pickle.load(f)[f'{side}_hand'], np.int64)
        smplx = np.load(smplx_npz, allow_pickle=True)
        joints = HAND_JOINTS[side]
        parents = smplx['kintree_table'][0]
        self.parents = [-1] + [joints.index(int(parents[k])) for k in joints[1:]]
        W = smplx['weights'][ids][:, list(joints)].astype(np.float64)
        W[:, 0] += 1.0 - W.sum(1)
        cols = np.concatenate([np.arange((k - 1) * 9, k * 9) for k in joints[1:]])
        P = smplx['posedirs'][ids][:, :, cols].astype(np.float64)                 # (778,3,135)
        # keep numpy's memory layout: it sets the summation order of the skinning below
        self.register_buffer('posedirs', torch.as_tensor(P, dtype=torch.float32), persistent=False)
        self.register_buffer('weights', torch.as_tensor(W, dtype=torch.float32), persistent=False)
        self.register_buffer('tips', torch.as_tensor(TIP_VERTICES), persistent=False)

    def forward(self, R_wrist, p_wrist, R_fingers, J0, V0):
        """Wrist rotation (B,T,3,3) and position (B,T,3), finger locals (B,T,15,3,3), rest joints J0 (B,T,16,3) and
        vertices V0 (B,T,778,3) -> vertices (B,T,778,3) and the 21 joints (B,T,21,3): the wrist, then three joints and
        the tip of each finger, thumb to pinky."""
        G, p = [R_wrist], [p_wrist]
        for k in range(1, 16):
            parent = self.parents[k]
            p.append(p[parent] + torch.einsum('...ij,...j->...i', G[parent], J0[..., k, :] - J0[..., parent, :]))
            G.append(G[parent] @ R_fingers[..., k - 1, :, :])
        G, p = torch.stack(G, -3), torch.stack(p, -2)
        eye = torch.eye(3, device=R_fingers.device, dtype=R_fingers.dtype)
        blend = torch.einsum('vcf,...f->...vc', self.posedirs, (R_fingers - eye).flatten(-3))
        Vb = V0 + blend
        X = torch.einsum('...kij,...vkj->...vki', G, Vb[..., :, None, :] - J0[..., None, :, :]) + p[..., None, :, :]
        V = (self.weights[..., None] * X).sum(-2)
        J16, tips = p[..., ORDER16, :], V[..., self.tips, :]
        J21 = [J16[..., 0:1, :]]
        for f in range(5):
            J21 += [J16[..., 1 + 3 * f:4 + 3 * f, :], tips[..., f:f + 1, :]]
        return V, torch.cat(J21, -2)


class ReachNet(nn.Module):
    """Every frame has 174 tokens: per hand group the 21 hand joints, the shoulder, the elbow, a summary token and 32
    skin points (56 each), and the body group's 22 joints, 32 surface samples and 8 arm patches (62). Each token probes
    the nearest point of the object cloud. The shared blocks run temporal band attention per token and spatial
    attention over all tokens of a frame. The body head and the body GRU update the root and the locals of joints
    1..15; the arm head and the arm GRU update each arm at its current shoulder, and the re-aim (two-link IK) puts the
    arm back on the updated body's shoulder. After the last iteration the arms are written back into the shoulder,
    elbow and wrist locals.

    forward(batch) returns the refined root q0 (1,T,6) and body pose r6 (1,T,21,6), 6D rotations in the camera frame.
    The batch holds float32 tensors of batch size 1:
        p0 (1,T,3)                                    pelvis position
        q0 (1,T,6), r6 (1,T,21,6)                     input root and body pose (6D)
        fing (1,T,2,15,6)                             input finger rotations, [right, left]
        jrest (1,T,22,3)                              rest joints
        smp_u (1,T,32,3), smp_u_patch (1,T,320,3)     rest offsets of the samples and patch points from their joints
        hand_J0 (1,T,2,16,3), hand_V0 (1,T,2,778,3)   rest joints and vertices of the hands
        hand_flags (1,T,2,2)                          [right, left] x [contact, hidden]
        obj_P, obj_N (1,T,n,3)                        object points and normals
        rel_px (1,T)                                  SAM 3D Body's 2D keypoint reprojection error (px)
    """

    def __init__(self, smplx_npz, hand_ids_pkl, iterations=3, band=45):
        super().__init__()
        self.iterations = iterations
        self.band = band                # half-width (frames) of the temporal attention band
        # token encoders: the probe (offset to the nearest object point, its normal, the token's position), the 6D
        # rotation with the arm context and the reprojection error, the hidden and contact flags, the pelvis motion
        self.encode_offset = FourierFeatures()
        self.encode_normal = FourierFeatures()
        self.encode_position = FourierFeatures()
        self.encode_params = nn.Linear(6 + 12 + 1, 64)
        self.encode_hidden = nn.Linear(1, 64, bias=False)
        self.encode_contact = nn.Linear(1, 64, bias=False)
        self.encode_token = nn.Linear(3 * 64 + 64, D)
        self.encode_motion = mlp(N_MOTION, D, D)
        self.patch_point_mlp = mlp(3 * 64, 16, 16)
        self.patch_token_mlp = mlp(PATCH_POINTS * 16 + 64, D, D)
        self.patch_gate = nn.Parameter(torch.zeros(D))
        self.hand_embedding = nn.Parameter(torch.zeros(N_HAND_TOKENS, D))
        self.skin_embedding = nn.Parameter(torch.zeros(N_SKIN, D))
        self.left_embedding = nn.Parameter(torch.zeros(D))
        self.body_embedding = nn.Parameter(torch.zeros(19 + N_SAMPLES, D))
        self.arm_patch_embedding = nn.Parameter(torch.zeros(N_PATCHES - N_SAMPLES, D))
        # the shared attention blocks over all tokens
        self.blocks = nn.ModuleList(Block() for _ in range(N_BLOCKS))
        # heads (additive 6D updates) and the GRUs over the clip
        self.arm_head = nn.ModuleDict({k: mlp(D, 256, 6) for k in ('shoulder', 'elbow', 'wrist', 'fingers')})
        self.body_head = nn.ModuleDict({k: mlp(D, 256, 6) for k in ('root', 'pose')})
        self.arm_gru = ClipGRU(ARM_GRU_IN, ARM_STATE)
        self.body_gru = ClipGRU(2 * BODY_STATE, BODY_STATE)
        # index tables (from the checkpoint): the hand's skin vertices and the joints that carry them (MANO order), the
        # SMPL-X vertices and joints of the body samples and patch points, and the joint of each patch token
        for name, n in (('skin_vertices', N_SKIN), ('skin_joints', N_SKIN), ('sample_vertices', N_SAMPLES),
                        ('sample_joints', N_SAMPLES), ('patch_vertices', N_PATCHES * PATCH_POINTS),
                        ('patch_joints', N_PATCHES * PATCH_POINTS), ('patch_token_joints', N_PATCHES)):
            self.register_buffer(name, torch.zeros(n, dtype=torch.long))
        self.hands = nn.ModuleList(Hand(smplx_npz, hand_ids_pkl, side) for side in ('right', 'left'))

    def forward(self, inp):
        dev = inp['p0'].device
        B, T = inp['p0'].shape[:2]
        rel = (inp['rel_px'].to(device=dev, dtype=inp['p0'].dtype) / 10.0).clamp(0, 3.0)
        body = dict(q0=inp['q0'], r6=inp['r6'], p0=inp['p0'], jrest=inp['jrest'], smp_u=inp['smp_u'])
        P, G, _ = body_fk(inp['q0'], inp['r6'], inp['p0'], inp['jrest'])
        arms, src = [], []
        for s, a in enumerate(ARMS):
            p_sh, p_el, p_wr = P[:, :, a['shoulder']], P[:, :, a['elbow']], P[:, :, a['wrist']]
            q_sh, q_el, q_wr, b1, b2 = zero_twist_arm(p_sh, p_el, p_wr, G[:, :, a['wrist']])
            arms.append((p_sh, q_sh, q_el, q_wr, inp['fing'][:, :, s], b1, b2))
            src.append(dict(G_sho=G[:, :, a['shoulder']], G_elb=G[:, :, a['elbow']], P_sho=P[:, :, a['shoulder']],
                            P_elb=P[:, :, a['elbow']], P_wri=P[:, :, a['wrist']]))
        # the input body's pelvis frame per frame (rows = its axes), the motion features and the object in it
        valid = torch.ones(B, T, dtype=torch.bool, device=dev)
        R = rot6d_to_R(inp['q0']).transpose(-1, -2)
        t = -torch.einsum('...ij,...j->...i', R, inp['p0'])
        clip = dict(R=R, t=t, rel=rel, motion=motion_features(R, inp['p0'], valid, MOTION_OFFSETS),
                    obj_P=torch.einsum('btij,btnj->btni', R, inp['obj_P']) + t[:, :, None],
                    obj_N=torch.einsum('btij,btnj->btni', R, inp['obj_N']),
                    hands=[(inp['hand_J0'][:, :, s], inp['hand_V0'][:, :, s]) for s in range(2)],
                    hidden=[inp['hand_flags'][..., s, 1] for s in range(2)],
                    contact=[inp['hand_flags'][..., s, 0] for s in range(2)],
                    patch_u=inp['smp_u_patch'])
        cos, sin = rope_tables(torch.arange(T, device=dev), D // N_HEADS, ROPE_BASE, dev, torch.float32)
        clip['band'] = (self.band, cos, sin, valid.repeat_interleave(N_TOKENS, 0))
        for _ in range(self.iterations):
            body, arms, G = self.iteration(body, arms, clip)
        return body['q0'], self.write_back(body['r6'], arms, G, src)

    def iteration(self, body, arms, clip):
        """One refinement: tokens, blocks, the body update (head + GRU), then each arm's update at its current shoulder
        (head + GRU) and its re-aim onto the updated body's shoulder. Returns the body, the arms and the body's global
        joint rotations."""
        R, t, motion = clip['R'], clip['t'], clip['motion']
        arms_f = [arm_to_frame(arm, R, t) for arm in arms]
        x_hands = [self.hand_tokens(s, arms_f[s], clip) for s in range(2)]
        motion_emb = self.encode_motion(motion)[:, :, None, :]
        x_hands = [x_hands[0] + motion_emb, x_hands[1] + motion_emb + self.left_embedding[None, None, None, :]]
        body_f = dict(body, q0=rot6(R, body['q0']), p0=mv(R, body['p0']) + t)
        x_body = self.body_tokens(body_f, clip) + motion_emb
        x = torch.cat([x_hands[0], x_hands[1], x_body], 2)
        for block in self.blocks:
            x = block(x, clip['band'])
        n_hand = N_HAND_TOKENS + N_SKIN
        new_arms = [self.arm_update(x[:, :, :n_hand], arms_f[0]),
                    self.arm_update(x[:, :, n_hand:2 * n_hand], arms_f[1])]
        new_body = self.body_update(x[:, :, 2 * n_hand:], body_f, motion)
        body = dict(body, q0=body['q0'] + rot6T(R, new_body['q0'] - body_f['q0']), r6=new_body['r6'])
        P, G, _ = body_fk(body['q0'], body['r6'], body['p0'], body['jrest'])
        out = []
        for s, a in enumerate(ARMS):
            moved = arm_from_frame(self.arm_gru_update(arms_f[s], new_arms[s], motion), arms_f[s], arms[s], R)
            out.append(reaim(moved, P[:, :, a['shoulder']]))
        return body, out, G

    def probe(self, A, P, N):
        """Fourier features of the nearest object point (offset, normal) and of the anchor itself, (BT,n,192)."""
        i = nearest(A, P)
        p = torch.gather(P, 1, i.unsqueeze(-1).expand(-1, -1, 3))
        n = torch.gather(N, 1, i.unsqueeze(-1).expand(-1, -1, 3))
        return torch.cat([self.encode_offset(p - A), self.encode_normal(n), self.encode_position(A)], -1)

    def hand_tokens(self, s, arm, clip):
        """The hand group's tokens (B,T,56,D): the 21 posed hand joints, the shoulder, the elbow, a summary token (the
        joints' mean) and the 32 skin points."""
        p_sh, q_sh, q_el, q_wr, p6, b1, b2 = arm
        B, T = q_sh.shape[:2]
        NT = N_HAND_TOKENS + N_SKIN
        p_el, p_wr, R_el = arm_fk(p_sh, q_sh, q_el, b1, b2)
        V, J = self.hands[s](R_el @ rot6d_to_R(q_wr), p_wr, rot6d_to_R(p6), *clip['hands'][s])
        anchors = torch.cat([J, p_sh[:, :, None], p_el[:, :, None], J.mean(2, keepdim=True),
                             V[:, :, self.skin_vertices]], 2)
        A = anchors.reshape(B * T, NT, 3)
        probe = self.probe(A, clip['obj_P'].reshape(B * T, -1, 3), clip['obj_N'].reshape(B * T, -1, 3))
        own6 = torch.zeros(B, T, NT, 6, device=q_sh.device)
        for tk, j in TOKEN_MANO_JOINT.items():
            own6[:, :, tk] = p6[:, :, j - 1]
        own6[:, :, 0] = q_wr
        own6[:, :, SHOULDER_TOKEN] = q_sh
        own6[:, :, ELBOW_TOKEN] = q_el
        own6[:, :, N_HAND_TOKENS:] = torch.cat([q_wr[:, :, None], p6], 2)[:, :, self.skin_joints]
        ctx = torch.cat([q_sh, q_el], -1)[:, :, None].expand(-1, -1, NT, -1)
        rel = clip['rel'][:, :, None, None].expand(-1, -1, NT, 1)
        params = self.encode_params(torch.cat([own6, ctx, rel], -1))
        hidden = clip['hidden'][s].to(params.dtype)[:, :, None, None].expand(-1, -1, NT, 1)
        params = params + self.encode_hidden(hidden)
        contact = clip['contact'][s].to(params.dtype)[:, :, None, None].expand(-1, -1, NT, 1)
        params = params + self.encode_contact(contact)
        x = self.encode_token(torch.cat([probe, params.reshape(B * T, NT, 64)], -1)).reshape(B, T, NT, D)
        return x + torch.cat([self.hand_embedding, self.skin_embedding], 0)[None, None]

    def body_tokens(self, body_f, clip):
        """The body group's tokens (B,T,62,D): 22 joints and 32 surface samples (corrected by their patch tokens through
        the gate), then the 8 arm patch tokens; body_f is the body in the pelvis frames."""
        B, T = body_f['p0'].shape[:2]
        NB = len(BODY_TOKEN_JOINTS) + N_SAMPLES
        emb = self.body_embedding[torch.as_tensor(BODY_EMBEDDING_ROWS, device=body_f['p0'].device)]
        Pj, _, S = body_fk(body_f['q0'], body_f['r6'], body_f['p0'], body_f['jrest'], body_f['smp_u'],
                           self.sample_joints)
        A = torch.cat([Pj[:, :, list(BODY_TOKEN_JOINTS)], S], 2).reshape(B * T, NB, 3)
        P, N = clip['obj_P'].reshape(B * T, -1, 3), clip['obj_N'].reshape(B * T, -1, 3)
        probe = self.probe(A, P, N)
        bone6 = torch.cat([body_f['q0'][:, :, None], body_f['r6']], 2)          # (B,T,22,6), index = joint
        own6 = torch.cat([bone6[:, :, list(BODY_TOKEN_JOINTS)], bone6[:, :, self.sample_joints]], 2)
        ctx = torch.zeros(B, T, NB, 12, device=own6.device, dtype=own6.dtype)    # no arm context for body tokens
        rel = clip['rel'][:, :, None, None].expand(-1, -1, NB, 1)
        params = self.encode_params(torch.cat([own6, ctx, rel], -1)).reshape(B * T, NB, 64)
        x = self.encode_token(torch.cat([probe, params], -1)).reshape(B, T, NB, D) + emb[None, None]
        # patch tokens: 8 surface points each, pooled by an MLP
        _, _, Sp = body_fk(body_f['q0'], body_f['r6'], body_f['p0'], body_f['jrest'], clip['patch_u'],
                           self.patch_joints)
        feat = self.probe(Sp.reshape(B * T, -1, 3), P, N)
        h = self.patch_point_mlp(feat).reshape(B, T, N_PATCHES, PATCH_POINTS * 16)
        rel = clip['rel'][:, :, None, None].expand(-1, -1, N_PATCHES, 1)
        params = self.encode_params(torch.cat([bone6[:, :, self.patch_token_joints],
                                               torch.zeros(B, T, N_PATCHES, 12, device=own6.device, dtype=own6.dtype),
                                               rel], -1))
        patch_tokens = self.patch_token_mlp(torch.cat([h, params], -1))
        n_joints = len(BODY_TOKEN_JOINTS)
        samples = slice(n_joints, n_joints + N_SAMPLES)
        delta = self.patch_gate * (patch_tokens[:, :, :N_SAMPLES] + emb[samples][None, None] - x[:, :, samples])
        x = x + torch.cat([torch.zeros(B, T, n_joints, D, device=x.device, dtype=x.dtype), delta,
                           torch.zeros(B, T, x.shape[2] - n_joints - N_SAMPLES, D, device=x.device, dtype=x.dtype)], 2)
        return torch.cat([x, patch_tokens[:, :, N_SAMPLES:] + self.arm_patch_embedding[None, None]], 2)

    def arm_update(self, x, arm):
        """The arm head: 6D updates of the upper arm (from the shoulder token), the forearm (elbow token), the wrist
        (wrist token) and the fingers (each finger joint's token, stacked in token order)."""
        p_sh, q_sh, q_el, q_wr, p6, b1, b2 = arm
        head = self.arm_head
        dp6 = torch.stack([head['fingers'](x[:, :, tk]) for tk in FINGER_TOKENS], 2)
        return (p_sh, q_sh + head['shoulder'](x[:, :, SHOULDER_TOKEN]), q_el + head['elbow'](x[:, :, ELBOW_TOKEN]),
                q_wr + head['wrist'](x[:, :, 0]), p6 + dp6, b1, b2)

    def arm_gru_update(self, arm, new, motion):
        """The arm GRU's residual on the head-updated arm (its finger part is not used)."""
        p_sh, q_sh, q_el, q_wr, p6, b1, b2 = new
        v_in = arm_vector(arm[1], arm[2], arm[3], arm[4])
        v_out = arm_vector(q_sh, q_el, q_wr, p6)
        p_el, p_wr, _ = arm_fk(p_sh, q_sh, q_el, b1, b2)
        r = self.arm_gru(torch.cat([v_out, v_out - v_in, p_wr, p_el], -1), motion)
        return (p_sh, q_sh + r[..., 0:6], q_el + r[..., 6:12], q_wr + r[..., 12:18], p6, b1, b2)

    def body_update(self, x, body_f, motion):
        """The body head (root from the pelvis token, locals 1..15 from their joint tokens), then the body GRU."""
        q0 = body_f['q0'] + self.body_head['root'](x[:, :, 0])
        rf = body_f['r6'][:, :, :N_BODY_FREE] + self.body_head['pose'](x[:, :, 1:1 + N_BODY_FREE])
        new_body = dict(body_f, q0=q0, r6=torch.cat([rf, body_f['r6'][:, :, N_BODY_FREE:]], 2))
        B, T = q0.shape[:2]
        v_in, v_out = body_vector(body_f['q0'], body_f['r6']), body_vector(new_body['q0'], new_body['r6'])
        r = self.body_gru(torch.cat([v_out, v_out - v_in], -1), motion)
        rf = new_body['r6'][:, :, :N_BODY_FREE] + r[..., 6:].reshape(B, T, N_BODY_FREE, 6)
        return dict(new_body, q0=new_body['q0'] + r[..., :6], r6=torch.cat([rf, new_body['r6'][:, :, N_BODY_FREE:]], 2))

    def write_back(self, r6, arms, G, src):
        """The body pose r6 with both arms written in: each input bone turned by the minimal rotation onto the arm's
        segment direction (so the roll about each bone stays the input's), the wrist local from the hand rotation."""
        B = r6.shape[0]
        G_col = torch.stack([G[:, :, a['collar']] for a in ARMS], 2)
        R_sh, R_el, R_wr = (rot6d_to_R(torch.cat([arms[0][j], arms[1][j]], 0)) for j in (1, 2, 3))
        R_hand = R_el @ R_wr
        unit = lambda v: v / v.norm(dim=-1, keepdim=True)                         # noqa: E731
        out = [r6[:, :, k] for k in range(r6.shape[2])]
        for i, a in enumerate(ARMS):
            rows = slice(i * B, (i + 1) * B)
            s = src[i]
            S1 = minimal_rotation(unit(s['P_elb'] - s['P_sho']), unit(R_sh[rows][..., :, 2]))
            G_sho = S1 @ s['G_sho']
            S2 = minimal_rotation(unit(torch.einsum('...ij,...j->...i', S1, s['P_wri'] - s['P_elb'])),
                                  unit(R_el[rows][..., :, 2]))
            G_elb = S2 @ S1 @ s['G_elb']
            out[a['shoulder'] - 1] = R_to_rot6d(G_col[:, :, i].transpose(-1, -2) @ G_sho)
            out[a['elbow'] - 1] = R_to_rot6d(G_sho.transpose(-1, -2) @ G_elb)
            out[a['wrist'] - 1] = R_to_rot6d(G_elb.transpose(-1, -2) @ R_hand[rows])
        return torch.stack(out, 2)
