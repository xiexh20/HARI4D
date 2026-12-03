"""TouchNet: corrects the finger joints and the wrist rotation of one hand from the object surface near each joint.
SmplxHand is the SMPL-X hand model that places its tokens."""
import math
import pickle

import numpy as np
import torch
import torch.nn as nn

N_TOKENS = 20       # 15 finger joints and 5 fingertips

# SMPL-X hand joints of each side: the wrist and the 15 finger joints (SMPL-X order: index, middle, pinky, ring, thumb).
WRIST = {'right': 21, 'left': 20}
FINGERS = {'right': tuple(range(40, 55)), 'left': tuple(range(25, 40))}
TIP_VERTICES = (745, 317, 444, 556, 673)     # thumb, index, middle, ring and pinky tips of the 778-vertex hand
# The 16 hand joints reordered to wrist, thumb, index, middle, ring, pinky (three joints per finger, base first).
ORDER16 = [0, 13, 14, 15, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9]
# The hand joint whose frame each token uses. Tokens: three joints and the tip of each finger, thumb to pinky; a tip
# uses the frame of its finger's last joint.
TOKEN_FRAME = [ORDER16[1 + 3 * (t // 4) + min(t % 4, 2)] for t in range(N_TOKENS)]


class TouchNet(nn.Module):
    """Tokens are the 15 finger joints and 5 fingertips of every frame of a window: the joint position in the wrist
    frame (joint encoder) next to a PointNet summary of the nearest object samples in the joint's frame (surface
    encoder), plus learned hidden-hand and contact embeddings and sinusoidal encodings of frame and token. Blocks of
    temporal and spatial attention feed a displacement head (per token, in its joint frame) and a wrist head (an
    axis-angle per frame)."""

    def __init__(self, window=90, width=256, blocks=2, sensor_radius=0.04, wrist_cap=math.radians(30)):
        super().__init__()
        self.window, self.width = window, width
        self.sensor_radius, self.wrist_cap = sensor_radius, wrist_cap
        self.joint_encoder = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, width // 2))
        self.surface_encoder = SurfaceEncoder(width // 2)
        self.hidden_emb = nn.Parameter(torch.zeros(width))
        self.contact_emb = nn.Parameter(torch.zeros(width))
        # persistent: the tables come from the checkpoint and differ from sinusoid() in the last bits
        self.register_buffer('pe_frame', sinusoid(window, width // 2))
        self.register_buffer('pe_token', sinusoid(N_TOKENS, width // 2))
        self.blocks = nn.ModuleList([Block(width) for _ in range(blocks)])
        self.displacement_head = nn.Linear(width, 3)
        self.wrist_head = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 3))

    def tokens(self, joints, samples, normals, near):
        """Token features (B,T,J,width) from the token positions in the wrist frame, joints (B,T,J,3), and the nearest
        object samples in each token's joint frame: samples and normals (B,T,J,K,3) and near (B,T,J,K), whether each
        sample lies within the sensor radius."""
        B, T, J, K, _ = samples.shape
        feat = torch.cat([samples, normals, near[..., None]], -1)
        surface = self.surface_encoder(feat.reshape(B * T * J, K, 7), near.reshape(B * T * J, K))
        return torch.cat([self.joint_encoder(joints), surface.reshape(B, T, J, self.width // 2)], -1)

    def forward(self, tokens, hidden, contact):
        """tokens (B,T,J,width), hidden (B,T) bool, contact (B,T) HOI-DETR contact flag in {0, 1} -> the displacement of
        each token in its joint frame (B,T,J,3) and the raw wrist axis-angle (B,T,3)."""
        x = torch.where(hidden[..., None, None], tokens + self.hidden_emb, tokens)
        x = x + contact.to(x.dtype)[..., None, None] * self.contact_emb
        x = x + torch.cat([self.pe_frame[None, :, None].expand(-1, -1, N_TOKENS, -1),
                           self.pe_token[None, None].expand(-1, self.window, -1, -1)], -1)
        for block in self.blocks:
            x = block(x)
        return self.displacement_head(x), self.wrist_head(x.mean(2))


class SurfaceEncoder(nn.Module):
    """PointNet over a token's object samples (position, normal, within-radius flag): a shared MLP, the mean over the
    samples within the radius and a linear layer; zero when no sample is within the radius."""

    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv1d(7, 64, 1), nn.GELU(), nn.Conv1d(64, 128, 1), nn.GELU(),
                                 nn.Conv1d(128, 128, 1))
        self.out = nn.Linear(128, width)

    def forward(self, points, near):
        """points (N,K,7), near (N,K) bool -> (N,width)."""
        x = self.mlp(points.transpose(1, 2)).transpose(1, 2)
        count = near.sum(1, keepdim=True).clamp_min(1.0)
        x = (x * near[..., None]).sum(1) / count
        x = self.out(x)
        return x * (near.sum(1, keepdim=True) > 0)


class Block(nn.Module):
    """Pre-norm temporal attention (each token over the frames) and spatial attention (each frame over its tokens), each
    followed by a feed-forward layer."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.spatial_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1, self.norm2, self.norm3, self.norm4 = (nn.LayerNorm(width) for _ in range(4))
        self.ff1 = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.ff2 = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        B, T, J, D = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B * J, T, D)
        h = h + attend(self.temporal_attn, self.norm1, h)
        h = h + self.ff1(self.norm2(h))
        h = h.reshape(B, J, T, D).permute(0, 2, 1, 3).reshape(B * T, J, D)
        h = h + attend(self.spatial_attn, self.norm3, h)
        h = h + self.ff2(self.norm4(h))
        return h.reshape(B, T, J, D)


def attend(attn, norm, h):
    # separate q, k, v tensors as in training: a shared one takes MultiheadAttention's packed path (last bits differ)
    return attn(norm(h), norm(h), norm(h))[0]


def sinusoid(n, dim):
    pos = torch.arange(n)[:, None]
    div = torch.exp(torch.arange(0, dim, 2) * (-np.log(1e4) / dim))
    out = torch.zeros(n, dim)
    out[:, 0::2] = torch.sin(pos * div)
    out[:, 1::2] = torch.cos(pos * div)
    return out


class SmplxHand(nn.Module):
    """One SMPL-X hand, posed by forward kinematics on a per-frame rest hand, with the finger pose blend shapes and the
    skinning weights of the body model (the forearm's weight folded into the wrist). The left hand is posed as itself
    and its output mirrored into the right hand's convention (x -> -x), which is how TouchNet sees both hands."""

    def __init__(self, smplx, vertex_ids, side):
        super().__init__()
        joints, self.parents = hand_joints(smplx, side)
        self.left = side == 'left'
        W = smplx['weights'][vertex_ids][:, list(joints)].astype(np.float64)
        W[:, 0] += 1.0 - W.sum(1)
        cols = np.concatenate([np.arange((k - 1) * 9, k * 9) for k in FINGERS[side]])
        P = smplx['posedirs'][vertex_ids][:, :, cols].astype(np.float64)
        # float32 copies that keep numpy's memory layout: it sets the summation order of the skinning below
        self.register_buffer('posedirs', torch.as_tensor(P, dtype=torch.float32), persistent=False)
        self.register_buffer('weights', torch.as_tensor(W, dtype=torch.float32), persistent=False)
        self.register_buffer('tips', torch.as_tensor(TIP_VERTICES), persistent=False)

    def forward(self, Gw, Rf, J0, V0):
        """Gw (N,3,3) wrist rotation, Rf (N,15,3,3) local finger rotations (SMPL-X order), J0 (N,16,3) and V0 (N,778,3)
        the rest joints and vertices -> J21 (N,21,3), the wrist at the origin, then three joints and the tip of each
        finger, thumb to pinky; and A (N,16,4,4), the joint transforms."""
        N = Gw.shape[0]
        G, p = [Gw], [Gw.new_zeros(N, 3)]
        for k in range(1, 16):
            parent = self.parents[k]
            p.append(p[parent] + torch.einsum('...ij,...j->...i', G[parent], J0[..., k, :] - J0[..., parent, :]))
            G.append(G[parent] @ Rf[..., k - 1, :, :])
        G, J = torch.stack(G, -3), torch.stack(p, -2)
        eye = torch.eye(3, device=Rf.device, dtype=Rf.dtype)
        Vb = V0 + torch.einsum('vcf,...f->...vc', self.posedirs, (Rf - eye).flatten(-3))
        X = torch.einsum('...kij,...vkj->...vki', G, Vb[..., :, None, :] - J0[..., None, :, :]) + J[..., None, :, :]
        tips = (self.weights[..., None] * X).sum(-2)[..., self.tips, :]
        if self.left:
            s = Gw.new_tensor([-1.0, 1.0, 1.0])
            J, tips, G = J * s, tips * s, G * (s[:, None] * s[None, :])
        A = Gw.new_zeros(N, 16, 4, 4)
        A[:, :, :3, :3] = G
        A[:, :, :3, 3] = J
        A[:, :, 3, 3] = 1.0
        return to_j21(J, tips), A


def to_j21(J, tips):
    """J (...,16,3) hand joints in SMPL-X order and tips (...,5,3) fingertips -> (...,21,3): the wrist, then three
    joints and the tip of each finger, thumb to pinky."""
    out = [J[..., :1, :]]
    for f in range(5):
        out.append(J[..., ORDER16[1 + 3 * f:4 + 3 * f], :])
        out.append(tips[..., f:f + 1, :])
    return torch.cat(out, -2)


def hand_joints(smplx, side):
    """The SMPL-X indices of the wrist and the 15 finger joints of `side`, and each one's parent within that list."""
    parents = smplx['kintree_table'][0]
    joints = (WRIST[side],) + FINGERS[side]
    return joints, [-1] + [joints.index(int(parents[k])) for k in FINGERS[side]]


def hand_vertex_ids(path, side):
    """The SMPL-X indices of the 778 MANO hand vertices of `side` ('right' or 'left')."""
    with open(path, 'rb') as f:
        return np.asarray(pickle.load(f)[f'{side}_hand'], np.int64)
