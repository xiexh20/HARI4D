"""ReachNet's SMPL-X body: its joints, which TouchNet uses as the anchor arm, and the write-in of TouchNet's wrist
rotations and fingers."""
import json
from pathlib import Path

import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation

from hari4d import config

SMPLX_KEYS = ('global_orient', 'body_pose', 'transl', 'betas', 'expression', 'left_hand_pose', 'right_hand_pose')
# SMPL-X joint indices of each arm, and its hand-pose parameter
ARM = {'R': dict(elbow=19, wrist=21, hand='right_hand_pose'), 'L': dict(elbow=18, wrist=20, hand='left_hand_pose')}
# TouchNet works in the right hand's convention: the left hand is mirrored by S = diag(-1, 1, 1), so a rotation R maps
# to S R S and a rotation vector w to w * (1, -1, -1).
REFLECT = {'R': np.ones(3), 'L': np.array([-1.0, 1.0, 1.0])}
REFLECT_ROTVEC = {'R': np.ones(3), 'L': np.array([1.0, -1.0, -1.0])}


def keep_frames(work: Path) -> list:
    """Frames with a valid body (smoothed body_joints.npz) and an object pose (the filled track), sorted."""
    joints = np.load(work / 'human' / 'smoothed' / 'body_joints.npz')
    valid = {int(f) for f, ok in zip(joints['frame'], joints['valid']) if ok}
    track = json.loads((work / 'human' / 'filled_track' / 'poses.json').read_text())
    return [f for f in sorted(int(k) for k in track) if f in valid]


def reachnet_body(work: Path, keep) -> dict:
    """ReachNet's SMPL-X parameters (WORK/human/reachnet.npz) at the frames `keep`, float32."""
    with np.load(work / 'human' / 'reachnet.npz') as z:
        row = {int(f): i for i, f in enumerate(z['frames'])}
        rows = np.array([row[f] for f in keep])
        return {k: np.asarray(z[k])[rows].astype(np.float32) for k in SMPLX_KEYS}


def anchor_arm(work: Path):
    """Write WORK/human/anchor_arm.npz {J (n, 127, 3) float32, clip_frames}, the SMPL-X joints of ReachNet's body. The
    whole clip is one batch, since the batch size changes the low bits."""
    keep = keep_frames(work)
    body = reachnet_body(work, keep)
    model = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False, flat_hand_mean=True,
                        batch_size=len(keep))
    z3 = torch.zeros(len(keep), 3)
    with torch.no_grad():
        out = model(**{k: torch.as_tensor(v) for k, v in body.items()}, jaw_pose=z3, leye_pose=z3, reye_pose=z3)
    J = out.joints.numpy().astype(np.float32)
    np.savez(work / 'human' / 'anchor_arm.npz', J=J, clip_frames=np.asarray(keep, np.int64))


def rot6d_to_R(x):
    """(..., 6) -> (..., 3, 3), the first two columns (Zhou et al.)."""
    a, b = x[..., :3], x[..., 3:]
    c1 = torch.nn.functional.normalize(a, dim=-1)
    c2 = torch.nn.functional.normalize(b - (c1 * b).sum(-1, True) * c1, dim=-1)
    return torch.stack([c1, c2, torch.linalg.cross(c1, c2)], -1)


def body_globals(global_orient, body_pose, parents):
    """Global rotations (N, 3, 3) of SMPL-X joints 0..21 by forward kinematics, as a list."""
    G = [Rotation.from_rotvec(global_orient).as_matrix()]
    for j in range(1, 22):
        G.append(np.einsum('nij,njk->nik', G[parents[j]],
                           Rotation.from_rotvec(body_pose[:, (j - 1) * 3:j * 3]).as_matrix()))
    return G


def touchnet_hand(work: Path, side, keep):
    """The despiked TouchNet hand of `side` on the frames `keep`, mirrored back to its own side: the wrist's global
    rotation (N, 3, 3) in the camera frame and the finger rotation vectors (N, 45)."""
    with np.load(work / 'human' / f'despiked_{side}.npz') as z:
        row = {int(f): i for i, f in enumerate(z['frames'])}
        rows = np.array([row[f] for f in keep])
        g6, p6 = z['g6'][rows], z['p6'][rows].reshape(len(keep), 15, 6)
    with torch.no_grad():
        R = rot6d_to_R(torch.as_tensor(np.ascontiguousarray(g6), dtype=torch.float32)).numpy()
        Rf = rot6d_to_R(torch.as_tensor(np.ascontiguousarray(p6.reshape(-1, 6)), dtype=torch.float32)).numpy()
    fingers = Rotation.from_matrix(Rf).as_rotvec().reshape(len(R), 15, 3)
    S = np.diag(REFLECT[side])
    R = np.einsum('ij,...jk,kl->...il', S, np.asarray(R, np.float64), S)
    return R, (fingers * REFLECT_ROTVEC[side]).reshape(len(R), 45)


def write_in(work: Path):
    """Write WORK/human/body_touchnet.npz: ReachNet's body with TouchNet's fingers and wrist rotations (local rotation
    G_elbow^T R_hand). Only rotations change, so each wrist stays where ReachNet put it."""
    keep = keep_frames(work)
    body = reachnet_body(work, keep)
    with np.load(config.SMPLX_NEUTRAL) as z:
        parents = z['kintree_table'][0].tolist()
    G = body_globals(body['global_orient'], body['body_pose'], parents)
    body_pose = body['body_pose'].copy()
    for side in ('R', 'L'):
        arm = ARM[side]
        R_hand, fingers = touchnet_hand(work, side, keep)
        local = np.einsum('nji,njk->nik', G[arm['elbow']], R_hand)
        wrist = arm['wrist']
        body_pose[:, (wrist - 1) * 3:wrist * 3] = Rotation.from_matrix(local).as_rotvec().astype(body_pose.dtype)
        body[arm['hand']] = fingers.astype(body[arm['hand']].dtype)
    body['body_pose'] = body_pose
    np.savez_compressed(work / 'human' / 'body_touchnet.npz', frames=np.array(keep), **{k: body[k] for k in SMPLX_KEYS})
