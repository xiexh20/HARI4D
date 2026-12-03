"""Hand visibility: how much of each hand is hidden by the object or by the body, and the per-frame hidden flag that
ReachNet and TouchNet use."""
import json
from pathlib import Path

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from hari4d import config

MARGIN = 0.03     # m; an occluder must be this far in front of a hand point, more than a hand is thick
# Per side, the SAM 3D Body vertices whose dominant skinning joint is in that hand (from the LOD1 skinning weights of
# MHR, https://github.com/facebookresearch/MHR, Apache-2.0).
HAND_VERTEX_IDS = config.MHR_HAND_VERTEX_IDS
GL_FROM_CV = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], float)   # flips y and z


def hand_vertex_ids() -> dict:
    with np.load(HAND_VERTEX_IDS) as z:
        return {s: np.array(z[f'vert_idx_{s}'], np.int64) for s in ('R', 'L')}


# ------------------------------------------------------------------------------------------------ depth render
# Adapted from FoundationPose's nvdiffrast_render (use_light=False), depth only.
def projection_matrix(K, height, width, znear=0.001, zfar=100):
    """OpenGL projection of the pinhole K, y down."""
    depth = float(zfar - znear)
    q = -(zfar + znear) / depth
    qn = -2 * (zfar * znear) / depth
    return np.array([[2 * K[0, 0] / width, -2 * K[0, 1] / width, (-2 * K[0, 2] + width) / width, 0],
                     [0, 2 * K[1, 1] / height, (2 * K[1, 2] - height) / height, 0],
                     [0, 0, q, qn],
                     [0, 0, -1, 0]])


def render_depth(glctx, pos, faces, K, H, W):
    """Depth map (H, W) of a mesh given in camera coordinates (CUDA float32 vertices, int32 faces); 0 off the mesh."""
    cam = torch.eye(4, device='cuda', dtype=torch.float)[None]
    gl_cam = torch.tensor(GL_FROM_CV, device='cuda', dtype=torch.float)[None] @ cam
    proj = torch.as_tensor(projection_matrix(K, H, W).reshape(-1, 4, 4), device='cuda', dtype=torch.float)
    mtx = proj @ gl_cam
    tf = cam[..., None, :, :]
    pts_cam = (tf[..., :-1, :-1] @ pos[..., None] + tf[..., :-1, -1:])[..., 0]
    pos_homo = torch.cat((pos, torch.ones((*pos.shape[:-1], 1), dtype=torch.float, device=pos.device)), dim=-1)
    pos_clip = (mtx[:, None] @ pos_homo[None, ..., None])[..., 0]
    rast, _ = dr.rasterize(glctx, pos_clip, faces, resolution=np.asarray([H, W]))
    xyz, _ = dr.interpolate(pts_cam, rast, faces)
    return torch.flip(xyz[..., 2], dims=[1])[0]


# ------------------------------------------------------------------------------------------------ occlusion
def hidden_points(P, K, H, W, depth, mask):
    """Per point, True if it falls on the object mask or more than MARGIN behind the body depth; points off the image
    count as visible."""
    u = np.trunc(K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]).astype(np.int64)
    v = np.trunc(K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (P[:, 2] > 0)
    hidden = np.zeros(len(P), bool)
    if inside.any():
        ui, vi = u[inside], v[inside]
        z = depth[vi, ui]
        hidden[inside] = mask[vi, ui] | ((z > 0) & (z < P[inside, 2] - MARGIN))
    return hidden


def hand_occlusion(work: Path):
    """Write WORK/human/smoothed/hand_occlusion.npz {frames, occL, occR}: for each frame with a valid body, the fraction
    of each hand's vertices that lie on the object mask or behind the body."""
    smoothed = work / 'human' / 'smoothed'
    joints, body = np.load(smoothed / 'body_joints.npz'), dict(np.load(smoothed / 'body_sam3d.npz'))
    valid_joints = {int(f) for f, ok in zip(joints['frame'], joints['valid']) if ok}
    row = {int(f): i for i, f in enumerate(body['frame']) if body['valid'][i]}
    cam = json.loads((work / 'clip' / 'camera.json').read_text())
    K = np.array(cam['K'])
    H, W = cam['hw']
    masks = work / 'clip' / 'object_mask'
    frames = sorted(valid_joints & set(row))
    ids = hand_vertex_ids()
    faces = body['faces'].astype(np.int32)
    # render the body without the tested hand, or the far side of a hand thicker than MARGIN counts as hidden by it
    body_faces = {s: torch.as_tensor(faces[~np.isin(faces, ids[s]).any(1)], device='cuda', dtype=torch.int)
                  for s in ids}
    glctx = dr.RasterizeCudaContext()
    occ = {s: np.zeros(len(frames), np.float32) for s in ('L', 'R')}
    for n, f in enumerate(frames):
        V = body['verts_cam'][row[f]].astype(np.float32)
        pos = torch.as_tensor(V, device='cuda')
        mask = cv2.imread(str(masks / f'{f:05d}.png'), cv2.IMREAD_GRAYSCALE) > 127
        for s in ('L', 'R'):
            depth = render_depth(glctx, pos, body_faces[s], K, H, W).cpu().numpy()
            occ[s][n] = hidden_points(V[ids[s]].astype(np.float64), K, H, W, depth, mask).mean()
    np.savez_compressed(smoothed / 'hand_occlusion.npz', frames=np.array(frames), occL=occ['L'], occR=occ['R'])


# ------------------------------------------------------------------------------------------------ hidden flag
def hide_short_visible(hidden, min_valid=5):
    """A visible stretch shorter than min_valid frames becomes hidden, unless it is the whole clip."""
    out = np.asarray(hidden).copy()
    T = len(out)
    i = 0
    while i < T:
        if not out[i]:
            j = i
            while j < T and not out[j]:
                j += 1
            if (j - i) < min_valid and (i > 0 or j < T):
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def hidden_mask(crop_valid, occ_frac, occ_thresh=0.65, min_valid=5):
    """A frame is hidden when SAM 3D Body's hand-crop check failed or more than occ_thresh of the hand is occluded;
    short visible stretches become hidden too."""
    return hide_short_visible((~np.asarray(crop_valid, bool)) | (np.asarray(occ_frac) > occ_thresh),
                              min_valid=min_valid)


def visible_frames(work: Path, side, frames):
    """(T,) bool, True where the `side` hand is visible enough to trust. Each frame reads the nearest frame's row of
    hand_occlusion.npz and hand_validity.npz."""
    frames = np.asarray(frames).astype(int)
    occ = np.load(work / 'human' / 'smoothed' / 'hand_occlusion.npz')
    occ_frames = occ['frames'].astype(int)
    occ_frac = np.array([occ[f'occ{side}'][int(np.abs(occ_frames - f).argmin())] for f in frames])
    validity = np.load(work / 'clip' / 'hand_validity.npz')
    validity_frames = validity['frames'].astype(int)
    crop_valid = np.stack([validity['valid_lr'][np.abs(validity_frames - f).argmin()]
                           for f in frames])[:, 0 if side == 'L' else 1]
    return ~np.asarray(hidden_mask(crop_valid, occ_frac), bool)
