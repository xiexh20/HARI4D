"""Object tracking: FoundationPose with our history-conditioned refiner, from the start pose forward to the end of the
clip, then backward to its start, with a Kalman filter, a stillness freeze, the contact-depth slide and an IoU rescue.
Usage: python -m hari4d.object.track WORK (writes WORK/object/track/)"""
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # must be set before torch is imported
import numpy as np  # noqa: E402
import torch  # noqa: E402

GPU_CAP_MIB = 7000
if __name__ == '__main__':
    # Cap CUDA memory before FoundationPose loads: the cap can change which algorithms fit, and with them the results.
    _total = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_MIB / _total), 0)
    print(f'CUDA memory cap {GPU_CAP_MIB} MiB of {_total:.0f} MiB', flush=True)

import cv2  # noqa: E402
import scipy.linalg  # noqa: E402
import torch.nn as nn  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from hari4d.config import CKPT_TRACKER, FOUNDATIONPOSE  # noqa: E402
from hari4d.object.contact import clip_frames, image_hw, read_mask  # noqa: E402
from hari4d.object.depth import AnchoredDepth  # noqa: E402

sys.path.insert(0, str(FOUNDATIONPOSE))   # its modules import each other by bare name
from Utils import (egocentric_delta_pose_to_pose, make_mesh_tensors, nvdiffrast_render, set_seed,  # noqa: E402
                   so3_exp_map)
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: E402
import learning.datasets.h5_dataset as fp_dataset  # noqa: E402
import learning.training.predict_pose_refine as fp_refine  # noqa: E402
import learning.training.predict_score as fp_score  # noqa: E402
from learning.models.refine_network import RefineNet  # noqa: E402
from learning.training.predict_pose_refine import make_crop_data_batch  # noqa: E402
import nvdiffrast.torch as dr  # noqa: E402

logging.getLogger().setLevel(logging.WARNING)   # FoundationPose logs every step at INFO

RENDER_BS, XYZ_CHUNK = 32, 16   # FoundationPose batch sizes for the tracker (the init uses 16, 32)
REFINE_ITER = 2                 # refiner iterations per frame
KF_SCALE = 0.05                 # Kalman measurement-noise scale (FoundationPose++)
RESCUE_DEBOUNCE = 3             # frames failing the IoU check in a row before the rescue runs
RESCUE_MARGIN = 0.05            # a rescued pose must beat the current IoU by this
RESCUE_ROT_DEG = 13.0           # rotation continuity: this many deg + RESCUE_VELO per frame since the last pose that
RESCUE_VELO = 1.0               # passed the IoU check
RESCUE_KEEP = 30                # rescue candidates kept by IoU
RESCUE_FROZEN_ROT_MARGIN = 0.2  # on a held frame, a full rescue rotation must beat the hybrid's IoU by this
RESCUE_DEPTH_CLEAN = 1.5        # m behind the pelvis: deeper pixels are removed for the rescue's registration
SLIDE_GAP = 0.20                # m: hand-to-object gap of a hand in contact


# ------------------------------------------------------------------------------------------------ shared with init.py
def foundationpose_batches(render_bs, xyz_chunk):
    """Set FoundationPose's render batch and depth-to-xyz chunk sizes. Both bound memory but also change the last bits
    of its poses, so the init and the tracker each keep their own."""
    fp_refine.RENDER_BS = fp_score.RENDER_BS = render_bs
    fp_dataset.XYZ_CHUNK = xyz_chunk


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr[..., ::-1].copy()


def load_mesh(path):
    mesh = trimesh.load(str(path), force='mesh', process=False)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError(f'empty mesh: {path}')
    return mesh


def cluster_keep_order(poses, rot_deg=10.0, trans_m=0.1):
    """Indices of the poses kept by a greedy de-duplication, in input order (FoundationPose sorts them by score)."""
    R, T = poses[:, :3, :3], poses[:, :3, 3]
    cos_thr = np.cos(np.radians(rot_deg))
    keep = [0]
    for i in range(1, len(poses)):
        near = np.linalg.norm(T[keep] - T[i], axis=1) < trans_m
        if not near.any():
            keep.append(i)
            continue
        c = (np.einsum('ij,nij->n', R[i], R[keep][near]) - 1.0) / 2.0
        if not (c > cos_thr).any():
            keep.append(i)
    return np.array(keep, np.int64)


# ---------------------------------------------------------------------------------------------------- Kalman filter
class KalmanFilter6D:
    """Constant-velocity Kalman filter on the pose as xyz + 'xyz' Euler angles, from FoundationPose++
    (https://github.com/teal024/FoundationPose-plus-plus, src/utils/kalman_filter_6d.py)."""

    def __init__(self, measurement_noise_scale):
        ndim, dt = 6, 1.0
        self.motion = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self.motion[i, ndim + i] = dt
        self.observe = np.eye(ndim, 2 * ndim)
        self.observe_xy = np.zeros((2, 2 * ndim))
        self.observe_xy[0, 0] = 1
        self.observe_xy[1, 1] = 1
        self.w_trans_xy = 1. / 40
        self.w_trans = 1. / 10
        self.w_rot = 1. / 20
        self.w_vel_trans = 1. / 20
        self.w_vel_rot = 1. / 40
        self.noise_scale = measurement_noise_scale

    def initiate(self, measurement):
        mean = np.r_[measurement, np.zeros_like(measurement)]
        s_xyz = max(np.linalg.norm(measurement[:3]), 1e-5)
        s_rot = max(np.linalg.norm(measurement[3:]), 1e-5)
        std = ([0.2 * self.w_trans * s_xyz] * 3 + [0.2 * self.w_rot * s_rot] * 3
               + [1 * self.w_vel_trans * s_xyz] * 3 + [1 * self.w_vel_rot * s_xyz] * 3)
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        s_xyz, s_rot = mean[2], mean[5]
        std_pos = [self.w_trans * s_xyz] * 3 + [self.w_rot * s_rot] * 3
        std_vel = [self.w_vel_trans * s_xyz] * 3 + [self.w_vel_rot * s_rot] * 3
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = np.dot(mean, self.motion.T)
        cov = np.linalg.multi_dot((self.motion, cov, self.motion.T)) + motion_cov
        return mean, cov

    def update(self, mean, cov, measurement):
        """Correct with a measured pose."""
        s_xyz, s_rot = mean[2], mean[5]
        std = [self.noise_scale * self.w_trans * s_xyz] * 3 + [self.noise_scale * self.w_rot * s_rot] * 3
        return self._correct(mean, cov, measurement, self.observe, std)

    def update_from_xy(self, mean, cov, measurement_xy):
        """Correct with a measured x, y only (the mask's box centre on its ray, at the pose's depth)."""
        s_xy = max(np.linalg.norm(mean[:2]), 1e-5)
        return self._correct(mean, cov, measurement_xy, self.observe_xy, [self.w_trans_xy * s_xy] * 2)

    @staticmethod
    def _correct(mean, cov, z, H, std):
        S = np.linalg.multi_dot((H, cov, H.T)) + np.diag(np.square(std))
        chol = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(chol, np.dot(cov, H.T).T, check_finite=False).T
        mean = mean + np.dot(z - np.dot(H, mean), gain.T)
        cov = cov - np.linalg.multi_dot((gain, S, gain.T))
        return mean, cov


def pose_to_6d(pose):
    """Pose tensor to xyz + 'xyz' Euler angles."""
    p = pose.detach().cpu().numpy().reshape(4, 4)
    return np.r_[p[:3, 3], Rotation.from_matrix(p[:3, :3]).as_euler('xyz', degrees=False)]


def pose_from_6d(x):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler('xyz', x[3:], degrees=False).as_matrix()
    m[:3, 3] = x[:3]
    return m


def mask_box_centre(path, hw):
    """Centre of the object mask's bounding box (the filter's 2-D anchor); None when fewer than 20 pixels are set."""
    m = read_mask(path, hw)
    if m is None:
        return None
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    return float(xs.min() + xs.max()) / 2.0, float(ys.min() + ys.max()) / 2.0


def xy_at_depth(pose, K, x, y):
    """Camera-frame x, y of the image point (x, y) at the pose's depth."""
    tz = pose[2, 3]
    return (x - K[0, 2]) * tz / K[0, 0], (y - K[1, 2]) * tz / K[1, 1]


# ----------------------------------------------------------------------------------------------- the refiner's history
RING_N = 90                     # history length in tracked poses
STEP_DIM = 7                    # per step: 3 rotation + 3 translation + valid flag
ROT_NORM = 0.3490658503988659   # FoundationPose's refiner rot_normalizer (20 deg) in rad


def so3_log(R):
    """Axis-angle (3,) of a rotation matrix."""
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    ang = math.acos(c)
    if ang < 1e-7:
        return np.zeros(3, np.float64)
    if abs(math.pi - ang) < 1e-4:            # near pi: from the symmetric part
        A = (R + np.eye(3)) / 2.0
        ax = np.sqrt(np.clip(np.diag(A), 0, 1))
        k = int(np.argmax(ax))
        ax = A[:, k] / max(ax[k], 1e-8)
        ax = ax / max(np.linalg.norm(ax), 1e-8)
        return ax * ang
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (ang / (2.0 * math.sin(ang)))


def history_steps(poses, radius):
    """Steps between consecutive newest-first poses (centred mesh, camera frame): row k < n_valid is
    [log(R_k R_k+1^T) / ROT_NORM, (t_k - t_k+1) / radius, 1], the other rows are 0; radius is half the mesh diameter.
    Returns (steps (RING_N, 7) float32, n_valid)."""
    seq = np.zeros((RING_N, STEP_DIM), np.float32)
    n_valid = max(0, min(len(poses) - 1, RING_N))
    r = max(radius, 1e-6)
    for k in range(n_valid):
        A = np.asarray(poses[k], np.float64)
        B = np.asarray(poses[k + 1], np.float64)
        seq[k, 0:3] = so3_log(A[:3, :3] @ B[:3, :3].T) / ROT_NORM
        seq[k, 3:6] = (A[:3, 3] - B[:3, 3]) / r
        seq[k, 6] = 1.0
    np.clip(seq, -5.0, 5.0, out=seq)
    return seq, n_valid


class HistoryRefineNet(nn.Module):
    """FoundationPose's refiner with its rotation and translation tokens FiLM-modulated by an MLP over the flattened
    history, relative to the empty history so that an empty history leaves the refiner unchanged."""

    def __init__(self, base, hidden=128):
        super().__init__()
        self.encodeA = base.encodeA
        self.encodeAB = base.encodeAB
        self.pos_embed = base.pos_embed
        self.trans_head = base.trans_head
        self.rot_head = base.rot_head
        d = 512                         # RefineNet's embed_dim
        self.hist_mlp = nn.Sequential(nn.Linear(RING_N * STEP_DIM, hidden), nn.ReLU(inplace=True),
                                      nn.Linear(hidden, hidden), nn.ReLU(inplace=True))
        self.film_rot = nn.Linear(hidden, 2 * d)
        self.film_trans = nn.Linear(hidden, 2 * d)

    @staticmethod
    def film(tokens, z, lin, z0):
        g, b = lin(z).chunk(2, dim=-1)
        g, b = torch.tanh(g), torch.tanh(b)
        g0, b0 = lin(z0).chunk(2, dim=-1)
        g = g - torch.tanh(g0)
        b = b - torch.tanh(b0)
        return tokens * (1.0 + g[:, None, :]) + b[:, None, :]

    def forward(self, A, B, steps, n_valid):
        bs = len(A)
        x = self.encodeA(torch.cat([A, B], dim=0))
        ab = self.encodeAB(torch.cat((x[:bs], x[bs:]), 1).contiguous())
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        N = steps.shape[1]
        n = n_valid.to(steps.device).long().clamp(min=0, max=N)
        keep = (torch.arange(N, device=steps.device)[None, :] < n[:, None]).to(steps.dtype)
        flat = (steps * keep[:, :, None]).reshape(steps.shape[0], -1)
        z = self.hist_mlp(flat.to(ab.dtype))
        z0 = self.hist_mlp(torch.zeros_like(flat).to(ab.dtype))
        tr, ro = self.trans_head[0](ab), self.rot_head[0](ab)
        tr = self.film(tr, z, self.film_trans, z0)
        ro = self.film(ro, z, self.film_rot, z0)
        return {'trans': self.trans_head[1](tr).mean(dim=1), 'rot': self.rot_head[1](ro).mean(dim=1)}


class HistoryPredictor(PoseRefinePredictor):
    """FoundationPose's refine predictor running HistoryRefineNet. It keeps its own history: every call with a single
    pose is a tracked frame, and the refined pose joins the history."""

    def __init__(self, ckpt):
        super().__init__()
        model = HistoryRefineNet(RefineNet(cfg=self.cfg, c_in=self.cfg['c_in']).cuda()).cuda()
        model.load_state_dict(torch.load(str(ckpt), map_location='cpu', weights_only=True)['model'], strict=True)
        self.model = model.eval()
        self.reset()

    def reset(self):
        self.history = []                    # newest first

    @torch.inference_mode()
    def predict(self, rgb, depth, K, ob_in_cams, xyz_map, normal_map=None, get_vis=False, mesh=None, mesh_tensors=None,
                glctx=None, mesh_diameter=None, iteration=5):
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        poses = torch.as_tensor(ob_in_cams, device='cuda', dtype=torch.float)
        one_frame = len(ob_in_cams) == 1     # a tracked frame (a registration refines many hypotheses at once)
        rgb_t = torch.as_tensor(rgb, device='cuda', dtype=torch.float)
        depth_t = torch.as_tensor(depth, device='cuda', dtype=torch.float)
        xyz_t = torch.as_tensor(xyz_map, device='cuda', dtype=torch.float)
        radius = float(mesh_diameter) / 2.0
        bs = 1024
        for _ in range(iteration):
            pd = make_crop_data_batch(self.cfg.input_resize, poses, mesh, rgb_t, depth_t, K,
                                      crop_ratio=self.cfg['crop_ratio'], normal_map=None, xyz_map=xyz_t, cfg=self.cfg,
                                      glctx=glctx, mesh_tensors=mesh_tensors, dataset=self.dataset,
                                      mesh_diameter=mesh_diameter)
            out = []
            for b in range(0, pd.rgbAs.shape[0], bs):
                A = torch.cat([pd.rgbAs[b:b + bs].cuda(), pd.xyz_mapAs[b:b + bs].cuda()], dim=1).float()
                B = torch.cat([pd.rgbBs[b:b + bs].cuda(), pd.xyz_mapBs[b:b + bs].cuda()], dim=1).float()
                steps, n = history_steps(self.history, radius)
                steps = torch.as_tensor(steps, device=A.device).float()[None].expand(A.shape[0], -1, -1)
                n = torch.full((A.shape[0],), int(n), dtype=torch.long, device=A.device)
                with torch.autocast('cuda', enabled=self.amp):
                    o = self.model(A, B, steps, n)
                o = {k: v.float() for k, v in o.items()}
                trans = o['trans'] * (mesh_diameter / 2)
                rot = so3_exp_map(torch.tanh(o['rot']) * self.cfg['rot_normalizer']).permute(0, 2, 1)
                out.append(egocentric_delta_pose_to_pose(pd.poseA[b:b + bs], trans_delta=trans, rot_mat_delta=rot))
            poses = torch.cat(out, dim=0).reshape(len(ob_in_cams), 4, 4)
        torch.cuda.empty_cache()
        if one_frame:
            self.history.insert(0, poses[0].detach().cpu().numpy().reshape(4, 4).copy())
            del self.history[RING_N:]
        return poses, None


# ---------------------------------------------------------------------------------------------------- tracker pieces
class StillGate:
    """A frame is still when the object mask's centroid moved at most pix_thr px since the previous frame, for min_run
    frames in a row, while the mask keeps an IoU of shape_iou_min with the mask at the start of the hold (a centroid
    alone misses a turn in place). mask_of(frame) returns the object mask or None."""

    def __init__(self, mask_of, pix_thr=2.0, min_run=2, shape_iou_min=0.85):
        self.mask_of = mask_of
        self.pix_thr, self.min_run, self.shape_iou_min = float(pix_thr), int(min_run), float(shape_iou_min)
        self.hold_mask = None
        self.centroids = {}
        self.run = 0

    def centroid(self, f):
        if f not in self.centroids:
            m, c = self.mask_of(f), None
            if m is not None:
                m = np.asarray(m) > 0
                if m.sum() >= 20:
                    ys, xs = np.nonzero(m)
                    c = (float(xs.mean()), float(ys.mean()), int(m.sum()))
            self.centroids[f] = c
        return self.centroids[f]

    def mask(self, f):
        m = self.mask_of(f)
        if m is None:
            return None
        m = np.asarray(m) > 0
        return m if m.sum() >= 20 else None

    def same_shape(self, f, starting):
        if starting or self.hold_mask is None:
            self.hold_mask = self.mask(f)
            return True
        cur = self.mask(f)
        if cur is None or cur.shape != self.hold_mask.shape:
            return True                      # no evidence either way
        u = (cur | self.hold_mask).sum()
        if (float((cur & self.hold_mask).sum() / u) if u else 0.0) >= self.shape_iou_min:
            return True
        self.hold_mask = None
        return False

    def __call__(self, f, prev):
        a, b = self.centroid(f), self.centroid(prev)
        ok = a is not None and b is not None and float(np.hypot(a[0] - b[0], a[1] - b[1])) <= self.pix_thr
        if ok:
            ok = self.same_shape(f, starting=(self.run == 0))
        if not ok:
            self.hold_mask = None
        self.run = self.run + 1 if ok else 0
        return self.run >= self.min_run


class SilhouetteIoU:
    """IoU of the mesh's silhouette at a pose, minus the occluder, with the object mask (at the mask's resolution)."""

    def __init__(self, K, image_hw, mask_hw, mesh_tensors, glctx, iou_thresh=0.5, min_vis_px=200):
        self.glctx, self.mesh_tensors = glctx, mesh_tensors
        self.iou_thresh, self.min_vis_px = iou_thresh, min_vis_px
        (Hs, Ws), (H, W) = mask_hw, image_hw
        self.Hs, self.Ws = int(Hs), int(Ws)
        self.K = K.copy().astype(np.float32)
        self.K[0, :] *= Ws / float(W)
        self.K[1, :] *= Hs / float(H)

    def iou(self, pose, vis, occ):
        pt = torch.as_tensor(np.asarray(pose, dtype=np.float32).reshape(1, 4, 4), device='cuda')
        _, depth, _ = nvdiffrast_render(K=self.K, H=self.Hs, W=self.Ws, ob_in_cams=pt, glctx=self.glctx,
                                        mesh_tensors=self.mesh_tensors, use_light=False)
        m = (depth[0].detach().cpu().numpy() > 1e-6) & ~occ
        u = (m | vis).sum()
        return float((m & vis).sum() / u) if u else 0.0

    def check(self, pose, vis, occ):
        """(iou, fails): fails when the IoU is below iou_thresh while at least min_vis_px of the object is visible."""
        iou = self.iou(pose, vis, occ)
        return iou, iou < self.iou_thresh and int(vis.sum()) >= self.min_vis_px


class ContactSlide:
    """Contact-depth slide: when a hand in contact is more than `gap` from the object's surface after a tracked frame,
    slide the object's centre along its camera ray to the scale (81 log-spaced, 0.5 to 2) that brings the hand closest,
    if that closes the gap. Hands and pelvis are SAM 3D Body joints, in the frame of the anchored depth."""
    HIPS = (9, 10)                                                   # MHR-70 left hip, right hip
    HANDS = {'L': list(range(42, 63)), 'R': list(range(21, 42))}     # each side's 20 finger joints + wrist
    SCALES = np.exp(np.linspace(np.log(0.5), np.log(2.0), 81))

    def __init__(self, obj_dir, mesh, gap=SLIDE_GAP, clean=RESCUE_DEPTH_CLEAN):
        z = np.load(obj_dir / 'body_joints.npz', allow_pickle=True)
        ok = np.asarray(z['valid'], bool) & np.isfinite(np.asarray(z['joints_cam'])).all((1, 2))
        self.J = {int(f): np.asarray(j, np.float64) for f, j, v in zip(z['frame'], z['joints_cam'], ok) if v}
        anchor = json.loads((obj_dir / 'depth_anchor.json').read_text())
        self.contact = {int(e['frame']): (bool((e.get('contact') or {}).get('L', False)),
                                          bool((e.get('contact') or {}).get('R', False))) for e in anchor['frames']}
        V = np.asarray(mesh.vertices, np.float64)
        self.c = V.mean(0)
        self.X = V[::max(1, len(V) // 2000)]                         # surface samples for the hand gap
        self.gap, self.clean = float(gap), float(clean)

    def pelvis(self, f):
        j = self.J.get(int(f))
        return None if j is None else 0.5 * (j[self.HIPS[0]] + j[self.HIPS[1]])

    def centre(self, pose):
        return pose[:3, :3] @ self.c + pose[:3, 3]

    def hand_gap(self, pose, f, scales=(1.0,)):
        """Distance from the joints of the hands in contact to the object's surface, with the centre slid by each scale
        along its ray; None when no hand is in contact or the frame has no body."""
        j = self.J.get(int(f))
        on_l, on_r = self.contact.get(int(f), (False, False))
        if j is None or not (on_l or on_r):
            return None
        cen = self.centre(pose)
        Xc = self.X @ pose[:3, :3].T + pose[:3, 3]
        hands = np.concatenate([j[self.HANDS[s]] for s, on in (('L', on_l), ('R', on_r)) if on], 0)
        out = []
        for s in scales:
            D = hands[:, None, :] - (Xc[None, :, :] + (s - 1.0) * cen)
            out.append(float(np.sqrt((D ** 2).sum(-1)).min()))
        return out

    def step(self, pose, f):
        """The slid pose, or None when the slide does not fire or cannot close the gap."""
        g = self.hand_gap(pose, f)
        if g is None or not g[0] > self.gap:
            return None
        gs = np.asarray(self.hand_gap(pose, f, self.SCALES))
        k = int(np.argmin(gs))
        if not gs[k] <= self.gap:
            return None
        new = pose.copy()
        new[:3, 3] = float(self.SCALES[k]) * self.centre(pose) - pose[:3, :3] @ self.c
        return new

    def clean_depth(self, depth, f, mask):
        """The depth map without the pixels deeper than pelvis + clean; unchanged when that would leave fewer than 50
        valid pixels under the mask."""
        p = self.pelvis(f)
        if p is None:
            return depth
        d = depth.copy()
        d[d > p[2] + self.clean] = 0.0
        if mask is not None and mask.shape == d.shape and int(((d >= 0.001) & mask.astype(bool)).sum()) < 50:
            return depth
        return d


def geodesic_deg(Ra, Rb):
    c = (np.einsum('ij,nij->n', Ra, Rb) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def masked_depth(depth, mask_path):
    """The depth map with every pixel outside the object mask set to 0 (no depth); all 0 without a mask."""
    m = read_mask(mask_path, depth.shape[:2])
    if m is None:
        m = np.zeros(depth.shape[:2], bool)
    return np.where(m, depth, 0).astype(depth.dtype)


def rescue_masks(mask_path, person_path):
    """Masks for the IoU check: vis, the object mask at its own size, and occ, the person mask at that size minus vis
    (empty without a person mask). (None, None) without an object mask."""
    vis = read_mask(mask_path)
    if vis is None:
        return None, None
    hm = read_mask(person_path, vis.shape)
    if hm is None:
        return vis, np.zeros_like(vis)
    return vis, hm & ~vis


# ---------------------------------------------------------------------------------------------------- the tracker
class Tracker:
    """Tracking state of one clip."""

    def __init__(self, work: Path, scorer, refiner, glctx):
        self.clip, self.obj, self.refiner = work / 'clip', work / 'object', refiner
        self.frames = clip_frames(self.clip)
        self.H, self.W = image_hw(self.clip)
        self.K = np.array(json.loads((self.clip / 'camera.json').read_text())['K'], np.float64)
        self.depth = AnchoredDepth(work)
        self.still = StillGate(lambda f: read_mask(self.mask(f), (self.H, self.W)))
        mesh = load_mesh(self.obj / 'object_mesh.obj')
        set_seed(0)                                  # FoundationPose draws its mesh diameter sample from the global RNG
        self.est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                                  refiner=refiner, glctx=glctx)
        self.mesh_tensors = make_mesh_tensors(mesh)
        self.slide = ContactSlide(self.obj, mesh)
        self.kf = KalmanFilter6D(KF_SCALE)
        self.tf_to_center = self.est.get_tf_to_centered_mesh().data.cpu().numpy().astype(np.float64)
        self.glctx = glctx

    def mask(self, f):
        return self.clip / 'object_mask' / f'{f:05d}.png'

    def person(self, f):
        return self.clip / 'human_mask' / f'{f:05d}.png'

    def set_pose(self, pose):
        """Re-seat FoundationPose's last pose and the Kalman filter on a pose of the original mesh."""
        self.est.pose_last = torch.as_tensor(pose @ np.linalg.inv(self.tf_to_center), device='cuda', dtype=torch.float)
        self.kf_mean, self.kf_cov = self.kf.initiate(pose_to_6d(self.est.pose_last))

    def start_leg(self, f0, pose0):
        """Restart the refiner's history, the filter, the rescue state and the stillness hold at the start pose. The
        estimator is kept, since a new one would draw a new mesh diameter."""
        self.refiner.reset()
        self.set_pose(pose0)
        self.est.H, self.est.W, self.est.K = self.H, self.W, self.K
        self.bad_run, self.last_good_R, self.last_good_i = 0, pose0[:3, :3].copy(), 0
        self.prev_pose, self.prev_f, self.was_held, self.hold = pose0.copy(), f0, False, []
        self.still.run = 0

    def run(self):
        start = json.loads((self.obj / 'start_pose.json').read_text())
        k0 = sorted(start)[0]
        f0, pose0 = int(k0), np.asarray(start[k0], np.float64).reshape(4, 4)
        forward = [f for f in self.frames if f >= f0][1:]
        backward = [f for f in self.frames if f < f0][::-1]
        print(f'start pose at frame {f0}: {len(forward)} frames after it, {len(backward)} before', flush=True)
        poses = {f'{f0:05d}': pose0.tolist()}
        vis0, _ = rescue_masks(self.mask(f0), self.person(f0))
        self.sil = SilhouetteIoU(self.K, (self.H, self.W), vis0.shape[:2] if vis0 is not None else (self.H, self.W),
                                 self.mesh_tensors, self.glctx)
        for leg, seq in enumerate((forward, backward)):
            if leg == 0 or seq:
                self.start_leg(f0, pose0)
            for i, f in enumerate(seq, start=1):
                self.step(i, f, poses)
        return f0, poses

    def step(self, i, f, poses):
        rgb, depth = load_rgb(self.clip / 'rgb' / f'{f:05d}.jpg'), self.depth(f)
        if self.still(f, self.prev_f):
            # still: hold the emitted pose and restart the filter on it (no velocity or covariance survives the
            # freeze); the held pose is still checked, and a rescue accepted here becomes the pose of the whole hold
            pose = self.prev_pose.copy()
            self.kf_mean, self.kf_cov = self.kf.initiate(pose_to_6d(self.est.pose_last))
            if not self.was_held:
                self.hold = []
            pose, accepted = self.check(i, f, rgb, depth, pose, held=True)
            if accepted:
                for g in self.hold:
                    poses[f'{g:05d}'] = pose.tolist()
                self.prev_pose = pose.copy()
            self.hold.append(int(f))
            self.was_held = True
            poses[f'{f:05d}'] = pose.tolist()
            self.prev_f = f
            return
        self.was_held = False
        box_centre = mask_box_centre(self.mask(f), (self.H, self.W))
        self.kf_mean, self.kf_cov = self.kf.update(self.kf_mean, self.kf_cov, pose_to_6d(self.est.pose_last))
        if box_centre is not None:
            last = self.est.pose_last.detach().cpu().numpy().reshape(4, 4)
            xy = np.array(xy_at_depth(last, self.K, *box_centre))
            self.kf_mean, self.kf_cov = self.kf.update_from_xy(self.kf_mean, self.kf_cov, xy)
        self.est.pose_last = torch.as_tensor(pose_from_6d(self.kf_mean[:6]), device='cuda', dtype=torch.float)
        pose = self.est.track_one(rgb=rgb, depth=masked_depth(depth, self.mask(f)), K=self.K, iteration=REFINE_ITER)
        self.kf_mean, self.kf_cov = self.kf.predict(self.kf_mean, self.kf_cov)
        pose = np.asarray(pose).reshape(4, 4)
        # contact-depth slide before the IoU check; the slid pose is kept only if its IoU is not lower
        slid = self.slide.step(pose, f)
        if slid is not None:
            vis, occ = rescue_masks(self.mask(f), self.person(f))
            if vis is not None:
                iou_tracked = self.sil.iou(pose, vis, occ)
                if self.sil.iou(slid, vis, occ) < iou_tracked:
                    slid = None
        if slid is not None:
            pose = slid
            self.set_pose(pose)
        pose, _ = self.check(i, f, rgb, depth, pose, held=False)
        poses[f'{f:05d}'] = pose.tolist()
        self.prev_pose, self.prev_f = pose.copy(), f

    def check(self, i, f, rgb, depth, pose, held):
        """IoU check of the pose. After RESCUE_DEBOUNCE failing frames in a row it runs the rescue, a global
        registration on the frame's cleaned, masked depth, accepted when it beats the current IoU by RESCUE_MARGIN.
        Returns (pose, accepted)."""
        vis, occ = rescue_masks(self.mask(f), self.person(f))
        if vis is None:
            return pose, False
        iou, fails = self.sil.check(pose, vis, occ)
        self.bad_run = self.bad_run + 1 if fails else 0
        if not fails:
            self.last_good_R, self.last_good_i = pose[:3, :3].copy(), i
        if self.bad_run < RESCUE_DEBOUNCE:
            return pose, False
        saved = self.est.pose_last.clone()
        d = masked_depth(self.slide.clean_depth(depth, f, vis), self.mask(f))
        self.est.register(K=self.K, rgb=rgb, depth=d, ob_mask=vis.astype(bool), iteration=5)
        P = self.est.poses.data.cpu().numpy().astype(np.float64)
        cand = np.einsum('nij,jk->nik', P[cluster_keep_order(P)], self.tf_to_center)
        iou_c = np.array([self.sil.iou(c, vis, occ) for c in cand])
        # of the RESCUE_KEEP best hypotheses by IoU, take the first in score order within the rotation bound
        keep = np.zeros(len(cand), bool)
        keep[np.argsort(-iou_c)[:RESCUE_KEEP]] = True
        # continuity from the last pose that passed the check (a rescue never becomes that reference)
        bound = RESCUE_ROT_DEG + (i - self.last_good_i) * RESCUE_VELO
        ok = keep & (geodesic_deg(self.last_good_R, cand[:, :3, :3]) < bound)
        if ok.any():
            sel = int(np.flatnonzero(ok)[0])
        else:
            # no rotation passes: IoU cannot judge the orientation of a near-symmetric object, so only the best-IoU
            # translation with the current rotation
            top = np.argsort(-iou_c)[:RESCUE_KEEP]
            hyb = cand[top].copy()
            hyb[:, :3, :3] = pose[:3, :3]
            iou_h = np.array([self.sil.iou(h, vis, occ) for h in hyb])
            jh, jf = int(np.argmax(iou_h)), int(np.argmax(iou_c))
            iou_hyb, iou_full = float(iou_h[jh]), float(iou_c[jf])
            cand = np.concatenate([cand, hyb[jh:jh + 1]], 0)
            iou_c = np.concatenate([iou_c, iou_h[jh:jh + 1]])
            sel = len(cand) - 1
            if held and iou_full >= iou_hyb + RESCUE_FROZEN_ROT_MARGIN:
                sel = jf                             # a held pose may have been wrong since the hold began
        accepted = bool(iou_c[sel] > iou + RESCUE_MARGIN)
        if accepted:
            pose = cand[sel]
            self.set_pose(pose)
            print(f'frame {f}: rescue accepted, IoU {iou:.2f} -> {iou_c[sel]:.2f}' + (' (held frame)' if held else ''),
                  flush=True)
        else:
            self.est.pose_last = saved
        self.bad_run = 0
        return pose, accepted


def main(work: Path):
    foundationpose_batches(RENDER_BS, XYZ_CHUNK)
    scorer = ScorePredictor()
    refiner = HistoryPredictor(CKPT_TRACKER)
    glctx = dr.RasterizeCudaContext()
    t0 = time.time()
    f0, poses = Tracker(work, scorer, refiner, glctx).run()
    out = work / 'object' / 'track'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'poses.json').write_text(json.dumps(dict(sorted(poses.items())), indent=1))
    (out / 'run_meta.json').write_text(json.dumps(dict(f0=f0), indent=2))
    print(f'track: {len(poses)} frames in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
