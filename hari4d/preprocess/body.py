"""SAM 3D Body on every frame: one forward pass, given the person box (mask and HOI-DETR hands) and the camera K.

python -m hari4d.preprocess.body WORK  ->  WORK/clip/*_sam3d.npz, hand_validity.npz, mhr_params/
"""
import contextlib
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # fits beside other jobs on a shared GPU
import cv2  # before torch: library load order
import numpy as np
import torch
from scipy.spatial import cKDTree

from hari4d import config

os.environ['MOMENTUM_ENABLED'] = '0'  # use SAM 3D Body's own MHR head even if the `mhr` package is importable
sys.path.insert(0, str(config.SAM3D_BODY_REPO))
from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

# The MHR outputs the SMPL-X fit reads, saved per frame in mhr_params/.
MHR_KEYS = ('mhr_model_params', 'shape_params', 'expr_params', 'pred_vertices', 'pred_cam_t')

# Indices into the 70 MHR keypoints. RIGHT_HAND is in MANO order: the wrist, then each finger from base to tip.
RIGHT_HAND = [41] + [21 + 4 * f + k for f in range(5) for k in (3, 2, 1, 0)]
WRIST = 41
ARM = [6, 8, 41]                     # right shoulder, elbow and wrist
REPROJ_CHECK = [41, 24, 25, 26, 23]  # right wrist and four hand joints, to pick the body-joint source
HAND_RADIUS = 0.03                   # m: the hand mesh is the vertices this close to a right-hand joint
MIN_Z = 0.05                         # m: a joint closer to the camera than this makes the frame invalid

# Person box: the box of the mask's 8-connected pieces of at least MIN_PIECE_PX pixels (else the largest piece), grown
# to the HOI-DETR hand boxes that stick out of it (a held object can cut the fingers off the arm in the mask) and padded
# by PAD of its size. No box when fewer than MIN_MASK_PX pixels are kept.
MIN_PIECE_PX, PAD, MIN_MASK_PX = 100, 0.06, 50
HAND_MIN_SCORE, HAND_MIN_SIDE, HAND_MIN_INSIDE = 0.3, 60.0, 0.5


def load_hands(path):
    """HOI-DETR hand detections per frame: {frame: [{'box': [x0, y0, x1, y1], 'score': s}, ...]}."""
    rows = json.loads(Path(path).read_text())['frames']
    return {int(r['frame']): list(r.get('hands', [])) for r in rows}


def mask_records(mask):
    """[x0, y0, x1, y1, n_pixels] (inclusive bounds) of all mask pixels and of the pieces kept for the person box;
    (None, None) for an empty mask."""
    n_all = int(np.count_nonzero(mask))
    if n_all == 0:
        return None, None
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask).view(np.uint8), connectivity=8)
    stats = stats[1:].astype(np.int64)
    area = stats[:, cv2.CC_STAT_AREA]
    left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right, bottom = left + stats[:, cv2.CC_STAT_WIDTH] - 1, top + stats[:, cv2.CC_STAT_HEIGHT] - 1
    allpx = [int(left.min()), int(top.min()), int(right.max()), int(bottom.max()), n_all]
    keep = np.nonzero(area >= MIN_PIECE_PX)[0]
    if keep.size == 0:
        keep = np.array([int(np.argmax(area))])
    rec = [int(left[keep].min()), int(top[keep].min()), int(right[keep].max()), int(bottom[keep].max()),
           int(area[keep].sum())]
    return allpx, rec


def padded(rec, H, W):
    if rec is None or rec[4] < MIN_MASK_PX:
        return None
    x0, y0, x1, y1 = (float(v) for v in rec[:4])
    dx, dy = (x1 - x0) * PAD, (y1 - y0) * PAD
    return [max(0.0, x0 - dx), max(0.0, y0 - dy), min(W - 1.0, x1 + dx), min(H - 1.0, y1 + dy)]


def inside_frac(h, b):
    """Fraction of box h's area inside box b (0 if b is None)."""
    a = max(0.0, h[2] - h[0]) * max(0.0, h[3] - h[1])
    if a <= 0 or b is None:
        return 0.0
    ix = max(0.0, min(h[2], b[2]) - max(h[0], b[0])) * max(0.0, min(h[3], b[3]) - max(h[1], b[1]))
    return ix / a


def widen_with_hands(rec, allpx, hands, H, W):
    """Grow rec to the hand boxes that are confident, at least HAND_MIN_SIDE px on each side, at least HAND_MIN_INSIDE
    inside the padded box of all mask pixels and not inside the padded box of rec."""
    padded_all, padded_rec = padded(allpx, H, W), padded(rec, H, W)
    keep = [h for h in hands if h.get('score', 0.0) >= HAND_MIN_SCORE
            and min(h['box'][2] - h['box'][0], h['box'][3] - h['box'][1]) >= HAND_MIN_SIDE
            and inside_frac(h['box'], padded_all) >= HAND_MIN_INSIDE
            and rec is not None and rec[4] >= MIN_MASK_PX and inside_frac(h['box'], padded_rec) < 1.0]
    if not keep or rec is None or rec[4] <= 0:
        return rec
    return [min([rec[0]] + [max(0, math.floor(h['box'][0])) for h in keep]),
            min([rec[1]] + [max(0, math.floor(h['box'][1])) for h in keep]),
            max([rec[2]] + [min(W - 1, math.ceil(h['box'][2])) for h in keep]),
            max([rec[3]] + [min(H - 1, math.ceil(h['box'][3])) for h in keep]), rec[4]]


def person_box(mask_path, frame, hands_by_frame):
    """The person box of one frame as a (1, 4) float32 xyxy array, or None. A frame without a HOI-DETR row uses the
    hands of the frames before and after it."""
    gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    mask = gray > 127
    H, W = mask.shape[:2]
    allpx, rec = mask_records(mask)
    if frame in hands_by_frame:
        hands = hands_by_frame[frame]
    else:
        hands = hands_by_frame.get(frame - 1, []) + hands_by_frame.get(frame + 1, [])
    rec = widen_with_hands(rec, allpx, hands, H, W)
    if rec is None or rec[4] < MIN_MASK_PX:
        return None
    x0, y0, x1, y1 = (np.int64(v) for v in rec[:4])
    dx, dy = (x1 - x0) * PAD, (y1 - y0) * PAD
    return np.array([[max(0, x0 - dx), max(0, y0 - dy), min(W - 1, x1 + dx), min(H - 1, y1 + dy)]], np.float32)


def project(K, X):
    p = (K @ X.T).T
    return p[:, :2] / p[:, 2:3]


def reproj_error(K, J, kp2d):
    """Median pixel distance between the projected joints J and the 2D keypoints."""
    return float(np.median(np.linalg.norm(project(K, J) - kp2d, axis=1)))


class HandsBody:
    """Collects body_sam3d.npz (the MHR mesh and joints in the camera frame) and hands_sam3d.npz (the right hand's
    vertices, 21 joints, wrist pose and 2D wrist). The joint source (joint_coords or kp3d) is picked on the first usable
    frame by the reprojection error of the right hand."""

    def __init__(self, N, K, faces):
        self.N, self.K, self.faces = N, K, faces
        self.joint_src = self.hand_idx = self.hand_faces = self.hand_verts = self.body_verts = self.body_joints = None
        self.hand_joints = np.zeros((N, 21, 3), np.float32)
        self.T_hand = np.tile(np.eye(4), (N, 1, 1))
        self.wrist2d = np.zeros((N, 2), np.float32)
        self.reproj = np.full(N, np.nan, np.float32)
        self.valid = np.zeros(N, bool)

    def add(self, i, person):
        K = self.K
        cam_t = np.asarray(person['pred_cam_t'], np.float64).reshape(3)
        joint_coords = np.asarray(person['pred_joint_coords'], np.float64)
        kp3d = np.asarray(person['pred_keypoints_3d'], np.float64)
        kp2d = np.asarray(person['pred_keypoints_2d'], np.float64)
        if self.joint_src is None:
            errs = {name: reproj_error(K, J, kp2d[RIGHT_HAND])
                    for name, J in [('joint_coords', joint_coords[RIGHT_HAND] + cam_t),
                                    ('kp3d', kp3d[RIGHT_HAND] + cam_t)]
                    if (J[:, 2] > MIN_Z).all()}
            if not errs:
                return
            self.joint_src = min(errs, key=errs.get)
            print(f'hands: joint source {self.joint_src} {errs}', flush=True)
        Jfull = (joint_coords if self.joint_src == 'joint_coords' else kp3d) + cam_t
        J = Jfull[RIGHT_HAND]
        if not np.isfinite(J).all() or (J[:, 2] <= MIN_Z).any():
            return
        self.reproj[i] = reproj_error(K, J, kp2d[RIGHT_HAND])
        V = np.asarray(person['pred_vertices'], np.float64) + cam_t
        if self.hand_idx is None:
            self.hand_idx = np.where(cKDTree(J).query(V, k=1)[0] < HAND_RADIUS)[0]
            remap = -np.ones(len(V), np.int64)
            remap[self.hand_idx] = np.arange(len(self.hand_idx))
            self.hand_faces = remap[self.faces[np.isin(self.faces, self.hand_idx).all(axis=1)]].astype(np.int32)
            self.hand_verts = np.zeros((self.N, len(self.hand_idx), 3), np.float16)
            self.body_verts = np.zeros((self.N, len(V), 3), np.float16)
            self.body_joints = np.zeros((self.N, len(Jfull), 3), np.float32)
            print(f'hands: {len(self.hand_idx)} vertices, {len(self.hand_faces)} faces', flush=True)
        self.body_verts[i] = V.astype(np.float16)
        self.body_joints[i] = Jfull.astype(np.float32)
        self.hand_verts[i] = V[self.hand_idx].astype(np.float16)
        self.hand_joints[i] = J.astype(np.float32)
        self.T_hand[i, :3, :3] = np.asarray(person['pred_global_rots'], np.float64)[WRIST]
        self.T_hand[i, :3, 3] = J[0]
        self.wrist2d[i] = project(K, J[:1])[0].astype(np.float32)
        self.valid[i] = True

    def save(self, clip, frames):
        if self.hand_verts is None:
            raise SystemExit('no valid SAM 3D Body frame')
        np.savez_compressed(clip / 'hands_sam3d.npz', frame=np.array(frames), valid=self.valid,
                            verts_cam=self.hand_verts, joints_cam=self.hand_joints, T_hand=self.T_hand,
                            wrist2d=self.wrist2d, reproj_med_px=self.reproj, K=self.K, hand_faces=self.hand_faces,
                            hand_vert_idx=self.hand_idx.astype(np.int64))
        np.savez_compressed(clip / 'body_sam3d.npz', frame=np.array(frames), valid=self.valid,
                            verts_cam=self.body_verts, joints_cam=self.body_joints, faces=self.faces.astype(np.int32),
                            K=self.K)


class BodyJoints:
    """Collects body_joints_sam3d.npz: the body joints, the right arm's global rotations and the reprojection error. The
    joint source is picked on the first usable frame by the reprojection error of REPROJ_CHECK."""

    def __init__(self, N, K):
        self.N, self.K = N, K
        self.joint_src = self.joints = None
        self.arm_grots = np.tile(np.eye(3), (N, 3, 1, 1)).astype(np.float32)
        self.reproj = np.full(N, np.nan, np.float32)
        self.valid = np.zeros(N, bool)

    def add(self, i, person, frame):
        K = self.K
        cam_t = np.asarray(person['pred_cam_t'], np.float64).reshape(3)
        joint_coords = np.asarray(person['pred_joint_coords'], np.float64)
        kp3d = np.asarray(person['pred_keypoints_3d'], np.float64)
        kp2d = np.asarray(person['pred_keypoints_2d'], np.float64)
        if self.joint_src is None:
            errs = {name: reproj_error(K, J, kp2d[REPROJ_CHECK])
                    for name, J in [('joint_coords', joint_coords[REPROJ_CHECK] + cam_t),
                                    ('kp3d', kp3d[REPROJ_CHECK] + cam_t)]
                    if (J[:, 2] > MIN_Z).all()}
            if not errs:
                return
            self.joint_src = min(errs, key=errs.get)
            print(f'body joints: joint source {self.joint_src} {errs} on frame {frame}', flush=True)
        J = (joint_coords if self.joint_src == 'joint_coords' else kp3d) + cam_t
        if not np.isfinite(J).all() or (J[:, 2] <= MIN_Z).any():
            return
        if self.joints is None:
            self.joints = np.zeros((self.N, len(J), 3), np.float32)
        self.joints[i] = J.astype(np.float32)
        self.arm_grots[i] = np.asarray(person['pred_global_rots'], np.float64)[ARM].astype(np.float32)
        self.reproj[i] = reproj_error(K, J[REPROJ_CHECK], kp2d[REPROJ_CHECK])
        self.valid[i] = True

    def save(self, clip, frames):
        if self.joints is None:
            raise SystemExit('no valid SAM 3D Body frame (body joints)')
        np.savez_compressed(clip / 'body_joints_sam3d.npz', frame=np.array(frames), valid=self.valid,
                            joints_cam=self.joints, arm_grots=self.arm_grots, reproj_med_px=self.reproj,
                            K_pred=self.K, arm_ids=ARM)


def load_model():
    from huggingface_hub import snapshot_download
    with contextlib.redirect_stdout(io.StringIO()):
        snap = Path(snapshot_download(repo_id=config.SAM3D_BODY[0], revision=config.SAM3D_BODY[1],
                                      local_files_only=True))
        model, cfg = load_sam_3d_body(checkpoint_path=str(snap / 'model.ckpt'),
                                      mhr_path=str(snap / 'assets' / 'mhr_model.pt'))
        return SAM3DBodyEstimator(model, cfg)


def forward(est, image, box, K):
    """SAM 3D Body on one frame: its people, or None if it fails. Retries while the shared GPU is out of memory."""
    for attempt in range(61):
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # it prints on every call
                return est.process_one_image(str(image), bboxes=box, cam_int=K, inference_type='full')
        except Exception as e:
            if 'out of memory' not in str(e).lower() or attempt == 60:
                print(f'{image.name}: {e}', flush=True)
                return None
            torch.cuda.empty_cache()
            time.sleep(5)


def main(work: Path):
    clip = work / 'clip'
    frames = sorted(int(p.stem) for p in (clip / 'rgb').glob('*.jpg'))
    K = np.array(json.loads((clip / 'camera.json').read_text())['K'], np.float64)
    K_t = torch.tensor(K, dtype=torch.float32)[None]
    hands = load_hands(clip / 'hoidetr.json')
    est = load_model()
    N = len(frames)
    hands_body = HandsBody(N, K, est.faces.astype(np.int64))
    body_joints = BodyJoints(N, K)
    params_dir = clip / 'mhr_params'
    shutil.rmtree(params_dir, ignore_errors=True)
    params_dir.mkdir()
    valid_frames, valid_lr = [], []
    for i, fr in enumerate(frames):
        box = person_box(clip / 'human_mask' / f'{fr:05d}.png', fr, hands)
        if box is None:
            continue
        people = forward(est, clip / 'rgb' / f'{fr:05d}.jpg', box, K_t)
        if not people:
            continue
        person = people[0]
        valid_frames.append(fr)
        valid_lr.append(est.model.last_hand_valid_mask[0].numpy())  # set by patches/sam3d_body_hand_validity.patch
        np.savez_compressed(params_dir / f'{fr:05d}.npz', **{k: np.asarray(person[k]) for k in MHR_KEYS})
        hands_body.add(i, person)
        body_joints.add(i, person, fr)
    hands_body.save(clip, frames)
    body_joints.save(clip, frames)
    hand_valid = np.array(valid_lr, bool).reshape(-1, 2)
    np.savez_compressed(clip / 'hand_validity.npz', frames=np.array(valid_frames, np.int64), valid_lr=hand_valid)
    print(f'{hands_body.valid.sum()}/{N} frames valid; hand decoder rejected L {100 * (~hand_valid[:, 0]).mean():.1f}% '
          f'R {100 * (~hand_valid[:, 1]).mean():.1f}% of {len(hand_valid)} frames', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
