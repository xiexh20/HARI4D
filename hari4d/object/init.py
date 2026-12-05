"""Object initialization: HOI-DETR contact, the hand depth anchor and the init frames, the canonical mesh (the clip's
object.obj, or SAM 3D Objects on the rest frame B when there is none), then the object's metric size,
its registration at the rest frame B, the IoU fallback, the start rule (only if needed) and the start pose.
Given a start pose (demo.py), the clip's object.obj is taken as the metric mesh and that pose as its start, checked
against the anchored depth, so only the contact and the depth anchor are computed.
Usage: python -m hari4d.object.init WORK [START_POSE_JSON] (writes WORK/object/)"""
import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # must be set before torch is imported
import numpy as np  # noqa: E402
import torch  # noqa: E402
import cv2  # noqa: E402
import trimesh  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from hari4d.object import contact, depth, frames, sam3d  # noqa: E402
from hari4d.object.contact import (NoGateFrame, clip_frames, image_hw, largest_overlap_frame, mask_areas,  # noqa: E402
                                   raw_contact_flags, read_mask)
from hari4d.object.depth import AnchoredDepth, raster_depth  # noqa: E402
from hari4d.object.track import cluster_keep_order, foundationpose_batches, load_mesh, load_rgb  # noqa: E402
# FoundationPose's modules, on sys.path once hari4d.object.track is imported
from Utils import depth2xyzmap, make_mesh_tensors, nvdiffrast_render, set_seed  # noqa: E402
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor  # noqa: E402
import learning.training.predict_pose_refine as fp_refine  # noqa: E402
import nvdiffrast.torch as dr  # noqa: E402

RENDER_BS, XYZ_CHUNK = 16, 32   # FoundationPose batch sizes for the init (the tracker uses 32, 16)
POLISH = 50                     # RGB-only refinement passes after the registration
GATE_TOP1, GATE_IOU = 0.65, 0.70   # IoU gate on the registration's hypotheses, see gate_pick
FALLBACK_IOU = 0.6              # below this IoU after the polish, the fallback re-initializes at the overlap frame
START_GATE_IOU = 0.70           # the start rule runs only when the kept IoU is not above this
SIZES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0)   # size grid of the start rule
CONTOUR_STEP = 2.0              # px between outline samples
CONTOUR_PERSON_PX = 7           # px: mask outline samples this close to the person are left out
VOTE_MIN_PX = 200               # with fewer voting pixels the start pose keeps the polish's own N
VOTE_PERSON_PX = 5              # px at 1440 px image width: pixels this close to the person do not vote
MAX_DEPTH_OFF = 0.1             # a given start pose must put the object within 10 % of the anchored depth


@contextmanager
def one_thread():
    """Run torch, OpenCV and BLAS on one thread: sums split over threads change the last bits of the results."""
    n_torch, n_cv = torch.get_num_threads(), cv2.getNumThreads()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    try:
        with threadpool_limits(1):
            yield
    finally:
        torch.set_num_threads(n_torch)
        cv2.setNumThreads(n_cv)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1))


def load_object_mask(path, hw):
    """Object mask at the image size hw as uint8 0/1 (FoundationPose's ob_mask)."""
    m = read_mask(path, hw)
    if m is None:
        raise FileNotFoundError(path)
    return m.astype(np.uint8)


# ---------------------------------------------------------------------------------------------------- metric size
def reject_outliers(P, z, mad_k=3.0, knn=16, sor_k=2.0, min_pts=50, subsample=20000):
    """MAD test on depth, then a statistical-outlier pass on the mean kNN distance (on a fixed-seed subsample). A pass
    that would leave fewer than min_pts points is skipped."""
    if len(P) < min_pts:
        return P
    med = np.median(z)
    mad = np.median(np.abs(z - med))
    if mad > 1e-9:
        keep = np.abs(z - med) <= mad_k * 1.4826 * mad
        if keep.sum() >= min_pts:
            P = P[keep]
    if len(P) < min_pts:
        return P
    idx = np.random.RandomState(0).choice(len(P), subsample, replace=False) if len(P) > subsample else np.arange(len(P))
    from sklearn.neighbors import NearestNeighbors
    d, _ = NearestNeighbors(n_neighbors=min(knn + 1, len(idx))).fit(P[idx]).kneighbors(P[idx])
    dm = d[:, 1:].mean(1)
    keep = dm <= dm.mean() + sor_k * dm.std()
    if keep.sum() >= min_pts:
        P = P[idx][keep]
    return P


def cloud_sphere(depth, mask, K):
    """Radius of the object's point cloud (its largest distance from the median point) and the number of points kept;
    the radius is None when fewer than 200 points remain."""
    m = mask & np.isfinite(depth) & (depth > 1e-6)
    if int(m.sum()) < 200:
        return None, int(m.sum())
    ys, xs = np.nonzero(m)
    z = depth[ys, xs].astype(np.float64)
    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    P = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z], 1)
    P = reject_outliers(P, P[:, 2])
    if len(P) < 200:
        return None, len(P)
    return float(np.linalg.norm(P - np.median(P, 0), axis=1).max()), len(P)


def canonical_mesh(work):
    """The object's canonical mesh: the clip's object.obj, else the one SAM 3D Objects made at the rest frame B."""
    given = work / 'clip' / 'object.obj'
    return given if given.is_file() else sam3d.mesh_path(work)


def metric_size(work, B, mesh_path, out_mesh):
    """Centre the canonical mesh (mesh_path) and scale it so that its radius around the median point equals the radius of the
    object's point cloud in the anchored depth at B. Writes out_mesh, whose 8-decimal OBJ the registration reads back;
    returns False, with the reason printed, when frame B has no usable cloud."""
    clip = work / 'clip'
    dz = float(json.loads((work / 'object' / 'depth_anchor.json').read_text())['dz_smooth'][str(B)])
    d = np.load(clip / 'moge3_depth' / f'{B:05d}.npy').astype(np.float64) - dz
    d[(d < 1e-3) | (d > 20.0) | ~np.isfinite(d)] = 0.0
    K = np.array(json.loads((clip / 'camera.json').read_text())['K'], float)
    m = read_mask(clip / 'object_mask' / f'{B:05d}.png')
    if m is None or m.shape != d.shape:
        print(f'metric size: no object mask at frame {B} at the depth resolution', flush=True)
        return False
    r_cloud, n = cloud_sphere(d, m, K)
    if r_cloud is None:
        print(f'metric size: the object cloud at frame {B} is too thin ({n} points)', flush=True)
        return False
    mesh = trimesh.load(str(mesh_path), force='mesh', process=False)
    Vc = np.asarray(mesh.vertices, float)
    Vc = Vc - Vc.mean(0)
    r_mesh = float(np.linalg.norm(Vc - np.median(Vc, 0), axis=1).max())
    if r_mesh <= 1e-9:
        raise SystemExit(f'{mesh_path}: degenerate mesh (radius {r_mesh})')
    s = r_cloud / r_mesh
    out = trimesh.Trimesh(Vc * s, mesh.faces, process=False)
    out.export(str(out_mesh))
    ext = np.sort(np.ptp(out.vertices, 0))[::-1] * 1000
    print(f'metric size at frame {B}: dz {dz:+.4f} m, cloud radius {r_cloud * 1000:.1f} mm, scale {s:.4f} -> '
          f'{ext[0]:.0f}/{ext[1]:.0f}/{ext[2]:.0f} mm', flush=True)
    return True


# ---------------------------------------------------------------------------------------------------- registration
@contextmanager
def rgb_only():
    """Zero the observed point map (xyz_mapBs) of the refiner's input, so that it refines from RGB only."""
    make_batch = fp_refine.make_crop_data_batch

    def zeroed(*args, **kwargs):
        pd = make_batch(*args, **kwargs)
        pd.xyz_mapBs[:] = 0
        return pd
    fp_refine.make_crop_data_batch = zeroed
    try:
        yield
    finally:
        fp_refine.make_crop_data_batch = make_batch


def silhouette_ious(poses, K, H, W, mesh_tensors, glctx, mask, batch):
    """IoU of the mesh's silhouette at each pose with the mask, rendering `batch` poses at a time."""
    ious = np.zeros(len(poses))
    for s in range(0, len(poses), batch):
        T = torch.as_tensor(poses[s:s + batch], device='cuda', dtype=torch.float)
        _, zr, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=T, glctx=glctx, mesh_tensors=mesh_tensors,
                                     use_light=False)
        r = zr.detach().cpu().numpy() > 0
        for k in range(len(r)):
            u = (r[k] | mask).sum()
            ious[s + k] = float((r[k] & mask).sum() / u) if u else 0.0
    return ious


def gate_pick(est, mesh_tensors, glctx, K, H, W, mask, tf_to_center):
    """The hypothesis the polish starts from: ScoreNet's top pose if its mask IoU reaches GATE_TOP1, else the first
    distinct hypothesis (by score) with IoU above GATE_IOU, else the best IoU. Returns (pose of the raw mesh, IoU)."""
    P = est.poses.data.cpu().numpy().astype(np.float64)
    cand = np.einsum('nij,jk->nik', P[cluster_keep_order(P)], tf_to_center)
    ious = silhouette_ious(cand, K, H, W, mesh_tensors, glctx, mask > 0, 32)
    if ious[0] >= GATE_TOP1:
        return cand[0], float(ious[0])
    ok = np.flatnonzero(ious > GATE_IOU)
    sel = int(ok[0]) if len(ok) else int(np.argmax(ious))
    return cand[sel], float(ious[sel])


def register(work, models, B, mesh_path):
    """FoundationPose registration at frame B on the anchored depth, from the hypothesis gate_pick chooses, then POLISH
    RGB-only refinement passes so that the pose settles into the silhouette. The record's N = z0 / z1 brings the object
    back to the depth map's distance (see start_pose). None when the object mask at B is too small."""
    scorer, refiner, glctx = models
    clip = work / 'clip'
    H, W = image_hw(clip)
    K = np.array(json.loads((clip / 'camera.json').read_text())['K'], np.float64)
    anchored = AnchoredDepth(work)
    mesh = load_mesh(mesh_path)
    set_seed(0)                                  # FoundationPose draws its mesh diameter sample from the global RNG
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                         refiner=refiner, glctx=glctx)
    mesh_tensors = make_mesh_tensors(mesh)
    mask = load_object_mask(clip / 'object_mask' / f'{B:05d}.png', (H, W))
    if mask.sum() < 50:
        print(f'registration: the object mask at frame {B} has {int(mask.sum())} px', flush=True)
        return None
    rgb, d = load_rgb(clip / 'rgb' / f'{B:05d}.jpg'), anchored(B)
    est.register(K=K, rgb=rgb, depth=d, ob_mask=mask, iteration=5)
    tfc = est.get_tf_to_centered_mesh().data.cpu().numpy().astype(np.float64)
    xyz = depth2xyzmap(d, K)
    pose_raw, iou_gate = gate_pick(est, mesh_tensors, glctx, K, H, W, mask, tfc)
    pose = pose_raw @ np.linalg.inv(tfc)        # pose of the centred mesh
    z0 = float(pose[2, 3])
    with rgb_only():
        for _ in range(POLISH):
            p = refiner.predict(mesh=est.mesh, mesh_tensors=est.mesh_tensors, rgb=rgb, depth=d, K=K,
                                ob_in_cams=pose.reshape(1, 4, 4), glctx=glctx, xyz_map=xyz,
                                mesh_diameter=est.diameter, iteration=1, get_vis=False)[0]
            pose = np.asarray(p.detach().cpu().numpy(), np.float64).reshape(4, 4)
    z1 = float(pose[2, 3])
    N = z0 / z1 if abs(z1) > 1e-9 else float('nan')
    iou = silhouette_ious(pose.reshape(1, 4, 4), K, H, W, est.mesh_tensors, glctx, mask > 0, 1)[0]
    print(f'registration at frame {B}: gate IoU {iou_gate:.3f}, IoU after the polish {iou:.3f}, '
          f'z {z0:.3f} -> {z1:.3f} m, N = {N:.4f}', flush=True)
    return dict(f0=B, pose_final=pose.tolist(), tf_to_center=tfc.tolist(), N=float(N), iou_after=float(iou))


# ---------------------------------------------------------------------------------------------------- IoU fallback
def overlap_frame(work):
    """Fallback frame B2: the frame with the largest object mask among those where a hand is in contact (raw flags) and
    its depth overlaps the object's. Returns dict(B, n_contact_frames, mask_px[, no_gate_frames])."""
    clip = work / 'clip'
    frame_ids = clip_frames(clip)
    try:
        sides, on = raw_contact_flags(work, frame_ids)
    except NoGateFrame as ex:
        print(f'fallback: {ex}', flush=True)
        return dict(B=None, n_contact_frames=0, mask_px=None, no_gate_frames=True)
    if not any(bool(on[s][i]) for s in sides for i in range(len(frame_ids))):
        return dict(B=None, n_contact_frames=0, mask_px=None)
    hw = image_hw(clip)
    return largest_overlap_frame(frame_ids, sides, on, lambda fl: mask_areas(clip, fl, hw),
                                 frames.overlap_tester(work, frame_ids))


def fallback(work, models, rec, reg):
    """IoU fallback: if pass 1's IoU after the polish is below FALLBACK_IOU, size the same canonical mesh and register
    it again at the overlap frame B2 (pass 2, in object/pass2/) and keep the pass with the higher IoU (ties: pass 1); a
    kept pass 2 moves pass 1's files to object/pass1/. Returns (the init-frames record in effect, the decision, the kept
    registration)."""
    obj = work / 'object'
    B1, iou1 = int(rec['B']), float(reg['iou_after'])
    decision = dict(threshold=FALLBACK_IOU, reason='iou_ok', flagged=False, pass1=dict(B=B1, iou_after=iou1),
                    pass2=None, B2=None, n_contact_frames=None, B2_mask_px=None, chosen_pass=1)
    if iou1 >= FALLBACK_IOU:
        return rec, decision, reg
    with one_thread():
        ov = overlap_frame(work)
    decision.update(B2=ov['B'], n_contact_frames=ov['n_contact_frames'], B2_mask_px=ov['mask_px'])
    if ov.get('no_gate_frames'):
        decision['contact'] = dict(no_gate_frames=True)
    if ov['n_contact_frames'] == 0:
        decision.update(reason='low_iou_no_contact_frame', flagged=True)
        return rec, decision, reg
    if ov['B'] is None:
        decision.update(reason='low_iou_no_overlap_frame', flagged=True)
        return rec, decision, reg
    if ov['B'] == B1:
        decision.update(reason='low_iou_same_frame')
        return rec, decision, reg
    B2 = int(ov['B'])
    decision.update(reason='low_iou_refit', pass2=dict(B=B2, iou_after=None))
    pass2_dir = obj / 'pass2'
    pass2_dir.mkdir(exist_ok=True)
    with one_thread():
        sized = metric_size(work, B2, canonical_mesh(work), pass2_dir / 'object_mesh_initial.obj')
    reg2 = None
    if not sized:
        decision['pass2']['error'] = 'the metric size has no usable object cloud at B2'
    else:
        write_json(pass2_dir / 'metric_size.json', dict(B=B2))
        reg2 = register(work, models, B2, pass2_dir / 'object_mesh_initial.obj')
        if reg2 is None:
            decision['pass2']['error'] = 'the registration has no usable object mask at B2'
        else:
            write_json(pass2_dir / 'registration.json', reg2)
            decision['pass2']['iou_after'] = float(reg2['iou_after'])
    if reg2 is None:
        decision.update(reason='low_iou_refit_failed', flagged=True)
    if reg2 is None or not reg2['iou_after'] > iou1:
        return rec, decision, reg
    decision['chosen_pass'] = 2
    (obj / 'pass1').mkdir(exist_ok=True)
    for name in ('object_mesh_initial.obj', 'metric_size.json', 'registration.json'):
        shutil.move(obj / name, obj / 'pass1' / name)
        shutil.move(pass2_dir / name, obj / name)
    pass2_dir.rmdir()
    return dict(A=B2, B=B2, case='start', source='iou_fallback'), decision, reg2


# ---------------------------------------------------------------------------------------------------- start rule
def outline_samples(binary, step=CONTOUR_STEP):
    """Points along the mask's outlines, every `step` px."""
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    pts = []
    for c in cs:
        c = c[:, 0, :].astype(np.float64)
        if len(c) < 3:
            continue
        cc = np.concatenate([c, c[:1]], 0)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cc, axis=0), axis=1))])
        if L[-1] < step:
            continue
        t = np.arange(0, L[-1], step)
        pts.append(np.stack([np.interp(t, L, cc[:, 0]), np.interp(t, L, cc[:, 1])], 1))
    return np.concatenate(pts, 0) if pts else np.zeros((0, 2))


def outline_distance(binary):
    """Distance of every pixel to the mask's outline."""
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    img = np.full(binary.shape, 255, np.uint8)
    cv2.drawContours(img, cs, -1, 0, 1)
    return cv2.distanceTransform(img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def values_at(img, p, x0=0, y0=0):
    """Values of img at the points p (n, 2) given as (x, y), shifted by -(x0, y0) and clamped to the image."""
    x = np.clip(np.round(p[:, 0] - x0).astype(int), 0, img.shape[1] - 1)
    y = np.clip(np.round(p[:, 1] - y0).astype(int), 0, img.shape[0] - 1)
    return img[y, x]


class Contour:
    """Contour distance of a silhouette to the object mask: the symmetric mean squared distance (px^2) between the two
    outlines sampled every CONTOUR_STEP px, leaving out silhouette samples under the person and mask samples within
    CONTOUR_PERSON_PX of it (there the mask's outline is the hand's)."""

    def __init__(self, mask, person):
        self.mask, self.person = np.asarray(mask, bool), np.asarray(person, bool)
        near = cv2.dilate(self.person.astype(np.uint8), np.ones((2 * CONTOUR_PERSON_PX + 1,) * 2, np.uint8)) > 0
        self.sm = outline_samples(self.mask)
        self.sm_free = self.sm[~values_at(near.astype(np.uint8), self.sm).astype(bool)]
        self.dt_m = outline_distance(self.mask)
        ys, xs = np.nonzero(self.mask)
        self.box = (ys.min(), ys.max(), xs.min(), xs.max())

    def __call__(self, r):
        """Distance of the silhouette r (inf when empty), computed on a crop that holds both outlines."""
        if not r.any():
            return np.inf
        ys, xs = np.nonzero(r)
        y0 = max(0, min(ys.min(), self.box[0]) - 8)
        y1 = min(r.shape[0], max(ys.max(), self.box[1]) + 9)
        x0 = max(0, min(xs.min(), self.box[2]) - 8)
        x1 = min(r.shape[1], max(xs.max(), self.box[3]) + 9)
        rc = r[y0:y1, x0:x1]
        sr = outline_samples(rc)
        if len(sr) == 0:
            return np.inf
        sr_full = sr + [x0, y0]
        d1 = values_at(self.dt_m, sr_full)
        dt_r = outline_distance(rc)
        d2 = values_at(dt_r, self.sm, x0, y0)
        vis = ~values_at(self.person.astype(np.uint8), sr_full).astype(bool)
        d1o = d1[vis] if vis.any() else d1
        d2o = values_at(dt_r, self.sm_free, x0, y0) if len(self.sm_free) else d2
        return 0.5 * (float((d1o ** 2).mean()) + float((d2o ** 2).mean()))


def start_rule(work, models, f0):
    """Size sweep at the start frame f0: register the mesh scaled by each m in SIZES on the anchored depth and score
    ScoreNet's top pose by its contour distance. Returns dict(index, m, pose_raw) of the lowest distance (compared in
    float32, ties to the first); pose_raw is the pose of the scaled, uncentred mesh."""
    scorer, refiner, glctx = models
    clip, obj = work / 'clip', work / 'object'
    H, W = image_hw(clip)
    K = np.array(json.loads((clip / 'camera.json').read_text())['K'], np.float64)
    mask = load_object_mask(clip / 'object_mask' / f'{f0:05d}.png', (H, W)) > 0
    person = read_mask(clip / 'human_mask' / f'{f0:05d}.png', (H, W))
    contour = Contour(mask, person if person is not None else np.zeros(mask.shape, bool))
    rgb, d = load_rgb(clip / 'rgb' / f'{f0:05d}.jpg'), AnchoredDepth(work)(f0)
    mesh0 = load_mesh(obj / 'object_mesh_initial.obj')
    V0 = np.asarray(mesh0.vertices, np.float64)
    scores, poses = [], []
    for m in SIZES:
        mesh = mesh0.copy()
        mesh.vertices = V0 * m
        set_seed(0)
        est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                             refiner=refiner, glctx=glctx)
        mt = make_mesh_tensors(mesh)
        est.register(K=K, rgb=rgb, depth=d, ob_mask=mask.astype(np.uint8), iteration=5)
        tfc = est.get_tf_to_centered_mesh().data.cpu().numpy().astype(np.float64)
        raw = np.einsum('nij,jk->nik', est.poses.data.cpu().numpy().astype(np.float64), tfc)
        # ScoreNet's top pose, rendered as the first image of a 16-pose batch
        T = torch.as_tensor(np.asarray(raw[0:16]), device='cuda', dtype=torch.float)
        _, zr, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=T, glctx=glctx, mesh_tensors=mt, use_light=False)
        sil = (zr.detach().cpu().numpy() > 0)[0].copy()
        del T, zr
        torch.cuda.empty_cache()
        c = contour(sil)
        scores.append(float(np.float32(c)))
        poses.append(raw[0].astype(np.float32).tolist())
        print(f'start rule at frame {f0}, size {m:.2f}: contour rms {np.sqrt(c):.3f} px', flush=True)
        del est, mt, sil
        torch.cuda.empty_cache()
    k = int(np.argmin(np.asarray(scores, np.float32)))
    print(f'start rule: size {SIZES[k]}', flush=True)
    return dict(index=k, m=float(SIZES[k]), pose_raw=poses[k])


# ---------------------------------------------------------------------------------------------------- start pose
def start_pose(work, reg, rec, pick=None):
    """Write the metric mesh and its start pose at f0. Mesh and pose are scaled by the median ratio of anchored to
    rendered depth at A (at f0 when A is None) over the object's pixels away from the person, or by the polish's N when
    fewer than VOTE_MIN_PX pixels vote. With a start-rule pick, its scaled mesh and pose are written instead."""
    clip, obj = work / 'clip', work / 'object'
    f0, N = int(reg['f0']), float(reg['N'])
    if pick is not None:
        # a fresh load: trimesh's OBJ export writes the vertex normals it has cached
        mesh = trimesh.load(obj / 'object_mesh_initial.obj', force='mesh', process=False)
        mesh.vertices = np.asarray(mesh.vertices, np.float64) * float(pick['m'])
        mesh.export(obj / 'object_mesh.obj')
        (obj / 'start_pose.json').write_text(json.dumps({f'{f0:05d}': pick['pose_raw']}))
        print(f'start pose: the start rule\'s size {pick["m"]} and its pose at frame {f0}', flush=True)
        return
    A = None if rec['A'] is None else int(rec['A'])
    K = np.array(json.loads((clip / 'camera.json').read_text())['K'], float)
    mesh = trimesh.load(str(obj / 'object_mesh_initial.obj'), force='mesh', process=False)
    pose = np.array(reg['pose_final'], float)
    tfc = np.array(reg['tf_to_center'], float)
    Vc = np.asarray(mesh.vertices, float) @ tfc[:3, :3].T + tfc[:3, 3]       # the centred mesh
    hw = cv2.imread(str(clip / 'rgb' / f'{f0:05d}.jpg')).shape[:2]
    # Scaling mesh and translation by s scales every rendered depth by s and moves no pixel, so the median of D / Zr
    # (Zr: the polished pose rendered at the depth map's resolution) puts the object on the depth map.
    f_vote = f0 if A is None else A
    N_vote, why = None, None
    try:
        D = AnchoredDepth(work)(f_vote)
    except (KeyError, FileNotFoundError) as ex:
        why = f'no anchored depth at frame {f_vote}: {ex}'
    if why is None:
        hd, wd = D.shape
        Kd = K.copy()
        Kd[0] *= wd / float(hw[1])
        Kd[1] *= hd / float(hw[0])
        Zr = raster_depth(Vc @ pose[:3, :3].T + pose[:3, 3], np.asarray(mesh.faces, np.int64), Kd, (hd, wd))
        votes, why = depth_votes(clip, f_vote, D, Zr)
        if why is None and len(votes) < VOTE_MIN_PX:
            why = f'only {len(votes)} voting pixels at frame {f_vote}'
        elif why is None:
            # without A this is np.percentile(50), which can differ from np.median in the last bit
            N_vote = float(np.median(votes)) if A is not None else float(np.percentile(votes, 50))
    N_used = N if why is not None else N_vote
    pose_n = pose.copy()
    pose_n[:3, 3] = pose[:3, 3] * N_used
    trimesh.Trimesh(Vc * N_used, mesh.faces, process=False).export(str(obj / 'object_mesh.obj'))
    (obj / 'start_pose.json').write_text(json.dumps({f'{f0:05d}': pose_n.tolist()}))
    print(f'start pose at frame {f0} (A {A}): N {N:.4f} -> {N_used:.4f}' + (f' (the polish\'s: {why})' if why else '')
          + f', z {pose[2, 3]:.3f} -> {pose_n[2, 3]:.3f} m', flush=True)


def depth_votes(clip, f, D, Zr):
    """Ratios D / Zr over the pixels inside the render and the object mask, away from the person and with a valid
    anchored depth. Returns (ratios, None), or (None, the reason) when a mask is missing."""
    obj = read_mask(clip / 'object_mask' / f'{f:05d}.png', D.shape)
    if obj is None:
        return None, f'no object mask at frame {f}'
    person = read_mask(clip / 'human_mask' / f'{f:05d}.png', D.shape)
    if person is None:
        return None, f'no person mask at frame {f}'
    r = max(1, int(round(VOTE_PERSON_PX * D.shape[1] / 1440.0)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    person = cv2.dilate(person.astype(np.uint8), disk) > 0
    sel = np.isfinite(Zr) & obj & ~person & (D > 0)
    return D[sel].astype(np.float64) / Zr[sel], None


# ---------------------------------------------------------------------------------------------------- given start
def given_start(work, pose_file):
    """The start of demo.py: the clip's object.obj as the metric mesh, with the given pose at its frame. Stops when they
    do not sit on the anchored depth, the one the tracker uses: the median ratio of anchored to rendered depth over the
    object's pixels (as in start_pose) must be within MAX_DEPTH_OFF of 1."""
    clip, obj = work / 'clip', work / 'object'
    mesh = trimesh.load(str(clip / 'object.obj'), force='mesh', process=False)
    if mesh.visual.kind is None:
        shutil.copyfile(clip / 'object.obj', obj / 'object_mesh.obj')
    else:   # colours or a texture would change what FoundationPose renders: keep the geometry, as the init does
        trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(str(obj / 'object_mesh.obj'))
    shutil.copyfile(pose_file, obj / 'start_pose.json')

    (frame, pose), = json.loads(Path(pose_file).read_text()).items()
    f0, pose = int(frame), np.asarray(pose, float)
    try:
        D = AnchoredDepth(work)(f0)
    except (KeyError, FileNotFoundError) as ex:
        print(f'start pose given at frame {f0}, not checked: no anchored depth ({ex})', flush=True)
        return
    H, W = image_hw(clip)
    Kd = np.array(json.loads((clip / 'camera.json').read_text())['K'], float)
    Kd[0] *= D.shape[1] / float(W)
    Kd[1] *= D.shape[0] / float(H)
    V = np.asarray(mesh.vertices, float) @ pose[:3, :3].T + pose[:3, 3]
    votes, why = depth_votes(clip, f0, D, raster_depth(V, np.asarray(mesh.faces, np.int64), Kd, D.shape))
    if why is None and len(votes) < VOTE_MIN_PX:
        why = f'only {len(votes)} voting pixels'
    if why is not None:
        print(f'start pose given at frame {f0}, not checked: {why}', flush=True)
        return
    ratio = float(np.median(votes))
    print(f'start pose given at frame {f0}: anchored / rendered depth {ratio:.3f} over {len(votes)} px', flush=True)
    if abs(ratio - 1) > MAX_DEPTH_OFF:
        raise SystemExit(f'object.obj and start_pose.json are off the anchored depth at frame {f0} '
                         f'(ratio {ratio:.3f}): give the mesh and start pose of HARI4D\'s own initialization '
                         '(see demo.py)')


# ---------------------------------------------------------------------------------------------------- the process
def main(work: Path, start_pose_file: Path = None):
    obj = work / 'object'
    obj.mkdir(parents=True, exist_ok=True)
    with one_thread():
        contact.associate(work)
        depth.anchor(work)
        if start_pose_file is not None:
            given_start(work, start_pose_file)
            return
        rec = frames.select(work)
        if not (work / 'clip' / 'object.obj').is_file():   # the paper's canonical mesh: SAM 3D Objects on the rest frame B
            sam3d.reconstruct(work, int(rec['B']))
        if not metric_size(work, int(rec['B']), canonical_mesh(work), obj / 'object_mesh_initial.obj'):
            raise SystemExit('metric size: no object cloud at the rest frame B')
    write_json(obj / 'metric_size.json', dict(B=int(rec['B'])))

    foundationpose_batches(RENDER_BS, XYZ_CHUNK)
    models = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    reg = register(work, models, int(rec['B']), obj / 'object_mesh_initial.obj')
    if reg is None:
        raise SystemExit('registration: no object mask at the rest frame B')
    write_json(obj / 'registration.json', reg)
    rec, decision, reg = fallback(work, models, rec, reg)
    write_json(obj / 'fallback.json', dict(record=rec, decision=decision))
    p2 = decision['pass2'] or {}
    print(f'fallback: {decision["reason"]}: pass 1 IoU {decision["pass1"]["iou_after"]:.3f} at frame '
          f'{decision["pass1"]["B"]}, pass 2 IoU {p2.get("iou_after")} at frame {p2.get("B")}; kept pass '
          f'{decision["chosen_pass"]}', flush=True)
    pick = None
    if not reg['iou_after'] > START_GATE_IOU:
        pick = start_rule(work, models, int(reg['f0']))
        write_json(obj / 'start_rule.json', dict(f0=int(reg['f0']), pick=pick))
    with one_thread():
        start_pose(work, reg, rec, pick)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
