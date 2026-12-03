"""ReachNet on one clip: refines the global orientation and body pose of the smoothed SMPL-X fit, given the object track
and the per-hand contact and hidden flags."""
import json
import pickle
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh
from scipy.spatial.transform import Rotation

from hari4d import config
from hari4d.human.smoothing import smooth_poses
from hari4d.human.visibility import visible_frames
from hari4d.human.writein import keep_frames
from hari4d.models.reachnet import HAND_JOINTS, PARENTS, ReachNet, rot6d_to_R
from hari4d.object.contact import flags as contact_flags
from hari4d.object.fill import smplx_forward

SMPLX_KEYS = ('global_orient', 'body_pose', 'transl', 'betas', 'expression', 'left_hand_pose', 'right_hand_pose')
SIDES = ('R', 'L')                     # hand order of the network
HAND = {'R': 'right', 'L': 'left'}
WRIST = {'R': 21, 'L': 20}             # SMPL-X joint index
N_OBJECT_POINTS = 4096


def run(work: Path) -> dict:
    """Write WORK/human/reachnet.npz: frames, the 7 SMPL-X parameters (float32; global_orient and body_pose from
    ReachNet, the rest from the smoothed fit) and, per side, the wrist's global rotation R_wr_<side> and the HOI-DETR
    contact flag con_<side> given to the network. Run with torch and BLAS at their default thread counts."""
    work = Path(work)
    smoothed = work / 'human' / 'smoothed'
    keep = keep_frames(work)
    frames = np.asarray(keep, np.int64)
    N = len(keep)
    params = dict(np.load(smoothed / 'smplx_params.npz'))
    row = {int(f): i for i, f in enumerate(np.asarray(params['frames']).astype(np.int64))}
    rows = np.asarray([row[f] for f in keep], np.int64)
    fit = {k: np.asarray(params[k])[rows].astype(np.float32) for k in SMPLX_KEYS}

    dev = torch.device('cuda')
    ckpt = torch.load(config.CKPT_REACHNET, map_location='cpu', weights_only=True)
    model = ReachNet(config.SMPLX_NEUTRAL, config.MANO_SMPLX_VERTEX_IDS, **ckpt['config']).to(dev)
    model.load_state_dict(ckpt['model'])
    model.eval()
    # same precision as in training: no TF32 in matmuls, TF32 in cuDNN (the GRUs)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    inp = body_inputs(fit, model)
    inp.update(object_inputs(work, keep))
    con = contact(work, frames)
    hidden = hidden_flags(work, frames)
    inp['hand_flags'] = np.stack([np.stack([con[s], hidden[s]], -1) for s in SIDES], 1)   # (N, 2, 2): side x [con, hid]
    joints = np.load(smoothed / 'body_joints.npz')
    joints_row = {int(f): i for i, f in enumerate(joints['frame'].astype(int)) if joints['valid'][i]}
    rel_px = np.array([joints['reproj_med_px'][joints_row[f]] for f in keep], np.float32)
    batch = {k: torch.as_tensor(np.ascontiguousarray(v), device=dev, dtype=torch.float32)[None] for k, v in inp.items()}
    batch['rel_px'] = torch.as_tensor(rel_px, device=dev)[None]
    with torch.no_grad():
        q0, r6 = model(batch)
    q0, r6 = q0[0].double().cpu().numpy(), r6[0].double().cpu().numpy()
    if not (np.isfinite(q0).all() and np.isfinite(r6).all()):
        raise RuntimeError('ReachNet: the output is not finite')

    body = dict(fit, global_orient=rotvec(decode(q0)).astype(np.float32),
                body_pose=rotvec(decode(r6)).reshape(N, 63).astype(np.float32))
    G = body_globals(body)
    out = dict(frames=frames, **body)
    for s in SIDES:
        out[f'R_wr_{s}'] = G[:, WRIST[s]].copy()
        out[f'con_{s}'] = con[s]
    np.savez(work / 'human' / 'reachnet.npz', **out)
    print(f'ReachNet: {N} frames', flush=True)
    return out


# ------------------------------------------------------------------------------------------------ inputs
def rotmat(aa):
    """(..., 3) rotation vectors -> (..., 3, 3) float64."""
    aa = np.asarray(aa, np.float64)
    return Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(aa.shape[:-1] + (3, 3))


def rotvec(R):
    R = np.asarray(R, np.float64)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def rot6(R):
    """(..., 3, 3) -> 6D, the first two columns."""
    return np.concatenate([R[..., 0], R[..., 1]], -1)


def decode(x6):
    """6D (float64) -> rotation matrices, with the network's Gram-Schmidt."""
    return rot6d_to_R(torch.as_tensor(np.asarray(x6, np.float64))).numpy()


def rest_shapes(fit):
    """Rest-pose joints (N, 55, 3) and vertices (N, 10475, 3) of the neutral SMPL-X at each frame's betas and
    expression, in float64."""
    z = np.load(config.SMPLX_NEUTRAL, allow_pickle=True)
    v_template = np.asarray(z['v_template'], np.float64)
    J_regressor = np.asarray(z['J_regressor'], np.float64)
    shapedirs = np.asarray(z['shapedirs'], np.float64)
    # 10 shape and 10 expression directions, rounded through float32 as in training
    dirs = np.concatenate([shapedirs[:, :, :10], shapedirs[:, :, 300:310]], -1).astype(np.float32).astype(np.float64)
    N = len(fit['betas'])
    J, V = np.empty((N, 55, 3)), np.empty((N, 10475, 3))
    for t in range(N):
        coef = np.concatenate([np.asarray(fit['betas'][t], np.float64).reshape(10),
                               np.asarray(fit['expression'][t], np.float64).reshape(10)])
        v = v_template + np.einsum('vkl,l->vk', dirs, coef)
        J[t], V[t] = J_regressor @ v, v
    return J, V


def body_inputs(fit, model):
    """ReachNet's body inputs: the fit's rotations in 6D and its pelvis, the rest joints, the rest offsets of the body
    sample and patch points from their joints, and the rest hands."""
    N = len(fit['betas'])
    body_model = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False, flat_hand_mean=True)
    _, J_posed = smplx_forward(body_model, fit)
    J, V = rest_shapes(fit)
    with open(config.MANO_SMPLX_VERTEX_IDS, 'rb') as f:
        hand_ids = pickle.load(f)
    idx = lambda name: getattr(model, name).cpu().numpy()                     # noqa: E731
    return dict(
        p0=np.asarray(J_posed, np.float64)[:, 0],
        q0=rot6(rotmat(fit['global_orient'])),
        r6=rot6(rotmat(np.asarray(fit['body_pose'], np.float64).reshape(N, 21, 3))),
        fing=np.stack([rot6(rotmat(np.asarray(fit[f'{HAND[s]}_hand_pose'], np.float64).reshape(N, 15, 3)))
                       for s in SIDES], 1),
        jrest=J[:, :22],
        smp_u=V[:, idx('sample_vertices')] - J[:, idx('sample_joints')],
        smp_u_patch=V[:, idx('patch_vertices')] - J[:, idx('patch_joints')],
        hand_J0=np.stack([J[:, list(HAND_JOINTS[HAND[s]])] for s in SIDES], 1),
        hand_V0=np.stack([V[:, np.asarray(hand_ids[f'{HAND[s]}_hand'], np.int64)] for s in SIDES], 1))


def sample_points(mesh, n, seed=0):
    """Farthest-point samples of the mesh vertices (from 20000 random vertices on large meshes) and their normals."""
    V = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    rng = np.random.RandomState(seed)
    if len(V) > 20000:
        k = rng.choice(len(V), 20000, replace=False)
        V, normals = V[k], normals[k]
    idx = np.zeros(n, np.int64)
    idx[0] = rng.randint(len(V))
    d = np.linalg.norm(V - V[idx[0]], axis=1)
    for k in range(1, n):
        idx[k] = int(d.argmax())
        d = np.minimum(d, np.linalg.norm(V - V[idx[k]], axis=1))
    return V[idx].astype(np.float32), normals[idx].astype(np.float32)


def object_inputs(work, keep):
    """Object points and normals in the camera frame on the frames `keep`, posed by the smoothed object track."""
    track = {int(k): np.array(v)
             for k, v in json.loads((work / 'human' / 'filled_track' / 'poses.json').read_text()).items()}
    R = np.stack([track[f][:3, :3] for f in keep]).astype(np.float64)
    T = np.stack([track[f][:3, 3] for f in keep]).astype(np.float64)
    R, T = smooth_poses(R, T, config.OBJECT_SMOOTH_SIGMA_FRAMES)
    mesh = trimesh.load(str(work / 'object' / 'object_mesh.obj'), force='mesh', process=False)
    # rebuild the mesh so its vertex normals come from the faces, not from the normals stored in the OBJ
    mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=False)
    pts, nrm = sample_points(mesh, N_OBJECT_POINTS)
    return dict(obj_P=np.einsum('nk,tjk->tnj', pts.astype(np.float64), R) + T[:, None],
                obj_N=np.einsum('nk,tjk->tnj', nrm.astype(np.float64), R))


def contact(work, frames):
    """HOI-DETR contact flag per hand on `frames`, from the smoothed body joints projected with body_sam3d.npz's
    camera."""
    smoothed = work / 'human' / 'smoothed'
    joints = dict(np.load(smoothed / 'body_joints.npz'))
    joints['K_pred'] = np.load(smoothed / 'body_sam3d.npz')['K_pred']
    assoc = json.loads((work / 'object' / 'hoidetr_assoc.json').read_text())
    on = contact_flags(assoc, joints, frames)[0]
    return {s: np.asarray(on[s], np.float32) for s in SIDES}


def hidden_flags(work, frames):
    """Per hand, 1 on the frames where it is hidden. The flag is computed over all valid body frames, so that short
    visible runs are judged on the whole clip, and then read on `frames`."""
    joints = np.load(work / 'human' / 'smoothed' / 'body_joints.npz')
    valid = np.array(sorted(int(f) for f, ok in zip(np.asarray(joints['frame'], int), joints['valid']) if ok), np.int64)
    pos = {int(f): i for i, f in enumerate(valid)}
    return {s: (~np.asarray(visible_frames(work, s, list(valid)), bool))[[pos[int(f)] for f in frames]].astype(np.float32)
            for s in SIDES}


def body_globals(body):
    """Global rotations (N, 22, 3, 3) of the 22 body joints, float64."""
    G = [rotmat(body['global_orient'])]
    bp = np.asarray(body['body_pose'], np.float64)
    for j in range(1, 22):
        G.append(np.einsum('nij,njk->nik', G[PARENTS[j]], rotmat(bp[:, 3 * (j - 1):3 * j])))
    return np.stack(G, 1)
