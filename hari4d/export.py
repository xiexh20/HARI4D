"""Write OUT_DIR/results/ (smplx.npz, object.npz, object_mesh.obj, camera.json), in the camera frame of the video.

The object poses are the occlusion-filled track smoothed over time, i.e. the poses the human was fitted to.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh

from hari4d import config
from hari4d.human.smoothing import smooth_poses

SMPLX_PARAMS = ('global_orient', 'body_pose', 'transl', 'betas', 'expression', 'left_hand_pose', 'right_hand_pose')


def smplx_forward(params: dict, batch: int = 128):
    """Neutral SMPL-X on the CPU: vertices, the first 55 joints (body, hands, face) and faces."""
    model = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False, flat_hand_mean=True)
    n = len(params['global_orient'])
    verts, joints = [], []
    with torch.no_grad():
        for lo in range(0, n, batch):
            p = {k: torch.as_tensor(np.ascontiguousarray(v[lo:lo + batch]), dtype=torch.float32)
                 for k, v in params.items()}
            zero = torch.zeros(len(p['global_orient']), 3)
            out = model(**p, jaw_pose=zero, leye_pose=zero, reye_pose=zero)
            verts.append(out.vertices.numpy())
            joints.append(out.joints.numpy()[:, :55])
    return np.concatenate(verts), np.concatenate(joints), np.asarray(model.faces, np.int32)


def export(work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    body = np.load(work / 'human' / 'body_final.npz')
    frames = body['frames'].astype(int)
    params = {k: body[k] for k in SMPLX_PARAMS}
    verts, joints, faces = smplx_forward(params)
    np.savez_compressed(out / 'smplx.npz', frames=frames, **params, vertices=verts, joints=joints, faces=faces,
                        model=np.array('SMPLX_NEUTRAL, gender neutral, use_pca False, flat_hand_mean True, '
                                       'jaw / eyes zero'))

    track = json.loads((work / 'human' / 'filled_track' / 'poses.json').read_text())
    track = {int(f): np.array(T) for f, T in track.items()}
    keep = [int(f) for f in frames if int(f) in track]
    R = np.stack([track[f][:3, :3] for f in keep]).astype(np.float64)
    t = np.stack([track[f][:3, 3] for f in keep]).astype(np.float64)
    R, t = smooth_poses(R, t, config.OBJECT_SMOOTH_SIGMA_FRAMES)
    mesh_file = work / 'object' / 'object_mesh.obj'
    mesh = trimesh.load(mesh_file, force='mesh', process=False)
    v = np.asarray(mesh.vertices, np.float64)
    np.savez_compressed(out / 'object.npz', frames=np.array(keep), R=R.astype(np.float32), t=t.astype(np.float32),
                        vertices=(v[None] @ R.transpose(0, 2, 1) + t[:, None]).astype(np.float32),
                        faces=np.asarray(mesh.faces, np.int32))
    shutil.copyfile(mesh_file, out / 'object_mesh.obj')

    cam = json.loads((work / 'clip' / 'camera.json').read_text())
    (out / 'camera.json').write_text(
        json.dumps(dict(K=cam['K'], height=cam['hw'][0], width=cam['hw'][1]), indent=1) + '\n')
    print(f'[export] {len(frames)} frames -> {out}', flush=True)
