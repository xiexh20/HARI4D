#!/usr/bin/env python
"""Run HARI4D's object tracking, ReachNet and TouchNet on a prepared clip.

    python demo.py --input DEMO_CLIP --out OUT_DIR [--gpu N]

DEMO_CLIP holds the preprocessing outputs and the object's start, so no depth, detection or body model runs and the
object's size estimation and registration are skipped:
    rgb/                                 frames 00000.jpg, 00001.jpg, ... without gaps
    human_mask/, object_mask/            masks 00000.png, ... (white = person / object)
    moge3_depth/, camera.json            MoGe-3 depth of every frame (.npy) and the camera
    hoidetr.json                         HOI-DETR boxes
    body_sam3d.npz, hands_sam3d.npz, hand_validity.npz, body_joints_sam3d.npz, smplx_params.npz
                                         SAM 3D Body and its SMPL-X fit
    object.obj, start_pose.json          the object mesh at its metric size and {"<frame>": its 4 x 4 pose in the camera
                                         frame}, where tracking starts
All but the last line are OUT_DIR/work/clip/ of a run_hari4d.py run (its object.obj there is the input mesh, at any
scale). object.obj and start_pose.json are OUT_DIR/work/object/object_mesh.obj and start_pose.json of that run: they
sit on the depth the tracker uses, MoGe-3 depth shifted to SAM 3D Body's hands, not on moge3_depth itself, and the run
stops when a given pose does not.
Results in OUT_DIR/results/, as with run_hari4d.py; at the end they are rendered into videos in OUT_DIR/render/
(render.py), side by side with the input in OUT_DIR/render/side_by_side.mp4.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

import hari4d.human
import hari4d.object
import hari4d.render
from hari4d import config, export

INPUTS = ('rgb', 'human_mask', 'object_mask', 'moge3_depth', 'camera.json', 'hoidetr.json', 'body_sam3d.npz',
          'hands_sam3d.npz', 'hand_validity.npz', 'body_joints_sam3d.npz', 'smplx_params.npz', 'object.obj',
          'start_pose.json')
ASSETS = (config.CKPT_TRACKER, config.CKPT_REACHNET, config.CKPT_TOUCHNET, config.CKPT_FP_REFINER,
          config.CKPT_FP_SCORER, config.FINGER_PROTOTYPE, config.SMPLX_NEUTRAL, config.MANO_SMPLX_VERTEX_IDS)


def check_clip(clip: Path) -> None:
    """Stop before the GPU work on inputs that would fail after the tracking or track wrongly without a message."""
    frames = sorted(p.name for p in (clip / 'rgb').glob('*.jpg'))
    n = len(frames)
    if n == 0 or frames != [f'{i:05d}.jpg' for i in range(n)]:
        raise SystemExit(f'{clip / "rgb"}: the frames must be 00000.jpg, 00001.jpg, ... without gaps, as in '
                         'OUT_DIR/work/clip of run_hari4d.py')
    for sub, ext in (('human_mask', '.png'), ('object_mask', '.png'), ('moge3_depth', '.npy')):
        missing = [f'{i:05d}{ext}' for i in range(n) if not (clip / sub / f'{i:05d}{ext}').is_file()]
        if missing:
            raise SystemExit(f'{clip / sub}: {len(missing)} of {n} files missing (first: {missing[0]})')

    start = clip / 'start_pose.json'
    try:
        (frame, pose), = json.loads(start.read_text()).items()
        f0, pose = int(frame), np.asarray(pose, float)
    except ValueError:
        raise SystemExit(f'{start}: give one frame and its pose, {{"00012": [[...], [...], [...], [0, 0, 0, 1]]}}')
    if not 0 <= f0 < n:
        raise SystemExit(f'{start}: frame {frame} is not in {clip / "rgb"}')
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise SystemExit(f'{start}: the pose must be a finite 4 x 4 matrix')
    for sub in ('human_mask', 'object_mask'):
        if np.asarray(Image.open(clip / sub / f'{f0:05d}.png').convert('L')).max() <= 127:
            raise SystemExit(f'{clip / sub / f"{f0:05d}.png"}: no white pixel at the start frame (masks are 0 / 255)')
    lo, hi = trimesh.load(clip / 'object.obj', force='mesh', process=False).bounds
    if not ((lo <= 0) & (hi >= 0)).all():
        raise SystemExit(f'{clip / "object.obj"}: its origin is outside the mesh; centre the mesh on the object')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True, metavar='DEMO_CLIP', help='the prepared clip folder')
    parser.add_argument('--out', type=Path, required=True, metavar='OUT_DIR', help='the output folder')
    parser.add_argument('--gpu', default='0', metavar='N', help='the CUDA device (default 0)')
    args = parser.parse_args()
    clip, out = args.input.resolve(), args.out.resolve()
    missing = [name for name in INPUTS if not (clip / name).exists()]
    if missing:
        raise SystemExit(f'{clip}: missing ' + ', '.join(missing))
    missing = [str(p) for p in ASSETS if not p.exists()]
    if missing:
        raise SystemExit('missing (README.md, Checkpoints and body models):\n  ' + '\n  '.join(missing))
    check_clip(clip)
    hari4d.render.check()

    work = out / 'work'
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'clip').is_symlink():
        (work / 'clip').unlink()
    elif (work / 'clip').exists():
        raise SystemExit(f'{work / "clip"} exists: give a new OUT_DIR')
    (work / 'clip').symlink_to(clip, target_is_directory=True)   # the method only reads it

    t0 = time.time()
    hari4d.object.run(work, args.gpu, start_pose=clip / 'start_pose.json')
    hari4d.human.run(work, args.gpu)
    export.export(work, out / 'results')
    hari4d.render.run(out, args.gpu)
    print(f'[demo] done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
