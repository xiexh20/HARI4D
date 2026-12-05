#!/usr/bin/env python
"""Run HARI4D on one clip: the SMPL-X human with articulated hands and the 6-DoF object from a monocular RGB video.

    python run_hari4d.py --input CLIP_DIR --out OUT_DIR [--video VIDEO] [--gpu N] [--from PHASE]

CLIP_DIR holds rgb/, human_mask/, object_mask/ and optionally object.obj (see README.md; without it, SAM 3D Objects
reconstructs the object from the rest frame); frames are assumed to be 30 fps.
Phases, with intermediate files in OUT_DIR/work/:
    preprocess  MoGe-3 depth and camera, HOI-DETR boxes, SAM 3D Body, MHR -> SMPL-X fit
    object      the object mesh (SAM 3D Objects, if not given), its initialization and tracking
    human       ReachNet, TouchNet and post-processing
    export      final results in OUT_DIR/results/
"""
import argparse
import time
from pathlib import Path

import hari4d.human
import hari4d.object
import hari4d.preprocess
from hari4d import clip, config, export

PHASES = ('preprocess', 'object', 'human', 'export')
ASSETS = (config.CKPT_TRACKER, config.CKPT_REACHNET, config.CKPT_TOUCHNET, config.CKPT_FP_REFINER,
          config.CKPT_FP_SCORER, config.FINGER_PROTOTYPE, config.SMPLX_NEUTRAL, config.MANO_SMPLX_VERTEX_IDS,
          config.SAM3D_BODY_REPO, config.MHR_REPO, config.HOIDETR_REPO / 'checkpoints' / 'epoch_5.pth')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, metavar='CLIP_DIR', help='the clip folder')
    parser.add_argument('--out', type=Path, required=True, metavar='OUT_DIR', help='the output folder')
    parser.add_argument('--video', type=Path, help='extract the frames of this video into CLIP_DIR/rgb/ first')
    parser.add_argument('--gpu', default='0', metavar='N', help='the CUDA device (default 0)')
    parser.add_argument('--from', dest='start', choices=PHASES, default='preprocess',
                        help='rerun from this phase, keeping the outputs of the earlier ones')
    args = parser.parse_args()
    start = PHASES.index(args.start)
    if start == 0 and args.input is None:
        parser.error('--input is required')
    missing = [str(p) for p in ASSETS if not p.exists()]
    if missing:
        raise SystemExit('missing (README.md, Checkpoints and body models):\n  ' + '\n  '.join(missing))

    out = args.out.resolve()
    work = out / 'work'
    mesh_dir = args.input if start == 0 else work / 'clip'
    sam3d_config = config.SAM3D_OBJECTS_REPO / 'checkpoints' / 'hf' / 'pipeline.yaml'
    if start <= 1 and not (mesh_dir / 'object.obj').is_file() and not sam3d_config.is_file():
        raise SystemExit(f'no object.obj in {mesh_dir}, and SAM 3D Objects, which makes it, is not installed '
                         f'({sam3d_config} missing; README.md, Installation)')
    t0 = time.time()
    if start == 0:
        if args.video:
            clip.extract_frames(args.video, args.input / 'rgb')
        clip.write(args.input, work / 'clip')
        hari4d.preprocess.run(work, args.gpu)
    if start <= 1:
        hari4d.object.run(work, args.gpu)
    if start <= 2:
        hari4d.human.run(work, args.gpu)
    export.export(work, out / 'results')
    print(f'[hari4d] done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
