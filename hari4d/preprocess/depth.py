"""MoGe-3 depth for every frame, and the camera intrinsics K predicted on the first frame.

python -m hari4d.preprocess.depth WORK  ->  WORK/clip/moge3_depth/<frame>.npy, WORK/clip/camera.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # fits beside other jobs on a shared GPU
import cv2
import numpy as np
import torch

from hari4d import config

os.environ['XFORMERS_DISABLED'] = '1'   # keep MoGe's DINOv2 off xformers' SwiGLU kernel (fails on Blackwell)
from moge.model.v3 import MoGeModel


def infer(model, image):
    """MoGe on one image. Retries while the shared GPU is out of memory."""
    for attempt in range(61):
        try:
            with torch.no_grad():
                return model.infer(image)
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower() or attempt == 60:
                raise
            torch.cuda.empty_cache()
            time.sleep(5)


def main(work: Path):
    clip = work / 'clip'
    frames = sorted(int(p.stem) for p in (clip / 'rgb').glob('*.jpg'))
    model = MoGeModel.from_pretrained(config.MOGE3[0], revision=config.MOGE3[1], local_files_only=True).cuda().eval()
    (clip / 'moge3_depth').mkdir(exist_ok=True)
    camera = None
    for fr in frames:
        bgr = cv2.imread(str(clip / 'rgb' / f'{fr:05d}.jpg'))
        H, W = bgr.shape[:2]
        image = torch.tensor(bgr[:, :, ::-1].copy() / 255.0, dtype=torch.float32).permute(2, 0, 1).cuda()
        pred = infer(model, image)
        np.save(clip / 'moge3_depth' / f'{fr:05d}.npy', pred['depth'].cpu().numpy().astype(np.float32))
        if camera is None:
            Kn = pred['intrinsics'].cpu().numpy().astype(np.float64)   # normalized by the image width and height
            K = np.array([[Kn[0, 0] * W, 0, Kn[0, 2] * W], [0, Kn[1, 1] * H, Kn[1, 2] * H], [0, 0, 1]])
            camera = dict(hw=[H, W], K=K.tolist())
            print(f'fx {K[0, 0]:.1f} at {W}x{H}', flush=True)
    (clip / 'camera.json').write_text(json.dumps(camera, indent=2))
    print(f'{len(frames)} frames', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
