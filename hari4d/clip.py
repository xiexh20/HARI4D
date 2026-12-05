"""Input clip folder (rgb/, human_mask/, object_mask/ and optionally object.obj; see README.md) and its copy in OUT_DIR/work/clip/.

Frames may be .jpg, .jpeg or .png and are taken in name order; each mask is a .png named like its frame.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

FRAME_EXT = ('.jpg', '.jpeg', '.png')


def extract_frames(video: Path, rgb: Path) -> None:
    """Extract every frame of the video to rgb/00000.jpg, 00001.jpg, ... with ffmpeg (JPEG quality 2)."""
    if rgb.exists():
        raise SystemExit(f'{rgb} exists: give either --video or rgb/ frames')
    rgb.mkdir(parents=True)
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-vsync', '0', '-q:v', '2',
                    '-start_number', '0', str(rgb / '%05d.jpg')], check=True)


def write(inp: Path, dst: Path) -> None:
    """Check the clip folder and copy it to dst, replacing an earlier copy. The copy renames the frames to 00000.jpg,
    00001.jpg, ... (PNG frames are saved as JPEG) and stores the masks as 0 / 255."""
    rgb = inp / 'rgb'
    frames = sorted(p for p in rgb.iterdir() if p.suffix.lower() in FRAME_EXT) if rgb.is_dir() else []
    if not frames:
        raise SystemExit(f'no frames in {rgb}')
    for sub in ('human_mask', 'object_mask'):
        missing = [f.stem + '.png' for f in frames if not (inp / sub / (f.stem + '.png')).is_file()]
        if missing:
            raise SystemExit(f'{len(missing)} of {len(frames)} masks missing in {inp / sub} (first: {missing[0]}): '
                             'one .png per frame, named like the frame')

    if dst.is_symlink():   # demo.py links WORK/clip to its input folder
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    for sub in ('rgb', 'human_mask', 'object_mask'):
        (dst / sub).mkdir(parents=True)
    for i, f in enumerate(frames):
        if f.suffix.lower() == '.png':
            Image.open(f).convert('RGB').save(dst / 'rgb' / f'{i:05d}.jpg', quality=95)
        else:
            shutil.copyfile(f, dst / 'rgb' / f'{i:05d}.jpg')
        for sub in ('human_mask', 'object_mask'):
            mask = np.asarray(Image.open(inp / sub / (f.stem + '.png')).convert('L'))
            Image.fromarray(np.where(mask > 127, 255, 0).astype(np.uint8)).save(dst / sub / f'{i:05d}.png')
    if (inp / 'object.obj').is_file():   # else the object initialization makes it with SAM 3D Objects
        shutil.copyfile(inp / 'object.obj', dst / 'object.obj')
