"""The videos of hari4d.render, H.264 at 30 fps: the input frames cropped like the 'ours' panel, the rendered panels on
white (the floor shadow turns grey), and the three side by side."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from hari4d.render.views import CLOSEUP_WIDTH, HEIGHT

FPS = 30
GAP = 16   # px of white between the panels of side_by_side.mp4
X264 = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an']


def on_white(png: Path) -> np.ndarray:
    im = Image.open(png).convert('RGBA')
    return np.asarray(Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im).convert('RGB'))


def input_panel(jpg: Path, crop, width: int) -> np.ndarray:
    x0, y0, _, h = crop
    s = HEIGHT / h
    im = np.ascontiguousarray(cv2.imread(str(jpg))[:, :, ::-1])
    return cv2.warpAffine(im, np.array([[s, 0, -x0 * s], [0, s, -y0 * s]]), (width, HEIGHT),
                          flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


class Encoder:
    """ffmpeg reading RGB frames from a pipe; the video appears under its name once complete."""

    def __init__(self, path: Path, width: int):
        self.path, self.part = path, path.with_suffix('.part.mp4')
        self.proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                                      f'{width}x{HEIGHT}', '-r', str(FPS), '-i', '-', *X264, '-threads', '4',
                                      str(self.part)], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())

    def close(self, n: int):
        self.proc.stdin.close()
        if self.proc.wait():
            raise SystemExit(f'ffmpeg failed on {self.part}')
        info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                          'stream=codec_name,pix_fmt,nb_frames', '-of', 'json', str(self.part)],
                                         capture_output=True, text=True, check=True).stdout)['streams'][0]
        if (info['codec_name'], info['pix_fmt'], int(info['nb_frames'])) != ('h264', 'yuv420p', n):
            raise SystemExit(f'{self.part}: {info}, expected h264, yuv420p, {n} frames')
        self.part.rename(self.path)


def write(out: Path) -> None:
    render = Path(out) / 'render'
    views = np.load(render / 'views.npz')
    frames, width, crop = views['frames'], int(views['width']), views['crop']
    full = 2 * width + CLOSEUP_WIDTH + 2 * GAP
    videos = {name: Encoder(render / f'{name}.mp4', w) for name, w in
              (('input', width), ('ours', width), ('closeup', CLOSEUP_WIDTH), ('side_by_side', full))}
    rgb = Path(out) / 'work' / 'clip' / 'rgb'
    for f in frames:
        panels = [input_panel(rgb / f'{f:05d}.jpg', crop, width), on_white(render / 'frames' / 'ours' / f'{f:05d}.png'),
                  on_white(render / 'frames' / 'closeup' / f'{f:05d}.png')]
        side = np.full((HEIGHT, full, 3), 255, np.uint8)
        side[:, :width], side[:, width + GAP:2 * width + GAP], side[:, 2 * width + 2 * GAP:] = panels
        for video, frame in zip(videos.values(), panels + [side]):
            video.write(frame)
    for video in videos.values():
        video.close(len(frames))
    print(f'[render] {len(frames)} frames at {FPS} fps -> ' + ', '.join(str(render / f'{k}.mp4') for k in videos),
          flush=True)
