"""Videos of a run in the style of our supplementary material, rendered with Blender (render.py; demo.py runs it at the
end): the input frames, our reconstruction seen from the input camera, a level close-up of the hands, and the three
side by side. They come from OUT_DIR/results/ and the frames in OUT_DIR/work/clip/rgb/; the object keeps the vertex
colours of OUT_DIR/work/clip/object.obj if it has them. hari4d.render.views (the floor, the crop and the cameras) and
hari4d.render.blender (one process per rendered panel, both at once when the GPU has room) run as processes on the given
GPU, then hari4d.render.video writes OUT_DIR/render/{input,ours,closeup,side_by_side}.mp4. The rendered frames stay in
OUT_DIR/render/frames/ until the videos are written, the logs stay in OUT_DIR/render/logs/."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PANELS = ('ours', 'closeup')
GPU_GB_PER_PANEL = 4.0   # one Blender process


def check() -> None:
    """Stop before any GPU work when the renderer cannot run: ffmpeg with libx264, and Blender's Python module bpy with
    the system libraries it loads (both in install.sh)."""
    if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
        raise SystemExit('the renderer needs ffmpeg and ffprobe (install.sh lists the system packages)')
    if 'libx264' not in subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True).stdout:
        raise SystemExit('the renderer needs an ffmpeg with the libx264 encoder')
    p = subprocess.run([sys.executable, '-c', 'import bpy'], capture_output=True, text=True)
    if p.returncode:
        last = ''.join(p.stderr.strip().splitlines()[-1:])
        raise SystemExit(f'the renderer needs Blender\'s Python module bpy: {last}'
                         '\n(pip install --no-deps bpy==4.5.17; install.sh lists the system libraries it needs)')


def launch(name, args, log, gpu):
    with open(log, 'w') as f:
        return subprocess.Popen([sys.executable, '-B', '-m', f'hari4d.render.{name}', *map(str, args)], cwd=REPO,
                                stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))


def wait(procs):
    """Wait for the processes; when one fails, stop the others and report it."""
    procs = list(procs)
    while procs:
        time.sleep(0.5)
        for name, p, log in procs:
            if p.poll() is not None and p.returncode:
                for _, other, _ in procs:
                    other.kill()
                last = log.read_text().strip().splitlines()[-1:]
                raise SystemExit(f'hari4d.render.{name} failed (exit {p.returncode}): {"".join(last)}\nsee {log}')
        procs = [x for x in procs if x[1].poll() is None]


def run(out: Path, gpu) -> None:
    check()
    out = Path(out).resolve()
    rgb = out / 'work' / 'clip' / 'rgb'
    missing = [str(out / 'results' / f) for f in ('smplx.npz', 'object.npz', 'object_mesh.obj', 'camera.json')
               if not (out / 'results' / f).is_file()] + ([] if rgb.is_dir() else [str(rgb)])
    if missing:
        raise SystemExit('missing: ' + ', '.join(missing))
    render = out / 'render'
    shutil.rmtree(render / 'frames', ignore_errors=True)   # never mix frames of an earlier run
    logs = render / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    wait([('views', launch('views', [out], logs / 'views.log', gpu), logs / 'views.log')])
    views = np.load(render / 'views.npz')
    frames = views['frames']
    missing = [f'{f:05d}.jpg' for f in frames if not (rgb / f'{f:05d}.jpg').is_file()]
    if missing:
        raise SystemExit(f'{rgb}: {len(missing)} of {len(frames)} frames missing (first: {missing[0]})')

    together = float(views['gpu_free_gb']) >= len(PANELS) * GPU_GB_PER_PANEL
    print(f'[render] {len(frames)} frames, Blender panels ' + ('side by side' if together else 'one after the other'),
          flush=True)
    procs = []
    for panel in PANELS:
        procs.append(('blender', launch('blender', [out, panel], logs / f'{panel}.log', gpu), logs / f'{panel}.log'))
        if not together:
            wait(procs[-1:])
    wait(procs)

    from hari4d.render import video
    video.write(out)
    shutil.rmtree(render / 'frames')
    print(f'[render] {render / "side_by_side.mp4"} in {time.time() - t0:.0f} s', flush=True)
