"""Object stage: initialize the object (init.py), then track it (track.py), each in its own process on the given GPU.
Both write to WORK/object/; the result is track/poses.json, the pose of object_mesh.obj in every frame.
With start_pose (demo.py), the init takes the clip's object.obj and this pose instead of estimating them."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run(work: Path, gpu, start_pose: Path = None):
    work = Path(work).resolve()
    for name in ('init', 'track'):
        args = [str(work)] + ([str(Path(start_pose).resolve())] if name == 'init' and start_pose else [])
        log = work / 'logs' / f'{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w') as f:
            p = subprocess.run([sys.executable, '-B', '-m', f'hari4d.object.{name}', *args], cwd=REPO, stdout=f,
                               stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        if p.returncode:
            last = log.read_text().strip().splitlines()[-1:]
            raise SystemExit(f'hari4d.object.{name} failed (exit {p.returncode}): {"".join(last)}\nsee {log}')
