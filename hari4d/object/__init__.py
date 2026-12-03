"""Object stage: initialize the object (init.py), then track it (track.py), each in its own process on the given GPU.
Both write to WORK/object/; the result is track/poses.json, the pose of object_mesh.obj in every frame."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run(work: Path, gpu):
    work = Path(work).resolve()
    for name in ('init', 'track'):
        log = work / 'logs' / f'{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w') as f:
            p = subprocess.run([sys.executable, '-B', '-m', f'hari4d.object.{name}', str(work)], cwd=REPO, stdout=f,
                               stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        if p.returncode:
            raise SystemExit(f'hari4d.object.{name} failed (exit {p.returncode}), see {log}')
