"""Human refinement of one clip: hari4d.human.refine on the GPU, then the pull rule (hari4d.human.pull) on the CPU.
Intermediate files go to WORK/human/, the result to WORK/human/body_final.npz."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run(work: Path, gpu):
    work = Path(work).resolve()
    # one process per step: each sets its thread environment before numpy and torch are imported
    for name, devices in (('refine', str(gpu)), ('pull', '')):
        log = work / 'logs' / f'{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w') as f:
            rc = subprocess.run([sys.executable, '-B', '-m', f'hari4d.human.{name}', str(work)], cwd=REPO, stdout=f,
                                stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices)).returncode
        if rc:
            last = log.read_text().strip().splitlines()[-1:]
            raise SystemExit(f'hari4d.human.{name} failed (exit {rc}): {"".join(last)}\nsee {log}')
