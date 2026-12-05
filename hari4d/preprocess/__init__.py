"""Preprocessing: MoGe-3 depth and camera K, HOI-DETR boxes, SAM 3D Body and the MHR -> SMPL-X fit, into WORK/clip/.

Each step runs in its own process, since the models need different import orders and devices.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STEPS = ('depth', 'hoidetr', 'body', 'smplx_fit')


def run(work: Path, gpu: str) -> None:
    logs = work / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    for name in STEPS:
        cmd = [sys.executable, '-B', '-m', f'hari4d.preprocess.{name}', str(work)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if name == 'smplx_fit' else gpu)   # the fit runs on the CPU
        print(f'[preprocess] {name} ...', flush=True)
        t0 = time.time()
        with open(logs / f'{name}.log', 'w') as log:
            rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            last = (logs / f'{name}.log').read_text().strip().splitlines()[-1:]
            raise SystemExit(f'[preprocess] {name} failed (exit code {rc}): {"".join(last)}\nsee {logs / name}.log')
        print(f'[preprocess] {name} done in {time.time() - t0:.0f} s', flush=True)
