"""GPU part of the human refinement: smoothing, hand visibility, occlusion fill, ReachNet, TouchNet, finger despike and
the write-in of TouchNet's hands.

Usage: python -m hari4d.human.refine WORK
"""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

# Thread counts change the low bits of CPU sums: keep the library defaults, main() narrows them for single steps.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.pop(_var, None)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import torch  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from hari4d.human import despike, reachnet, smoothing, touchnet, visibility, writein  # noqa: E402
from hari4d.object import fill  # noqa: E402


@contextmanager
def torch_threads(n):
    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def main(work: Path):
    smoothing.smooth(work)
    visibility.hand_occlusion(work)
    fill.fill_track(work)                              # sets its own torch threads
    reachnet.run(work)
    with threadpool_limits(1), torch_threads(1):
        writein.anchor_arm(work)
    touchnet.run(work)
    despike.despike(work)
    with torch_threads(8):
        writein.write_in(work)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
