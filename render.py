#!/usr/bin/env python
"""Render the results of a run with Blender, in the style of our supplementary material: the input, our reconstruction
seen from the input camera and a level close-up of the hands, and the three side by side. demo.py runs it at the end.

    python render.py OUT_DIR [--gpu N]

OUT_DIR is the output folder of run_hari4d.py or demo.py: the results in OUT_DIR/results/ and the frames in
OUT_DIR/work/clip/rgb/. The object keeps the vertex colours of OUT_DIR/work/clip/object.obj if it has them.
Videos in OUT_DIR/render/: input.mp4, ours.mp4 and closeup.mp4 (720 px tall, 30 fps) and side_by_side.mp4.
"""
import argparse
from pathlib import Path

import hari4d.render


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, metavar='OUT_DIR', help='the output folder of a run')
    parser.add_argument('--gpu', default='0', metavar='N', help='the CUDA device (default 0)')
    args = parser.parse_args()
    hari4d.render.run(args.out, args.gpu)


if __name__ == '__main__':
    main()
