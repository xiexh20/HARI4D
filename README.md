# HARI4D: Hand-Articulation Aware 4D Reconstruction of Human-Object Interaction
[arXiv](https://arxiv.org/abs/2611.32932) | [Project page](https://virtualhumans.mpi-inf.mpg.de/hari4d/)

Official implementation for the paper HARI4D.

TLDR: From a monocular RGB video, HARI4D reconstructs the 4D full-body human-object interaction with articulated hands.

Authors: Semin Kim, Xianghui Xie, Chuqiao Li, Jongyoo Kim, Gerard Pons-Moll

![HARI4D teaser](https://virtualhumans.mpi-inf.mpg.de/hari4d/HARI4D_teaser.gif)

## Updates

- **Dec 5, 2026:** Released the demo.
- **Dec 4, 2026:** Released the in-the-wild pipeline.
- **Nov 25, 2026:** HARI4D is online. See [arXiv](https://arxiv.org/abs/2611.32932).

## TODO

- [x] In-the-wild pipeline
- [x] Demo on ARCTIC
- [x] Demo on in-the-wild videos
- [ ] ARCTIC evaluation script
- [ ] BEHAVE evaluation script
- [ ] Training script

## Installation

Tested on Ubuntu 22.04 with CUDA 12.8 on an RTX 5090 and CUDA 12.6 on an RTX 4090. Needs conda, a CUDA 12 toolkit and the system packages listed at the top of `install.sh`.

```bash
git clone https://github.com/xiexh20/HARI4D.git && cd HARI4D
bash install.sh   # with CUDA 12.6: CUDA_HOME=/usr/local/cuda-12.6 bash install.sh
```

`install.sh` creates the conda environment `hari4d`, clones [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [MHR](https://github.com/facebookresearch/MHR) and [HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR) into `third_party/` and downloads our checkpoints and the pretrained front-end models. The SAM 3D Body and SAM 3D Objects weights are gated: request access to [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) and [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects) on Hugging Face and log in (`huggingface-cli login`) before running it.

### Checkpoints and body models

```
HARI4D/
├── weights/                                    HARI4D checkpoints
│   ├── tracker.pth
│   ├── reachnet.pt
│   └── touchnet.pt
├── third_party/foundationpose/weights/         FoundationPose
│   ├── 2023-10-28-18-33-37/
│   └── 2024-01-11-20-02-45/
└── data/body_models/                           SMPL-X
    ├── SMPLX_NEUTRAL.npz
    └── MANO_SMPLX_vertex_ids.pkl
```

- HARI4D checkpoints: downloaded by `install.sh` from [Hugging Face](https://huggingface.co/simonkim117/HARI4D).
- FoundationPose: the two weight folders linked in the [FoundationPose](https://github.com/NVlabs/FoundationPose) README.
- SMPL-X: SMPL-X v1.1 (NPZ) and the MANO vertex indices from the [SMPL-X website](https://smpl-x.is.tue.mpg.de).

## Demo

Three prepared clips with the preprocessing already done (frames, masks, MoGe-3 depth and camera, HOI-DETR boxes, SAM 3D Body and its SMPL-X fit) and the object mesh, so only the object tracking, ReachNet and TouchNet run. Download a clip into `demo/`:

| clip | frames | download |
|---|---|---|
| Watermelon | 335 | [watermelon.zip](https://huggingface.co/simonkim117/HARI4D/resolve/main/demo/watermelon.zip) (0.5 GB) |
| Moving box | 180 | [moving_box.zip](https://huggingface.co/simonkim117/HARI4D/resolve/main/demo/moving_box.zip) (0.1 GB) |
| ARCTIC s06 notebook | 589 | [arctic_s06_notebook.zip](https://huggingface.co/simonkim117/HARI4D/resolve/main/demo/arctic_s06_notebook.zip) (1.2 GB) |

```bash
conda activate hari4d
wget -P demo https://huggingface.co/simonkim117/HARI4D/resolve/main/demo/watermelon.zip
unzip demo/watermelon.zip -d demo
python demo.py --input demo/watermelon --out outputs/watermelon
```

The results are written as in [Running](#running), and rendered into `outputs/watermelon/render/side_by_side.mp4`: the input, our reconstruction and a close-up of the hands. `python demo.py --help` lists the files of a demo clip.

## Running

One folder per clip (one person, one rigid object, a static camera, 30 fps):

```
CLIP_DIR/
├── rgb/            00000.jpg, 00001.jpg, ...   (zero-padded)
├── human_mask/     00000.png, 00001.png, ...   (white = person)
├── object_mask/    00000.png, 00001.png, ...   (white = object)
└── object.obj      optional: the object mesh (any scale)
```

Without `object.obj`, SAM 3D Objects reconstructs the object from the rest frame (the paper, Sec. 3.1), in `OUT_DIR/work/object/object_sam3d.obj`.

```bash
conda activate hari4d
python run_hari4d.py --input CLIP_DIR --out OUT_DIR
```

`--gpu N` picks the GPU (default 0). To start from a video, add `--video clip.mp4`: the frames are extracted into `CLIP_DIR/rgb/` and the run stops; add the masks, then run again without `--video`.

Results in `OUT_DIR/results/`, in the camera frame (`frames` in each .npz gives the input frame of each row):

| file | content |
|---|---|
| `smplx.npz` | per frame: SMPL-X parameters (neutral, `flat_hand_mean=True`, no PCA), vertices and joints |
| `object.npz` | per frame: rotation `R` and translation `t` of `object_mesh.obj`, its vertices |
| `object_mesh.obj` | the metric object mesh |
| `camera.json` | intrinsics `K`, image width and height |

`python render.py OUT_DIR` renders the results with Blender: the input, our reconstruction and a close-up of the hands, side by side in `OUT_DIR/render/side_by_side.mp4`.

## Acknowledgements

Built on [FoundationPose](https://github.com/NVlabs/FoundationPose), [FoundationPose++](https://github.com/teal024/FoundationPose-plus-plus), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [MHR](https://github.com/facebookresearch/MHR), [MoGe](https://github.com/microsoft/MoGe), [HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR), [SMPL-X](https://github.com/vchoutas/smplx) and [MANO](https://mano.is.tue.mpg.de).

## Citation

```bibtex
@misc{kim2026hari4d,
    title = {HARI4D: Hand-Articulation Aware 4D Reconstruction of Human-Object Interaction},
    author = {Kim, Semin and Xie, Xianghui and Li, Chuqiao and Kim, Jongyoo and Pons-Moll, Gerard},
    year = {2026},
    eprint = {2611.32932},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url = {https://arxiv.org/abs/2611.32932},
}
```
