"""The canonical object mesh of a clip that comes without object.obj (the paper, Sec. 3.1): SAM 3D Objects on the rest
frame B, from its image and object mask, made solid and decimated as for the paper's in-the-wild results. init.py runs it
in its own process between the frame selection and the metric size.
SAM 3D Objects gives a thin hollow shell. The solid: a grid of GRID cells along the longest axis; a point is solid when it is
inside the shell's wall or enclosed by it (at least ENCLOSED of NDIR rays hit the mesh: a sealed hollow, while a real opening
such as a bucket's mouth lets rays out); the largest part with its voids filled, blurred by SIGMA voxels, marching cubes; the
vertices within SNAP voxels of the SAM 3D surface moved onto it. Then quadric decimation to about FACES faces, and vertex
colours from the nearest vertex of the SAM 3D mesh.
Usage: python -m hari4d.object.sam3d WORK FRAME (writes WORK/object/object_sam3d.obj, with vertex colours)"""
import functools
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ENV = {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
       'LIDRA_SKIP_INIT': 'true',     # sam3d_objects/__init__.py otherwise imports a module its repo lacks
       'XFORMERS_DISABLED': '1'}      # DINOv2 in its condition embedders: PyTorch attention
REPO = Path(__file__).resolve().parents[2]
SEED = 42
GRID, ENCLOSED, NDIR, SIGMA, SNAP = 384, 0.97, 48, 0.6, 1.5   # the solid, see the docstring
RAY_CHUNK = 60000   # grid points per batch of the enclosure test
FACES = 250000      # faces of the decimated mesh


def mesh_path(work: Path) -> Path:
    return Path(work) / 'object' / 'object_sam3d.obj'


def reconstruct(work: Path, frame: int) -> Path:
    """The canonical mesh from SAM 3D Objects on `frame`, made in a process of its own (its models need their own imports
    and GPU memory, freed before FoundationPose loads)."""
    if subprocess.run([sys.executable, '-B', '-m', 'hari4d.object.sam3d', str(work), str(frame)], cwd=REPO,
                      env={**os.environ, **ENV}).returncode:
        raise SystemExit(f'SAM 3D Objects failed on frame {frame}')
    return mesh_path(work)


def clean_mask(mask):
    """The object mask without components under 2 % of the largest one and with its holes under 0.5 % of it filled."""
    import cv2
    m = mask.astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.02 * stats[1:, cv2.CC_STAT_AREA].max()
    m = keep[label].astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(1 - m, 4)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 0.005 * m.sum() and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            m[label == i] = 1
    return m.astype(bool)


def by_stage(pipe):
    """Keep the models of each stage on the CPU except while that stage runs, so that SAM 3D Objects fits a 24 GB card."""
    import torch
    E, M = pipe.condition_embedders, pipe.models
    stages = {'compute_pointmap': [pipe.depth_model.model],
              'sample_sparse_structure': [M['ss_generator'], M['ss_decoder'], E['ss_condition_embedder']],
              'sample_slat': [M['slat_generator'], E['slat_condition_embedder']],
              'decode_slat': [M['slat_decoder_mesh'], M['slat_decoder_gs']]}
    for modules in list(stages.values()) + [[M['slat_decoder_gs_4'], M['ss_encoder']]]:
        for m in modules:
            if m is not None:
                m.to('cpu')
    torch.cuda.empty_cache()
    for name, modules in stages.items():
        run = getattr(pipe, name)

        def staged(*args, _run=run, _modules=modules, **kwargs):
            for m in _modules:
                m.to('cuda')
            try:
                return _run(*args, **kwargs)
            finally:
                for m in _modules:
                    m.to('cpu')
                torch.cuda.empty_cache()
        setattr(pipe, name, functools.wraps(run)(staged))


def sam3d_objects(image, mask):
    """SAM 3D Objects on an RGB image and its object mask: the mesh's vertices, faces and vertex colours (uint8)."""
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from hari4d import config
    sys.path.insert(0, str(config.SAM3D_OBJECTS_REPO))
    import sam3d_objects  # noqa: F401  registers the classes the pipeline's config names
    # PyTorch attention on every GPU: these modules read their backend once, at import, and the pipeline would
    # switch it to flash_attn (not installed) on A100 / H100 / H200 before they load
    import sam3d_objects.model.backbone.tdfy_dit.modules.attention  # noqa: F401
    import sam3d_objects.model.backbone.tdfy_dit.modules.sparse  # noqa: F401
    yaml = config.SAM3D_OBJECTS_REPO / 'checkpoints' / 'hf' / 'pipeline.yaml'
    cfg = OmegaConf.load(yaml)
    cfg.rendering_engine, cfg.compile_model, cfg.workspace_dir = 'pytorch3d', False, str(yaml.parent)
    moge = cfg.depth_model.model   # MoGe at the pinned revision, from the local cache (install.sh)
    moge.pretrained_model_name_or_path, moge.revision, moge.local_files_only = *config.MOGE1, True
    cwd = os.getcwd()
    os.chdir(config.SAM3D_OBJECTS_REPO)
    try:
        pipe = instantiate(cfg)
    finally:
        os.chdir(cwd)
    by_stage(pipe)
    rgba = np.concatenate([image, mask[..., None].astype(np.uint8) * 255], -1)
    with torch.no_grad():
        out = pipe.run(rgba, None, SEED, stage1_only=False, with_mesh_postprocess=False, with_texture_baking=False,
                       with_layout_postprocess=False, use_vertex_color=True, stage1_inference_steps=None, pointmap=None)
    mesh = out['mesh'][0]
    V, F = mesh.vertices.detach().float().cpu().numpy(), mesh.faces.detach().cpu().numpy().astype(np.int32)
    rgb = (mesh.vertex_attrs[:, :3].detach().float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    del out, mesh, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return V, F, rgb


def raycasting_scene(V, F):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return scene


def solidify(V, F):
    """The solid of the SAM 3D shell (see the docstring): its vertices and faces, in the units of V."""
    import open3d as o3d
    import trimesh
    from scipy import ndimage
    from skimage import measure
    V, F = V.astype(np.float64), F.astype(np.int64)
    L = float((V.max(0) - V.min(0)).max())
    h = L / GRID
    lo, hi = V.min(0) - 3 * h, V.max(0) + 3 * h
    dims = np.ceil((hi - lo) / h).astype(int) + 1
    G = np.stack(np.meshgrid(*[lo[i] + h * np.arange(dims[i]) for i in range(3)], indexing='ij'), -1)
    G = G.reshape(-1, 3).astype(np.float32)
    scene = raycasting_scene(V, F)
    inside = scene.compute_occupancy(o3d.core.Tensor(G), nsamples=3).numpy() > 0.5
    hull = trimesh.Trimesh(V, F, process=False).convex_hull
    in_hull = raycasting_scene(hull.vertices, hull.faces).compute_occupancy(o3d.core.Tensor(G)).numpy() > 0.5
    test = np.flatnonzero(in_hull & ~inside)
    k = np.arange(NDIR) + 0.5
    phi, theta = np.arccos(1 - 2 * k / NDIR), np.pi * (1 + 5 ** 0.5) * k   # Fibonacci directions
    D = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)
    enclosed = np.zeros(len(G), bool)
    for s in range(0, len(test), RAY_CHUNK):
        idx = test[s:s + RAY_CHUNK]
        P = G[idx]
        rays = np.concatenate([np.repeat(P, NDIR, 0), np.tile(D, (len(P), 1))], 1)
        t = scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy().reshape(len(P), NDIR)
        enclosed[idx] = np.isfinite(t).mean(1) >= ENCLOSED
    solid = (inside | enclosed).reshape(dims)
    label, n = ndimage.label(solid)
    if n > 1:
        solid = label == 1 + int(np.argmax(ndimage.sum(solid, label, range(1, n + 1))))
    solid = ndimage.binary_fill_holes(solid)
    verts, faces, _, _ = measure.marching_cubes(ndimage.gaussian_filter(solid.astype(np.float32), SIGMA), 0.5,
                                                spacing=(h, h, h))
    m = trimesh.Trimesh(verts + lo, faces, process=True)
    if m.volume < 0:
        m.invert()
    closest = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(m.vertices, np.float32)))['points']
    closest = closest.numpy().astype(np.float64)
    near = np.linalg.norm(closest - m.vertices, axis=1) <= SNAP * h
    Vs = np.asarray(m.vertices).copy()
    Vs[near] = closest[near]
    return Vs, np.asarray(m.faces)


def decimate(V, F):
    """Quadric decimation to about FACES faces."""
    import fast_simplification
    import trimesh
    V, F = V.astype(np.float32), F.astype(np.int32)
    Vd, Fd = fast_simplification.simplify(V, F, target_reduction=max(0.0, 1.0 - FACES / len(F)))
    m = trimesh.Trimesh(np.asarray(Vd, np.float64), np.asarray(Fd, np.int64), process=True)
    if m.volume < 0:
        m.invert()
    return np.asarray(m.vertices), np.asarray(m.faces)


def main(work: Path, frame: int):
    import cv2
    import trimesh
    from scipy.spatial import cKDTree

    clip = work / 'clip'
    image = np.ascontiguousarray(cv2.imread(str(clip / 'rgb' / f'{frame:05d}.jpg'))[..., ::-1])
    mask = clean_mask(cv2.imread(str(clip / 'object_mask' / f'{frame:05d}.png'), cv2.IMREAD_GRAYSCALE) > 127)
    if mask.sum() < 16:
        raise SystemExit(f'SAM 3D Objects: no object in the mask of frame {frame}')
    t0 = time.time()
    V, F, rgb = sam3d_objects(image, mask)
    t1 = time.time()
    Vs, Fs = solidify(V, F)
    t2 = time.time()
    Vd, Fd = decimate(Vs, Fs)
    _, nearest = cKDTree(V.astype(np.float64)).query(Vd, k=1)
    colors = np.concatenate([rgb[nearest], np.full((len(nearest), 1), 255, np.uint8)], 1)
    mesh = trimesh.Trimesh(Vd, Fd, vertex_colors=colors, process=False)
    dst = mesh_path(work)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(dst))
    print(f'SAM 3D Objects on frame {frame}: {len(F)} faces ({t1 - t0:.0f} s); solid: {len(Fs)} faces ({t2 - t1:.0f} s); '
          f'decimated: {len(Fd)} faces, watertight {mesh.is_watertight} -> {dst}', flush=True)


if __name__ == '__main__':
    for key, value in ENV.items():   # before torch is imported
        os.environ.setdefault(key, value)
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
