"""Fit SMPL-X to SAM 3D Body's MHR body on every frame that has one, with MHR's converter (method 'pytorch').

python -m hari4d.preprocess.smplx_fit WORK  ->  WORK/clip/smplx_params.npz (camera frame)
"""
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # the converter moves to CUDA whenever it can; the fit runs on the CPU
import numpy as np
import torch

from hari4d import config

CHUNK = 80  # frames per converter call


def main(work: Path):
    files = sorted((work / 'clip' / 'mhr_params').glob('*.npz'))
    converter_dir = config.MHR_REPO / 'tools' / 'mhr_smpl_conversion'
    sys.path[:0] = [str(config.MHR_REPO), str(converter_dir)]
    os.chdir(converter_dir)  # its asset paths are relative
    import smplx
    from mhr.mhr import MHR
    from conversion import Conversion

    torch.manual_seed(0)
    smplx_model = smplx.SMPLX(model_path=str(config.SMPLX_NEUTRAL), gender='neutral', use_pca=False,
                              flat_hand_mean=True)
    converter = Conversion(mhr_model=MHR.from_files(lod=1, device=torch.device('cpu')), smpl_model=smplx_model,
                           method='pytorch')
    params, errors = [], []
    for lo in range(0, len(files), CHUNK):
        res = converter.convert_sam3d_output_to_smpl(
            sam3d_outputs=[dict(np.load(f)) for f in files[lo:lo + CHUNK]], return_smpl_meshes=False,
            return_smpl_parameters=True, return_smpl_vertices=False, return_fitting_errors=True)
        params.append({k: np.asarray(v.detach().cpu() if torch.is_tensor(v) else v)
                       for k, v in res.result_parameters.items()})
        errors.append(np.asarray(res.result_errors).reshape(-1))
    out = {k: np.concatenate([p[k] for p in params], 0) for k in params[0]}
    out['frames'] = np.array([int(f.stem) for f in files])
    out['fit_err'] = np.concatenate(errors)
    np.savez_compressed(work / 'clip' / 'smplx_params.npz', **out)
    print(f'{len(files)} frames, fit error median {np.median(out["fit_err"]):.4f}', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
