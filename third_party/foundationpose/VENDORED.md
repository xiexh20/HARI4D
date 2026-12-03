# FoundationPose (vendored)

Copied from [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) at commit e3d597b, under NVIDIA's license (see LICENSE). Only the files that the object initialization and the tracker import are included, plus the sources of the pose-clustering extension `mycpp` (built by `install.sh`). The optional CUDA extension `bundlesdf/mycuda` is not included: `Utils.py` imports it inside a try/except and it is never called.

The weights go in `weights/` (not tracked): the released refiner (`2023-10-28-18-33-37`) and scorer (`2024-01-11-20-02-45`) runs.

## Changes from upstream

- `learning/training/predict_pose_refine.py`, `learning/training/predict_score.py`: the number of hypotheses rendered per batch (a fixed 512 upstream) is the module variable `RENDER_BS`, set by the caller.
- `learning/datasets/h5_dataset.py`: the depth-to-xyz transform runs on `XYZ_CHUNK` hypotheses at a time, set by the caller (0, the default, does all at once as upstream).
- `estimater.py`: the mesh copy that `FoundationPose` exports goes to a temporary directory that is deleted right away (upstream leaves it in `/tmp`), and `debug_dir` is only created when `debug` is on.
- `datareader.py` (the BOP dataset readers) is left out, and the three `from datareader import *` lines are removed.
- Empty `mycpp/__init__.py` and `mycpp/build/__init__.py` are added so that `mycpp.build.mycpp` imports as a package.
