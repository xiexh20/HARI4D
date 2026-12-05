"""Paths and settings shared across the pipeline."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Third-party code: cloned by install.sh, except the vendored FoundationPose.
THIRD_PARTY = REPO / 'third_party'
SAM3D_BODY_REPO = THIRD_PARTY / 'sam-3d-body'
SAM3D_OBJECTS_REPO = THIRD_PARTY / 'sam-3d-objects'   # its weights in checkpoints/hf (install.sh)
MHR_REPO = THIRD_PARTY / 'MHR'
HOIDETR_REPO = THIRD_PARTY / 'HOI-DETR'
FOUNDATIONPOSE = THIRD_PARTY / 'foundationpose'

# Checkpoints.
WEIGHTS = REPO / 'weights'
CKPT_TRACKER = WEIGHTS / 'tracker.pth'
CKPT_REACHNET = WEIGHTS / 'reachnet.pt'
CKPT_TOUCHNET = WEIGHTS / 'touchnet.pt'
CKPT_FP_REFINER = FOUNDATIONPOSE / 'weights' / '2023-10-28-18-33-37' / 'model_best.pth'
CKPT_FP_SCORER = FOUNDATIONPOSE / 'weights' / '2024-01-11-20-02-45' / 'model_best.pth'
FINGER_PROTOTYPE = REPO / 'tools' / 'finger_prototype.json'

# SMPL-X files (downloaded by the user, see README.md) and the SAM 3D Body hand vertex ids shipped in data/.
BODY_MODELS = REPO / 'data' / 'body_models'
SMPLX_NEUTRAL = BODY_MODELS / 'SMPLX_NEUTRAL.npz'
MANO_SMPLX_VERTEX_IDS = BODY_MODELS / 'MANO_SMPLX_vertex_ids.pkl'
MHR_HAND_VERTEX_IDS = REPO / 'data' / 'mhr_hand_vertex_ids.npz'

# Front-end models on Hugging Face as (repo id, commit): install.sh downloads them, the run loads them offline.
MOGE3 = ('Ruicheng/moge-3-vitg', '6ef26c5a4b4148dab5ccaacdb08b72dc66380475')
MOGE1 = ('Ruicheng/moge-vitl', 'ad326bfb61facd6c52b5a825bc1e34d7c97d9672')   # SAM 3D Objects' depth model
SAM3D_BODY = ('facebook/sam-3d-body-dinov3', '11aaa346c7204874a1cbafe3d39a979080b2c55a')
SAM3D_OBJECTS = ('facebook/sam-3d-objects', '2e73555018d2741ccd486e56c24fac41155a1dc6')

# Temporal smoothing: Gaussian sigma in frames (30 fps).
HUMAN_SMOOTH_SIGMA_FRAMES = 2.5
OBJECT_SMOOTH_SIGMA_FRAMES = 3.0

# Occlusion fill of the object track.
OCCLUSION_FILL_THRESHOLDS = dict(rel_z=0.6649394035339355, vis_rel_P=0.2)

# Finger despike: a joint-angle jump above spike_deg that returns within the lags is a spike.
DESPIKE = dict(spike_deg=30.0, ratio=0.5, lags=(1, 2, 3), passes=3)

# HOI-DETR hand-object contact rule.
HOIDETR_RULE = dict(min_iou=0.1, hand_gap=0.1, fill_off_max=5, drop_on_max=3)

# Init frames: the rest frame B from the object's motion and the contact frame A.
INIT_FRAMES = dict(lags=(1, 5), t_anchor=4.0, hold=2, gap=15, rho_known=0.25, a_ref_pct=95, v_floor=0.25,
                   rho_occ_max=0.25, rho_edge_max=0.05, margin=5, w_a=15, max_cand=6, max_gate_tries=60,
                   t_still=2.0, t_move=4.0, r_frac=0.01, u_abs_at_2048=1000.0, border_px=2)
