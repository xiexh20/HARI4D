"""Init frames: the rest frame B, where the object is still and visible in its masks, and the contact frame A, where a
hand in contact meets the object in depth. Motion is the mean outline displacement in pixels, so one threshold fits any
object. Positions i = 0..n-1 index the clip's frames."""
import functools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from hari4d import config
from hari4d.object.contact import (SIDES, NoGateFrame, clip_frames, contact_flags, flash_filter, image_hw,
                                   largest_contact_frame, largest_overlap_frame, read_mask)
from hari4d.object.depth import front_z, hand_vertices

STILL, UNSURE, MOVING, UNKNOWN = 1, 0, 2, -1    # motion label of a position
PERSON_DILATE_AT_1440 = 5  # px at a 1440-px frame side: object pixels this close to the person are not sampled
OBJECT_ERODE = 2           # px: the object samples come from the eroded mask when it has enough of them
OVERLAP_MIN_SAMPLES = 50   # depth samples needed on each side of the overlap test
VIS_TOL = 0.01             # m: a hand vertex within this of the z-buffer is front-most (visible)
DEPTH_VALID = (1e-3, 20.0)


# ---------------------------------------------------------------------------------------------------- mask geometry
@dataclass
class Crop:
    """A binary mask stored as its crop m at offset (y0, x0); every pixel outside the crop is 0."""
    y0: int
    x0: int
    m: np.ndarray

    @property
    def roi(self) -> tuple:
        """(y0, y1, x0, x1), half-open."""
        return (self.y0, self.y0 + self.m.shape[0], self.x0, self.x0 + self.m.shape[1])


def bbox(m):
    """(y0, y1, x0, x1) of the mask's pixels, half-open; None if the mask is empty."""
    rows = np.flatnonzero(m.any(1))
    if not len(rows):
        return None
    cols = np.flatnonzero(m[rows[0]:rows[-1] + 1].any(0))
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)


def crop_of(m) -> Optional[Crop]:
    """Tight crop of a full-frame mask; None if the mask is missing or empty."""
    bb = None if m is None else bbox(m)
    if bb is None:
        return None
    return Crop(bb[0], bb[2], np.ascontiguousarray(m[bb[0]:bb[1], bb[2]:bb[3]]).astype(bool))


def region(c: Optional[Crop], roi) -> np.ndarray:
    """Crop c on the window roi, as a bool array of the window's shape (False outside the crop)."""
    y0, y1, x0, x1 = roi
    out = np.zeros((y1 - y0, x1 - x0), bool)
    if c is None:
        return out
    cy0, cy1, cx0, cx1 = c.roi
    a0, a1, b0, b1 = max(y0, cy0), min(y1, cy1), max(x0, cx0), min(x1, cx1)
    if a0 < a1 and b0 < b1:
        out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = c.m[a0 - cy0:a1 - cy0, b0 - cx0:b1 - cx0]
    return out


def union(a, b):
    """Bounding roi of two rois; None counts as empty."""
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def pad(roi, p, H, W) -> tuple:
    return (max(0, roi[0] - p), min(H, roi[1] + p), max(0, roi[2] - p), min(W, roi[3] + p))


@dataclass
class FrameMasks:
    """Masks of one frame: the object O, the person P and the person band Pd (pixels within R of the person)."""
    O: Optional[Crop]
    P: Optional[Crop]
    Pd: Optional[Crop]


def frame_masks(O, P, H, W, R) -> FrameMasks:
    """The person band is cv2.distanceTransform(not P, DIST_L2, 5) <= R, computed on P's box padded by R + 2 only. This
    equals the full-frame result, since the chamfer distance of two pixels depends only on their bounding rectangle."""
    Pd = None
    if P is not None:
        roi = pad(P.roi, R + 2, H, W)
        D = cv2.distanceTransform((~region(P, roi)).astype(np.uint8), cv2.DIST_L2, 5)
        Pd = Crop(roi[0], roi[2], D <= R)
    return FrameMasks(O=O, P=P, Pd=Pd)


def clear_area(f: FrameMasks) -> int:
    """Number of object pixels farther than R from the person, |O and not Pd|."""
    if f.O is None:
        return 0
    return int((f.O.m & ~region(f.Pd, f.O.roi)).sum())


def outline_counts(f: FrameMasks, H, W, border) -> tuple:
    """Outline pixel counts (|E|, |E and (Pd or Border)|, |E and Border|): E is O minus its 3x3 erosion (outside the
    frame counts as empty) and Border the band of `border` px along the frame edge."""
    if f.O is None:
        return 0, 0, 0
    Op = np.pad(f.O.m.astype(np.uint8), 1)
    E = (Op.astype(bool) & ~cv2.erode(Op, np.ones((3, 3), np.uint8)).astype(bool))[1:-1, 1:-1]
    roi = f.O.roi
    Pd = region(f.Pd, roi)
    ys = np.arange(roi[0], roi[1])[:, None]
    xs = np.arange(roi[2], roi[3])[None, :]
    Bo = (ys < border) | (ys >= H - border) | (xs < border) | (xs >= W - border)
    return int(E.sum()), int((E & (Pd | Bo)).sum()), int((E & Bo).sum())


def outline2(O, V) -> int:
    """2 Bd(O), twice the outline length of O: its +x and +y transitions, counted where V holds at the later pixel."""
    return int(((O[:, 1:] ^ O[:, :-1]) & V[:, 1:]).sum() + ((O[1:, :] ^ O[:-1, :]) & V[1:, :]).sum())


def pair_counts(fi: FrameMasks, fj: FrameMasks, H, W) -> tuple:
    """(X, U, 2 Bd(O_i), 2 Bd(O_j)) of two frames on the union box of O_i and O_j padded by 2 px, where V = not Pd_i and
    not Pd_j, X = |(O_i xor O_j) and V| and U = |(O_i or O_j) and V|. All zeros when both masks are empty."""
    roi = union(fi.O.roi if fi.O is not None else None, fj.O.roi if fj.O is not None else None)
    if roi is None:
        return 0, 0, 0, 0
    roi = pad(roi, 2, H, W)
    Oi, Oj = region(fi.O, roi), region(fj.O, roi)
    V = ~(region(fi.Pd, roi) | region(fj.Pd, roi))
    return int(((Oi ^ Oj) & V).sum()), int(((Oi | Oj) & V).sum()), outline2(Oi, V), outline2(Oj, V)


def e_of(X, S_i, S_j) -> float:
    """Mean outline displacement in px, e = X / max(1, (Bd_i + Bd_j) / 2), from S = 2 Bd."""
    return float(X) / max(1.0, (float(S_i) + float(S_j)) / 4.0)


# ---------------------------------------------------------------------------------------------------- the mask pass
@dataclass
class ClipFeatures:
    """Mask statistics per position i. The pair arrays (dicts over the lag L) hold the pair (i - L, i) at i, and -1
    where i < L."""
    frames: np.ndarray
    H: int
    W: int
    a: np.ndarray            # |O and not Pd|
    area_O: np.ndarray       # |O|
    nE: np.ndarray           # outline counts, see outline_counts
    nE_occ: np.ndarray
    nE_edge: np.ndarray
    X: dict
    U: dict
    Si: dict                 # 2 Bd(O_{i-L})
    Sj: dict                 # 2 Bd(O_i)

    @property
    def n(self) -> int:
        return len(self.frames)


class MaskStore:
    """Object and person mask crops of the clip; frame(i) gives the FrameMasks of position i (the last 160 cached)."""

    def __init__(self, H, W, R):
        self.H, self.W, self.R = H, W, R
        self.O, self.P = [], []
        self.frame = functools.lru_cache(maxsize=160)(self._frame)

    def _frame(self, i) -> FrameMasks:
        return frame_masks(self.O[i], self.P[i], self.H, self.W, self.R)

    def pair(self, i, j) -> tuple:
        return pair_counts(self.frame(i), self.frame(j), self.H, self.W)


def mask_pass(clip: Path, frames, cfg) -> tuple:
    """Read every object and person mask once at the frame size (a missing mask is empty) and count what the selector
    needs. Returns (ClipFeatures, MaskStore)."""
    H, W = image_hw(clip)
    store = MaskStore(H, W, int(round(cfg['r_frac'] * max(H, W))))
    n = len(frames)
    a, area_O, nE, nE_occ, nE_edge = (np.zeros(n, np.int64) for _ in range(5))
    X, U, Si, Sj = ({L: np.full(n, -1, np.int64) for L in cfg['lags']} for _ in range(4))
    for i, f in enumerate(frames):
        store.O.append(crop_of(read_mask(clip / 'object_mask' / f'{f:05d}.png', (H, W))))
        store.P.append(crop_of(read_mask(clip / 'human_mask' / f'{f:05d}.png', (H, W))))
        fm = store.frame(i)
        a[i] = clear_area(fm)
        area_O[i] = int(fm.O.m.sum()) if fm.O is not None else 0
        nE[i], nE_occ[i], nE_edge[i] = outline_counts(fm, H, W, cfg['border_px'])
        for L in cfg['lags']:
            if i - L >= 0:
                X[L][i], U[L][i], Si[L][i], Sj[L][i] = pair_counts(store.frame(i - L), fm, H, W)
    F = ClipFeatures(frames=np.asarray(frames, np.int64), H=H, W=W, a=a, area_O=area_O, nE=nE, nE_occ=nE_occ,
                     nE_edge=nE_edge, X=X, U=U, Si=Si, Sj=Sj)
    return F, store


# ---------------------------------------------------------------------------------------------------- the rest frame B
@dataclass
class Derived:
    a_ref: float             # reference clear area: the a_ref_pct percentile of a
    U_req: float             # unoccluded pixels a pair needs to be known
    v: np.ndarray            # a / a_ref
    e: dict                  # L -> e of the pair (i - L, i), nan where it does not exist
    k: dict                  # L -> the pair is known (enough unoccluded object pixels)
    rho_occ: np.ndarray      # share of the outline next to the person or the frame edge
    rho_edge: np.ndarray     # share of the outline on the frame edge


def derive(F: ClipFeatures, cfg) -> Derived:
    """The thresholds a_ref and U_req, v, the per-lag e and known flags, and the outline shares that B's visibility
    conditions check."""
    a = F.a.astype(float)
    a_ref = float(np.percentile(a, cfg['a_ref_pct'])) if len(a) else 0.0
    U_req = max(float(cfg['u_abs_at_2048']) * (max(F.H, F.W) / 2048.0) ** 2, cfg['rho_known'] * a_ref)
    v = a / max(1.0, a_ref)
    e, k = {}, {}
    for L in cfg['lags']:
        X = F.X[L].astype(float)
        exists = X >= 0
        ee = np.full(F.n, np.nan)
        ee[exists] = X[exists] / np.maximum(1.0, (F.Si[L][exists].astype(float) + F.Sj[L][exists].astype(float)) / 4.0)
        e[L] = ee
        k[L] = exists & (F.U[L].astype(float) >= U_req)
    nE = F.nE.astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho_occ = np.where(nE > 0, F.nE_occ / np.maximum(nE, 1), 1.0)
        rho_edge = np.where(nE > 0, F.nE_edge / np.maximum(nE, 1), 1.0)
    return Derived(a_ref=a_ref, U_req=float(U_req), v=v, e=e, k=k, rho_occ=rho_occ, rho_edge=rho_edge)


def labels(D: Derived, n, cfg) -> np.ndarray:
    """Per position: MOVING if some pair (i - L, i) is known with e > t_move; STILL if not MOVING and every existing
    pair is known with e <= t_still; UNKNOWN if no existing pair is known; UNSURE otherwise."""
    idx = np.arange(n)
    moving = np.zeros(n, bool)
    any_known = np.zeros(n, bool)
    all_quiet = np.ones(n, bool)
    any_exists = np.zeros(n, bool)
    for L in cfg['lags']:
        exists = idx >= L
        known = D.k[L] & exists
        ee = np.nan_to_num(D.e[L], nan=np.inf)
        moving |= known & (ee > cfg['t_move'])
        any_known |= known
        any_exists |= exists
        all_quiet &= ~exists | (known & (ee <= cfg['t_still']))
    lab = np.full(n, UNSURE, np.int8)
    lab[~any_known] = UNKNOWN
    lab[all_quiet & any_exists & any_known & ~moving] = STILL
    lab[moving] = MOVING
    return lab


def segments(lab, cfg) -> list:
    """Still segments (first, last position) with hysteresis: a STILL frame opens or extends one, UNSURE keeps it open,
    and a MOVING frame or more than `gap` UNKNOWN frames in a row close it."""
    out, open_, start, last, n_unknown = [], False, -1, -1, 0
    for i, label in enumerate(lab.tolist()):
        if not open_:
            if label == STILL:
                open_, start, last, n_unknown = True, i, i, 0
        elif label == STILL:
            last, n_unknown = i, 0
        elif label == UNSURE:
            n_unknown = 0
        elif label == UNKNOWN:
            n_unknown += 1
            if n_unknown > cfg['gap']:
                out.append((start, last))
                open_ = False
        else:
            out.append((start, last))
            open_ = False
    if open_:
        out.append((start, last))
    return out


def quiet(D: Derived, L, cfg) -> np.ndarray:
    """q[j]: the pair (j - L, j) exists, is known and has e <= t_still."""
    q = D.k[L] & (np.nan_to_num(D.e[L], nan=np.inf) <= cfg['t_still'])
    q[:L] = False
    return q


def eligible(D: Derived, n, cfg) -> np.ndarray:
    """Positions that can be B: margin <= i <= n - 1 - margin, the pairs (i - L, i) and (i, i + L) of every lag known
    with e <= t_still, and v(i) >= v_floor."""
    ok = D.v >= cfg['v_floor']
    for L in cfg['lags']:
        q = quiet(D, L, cfg)
        back = np.zeros(n, bool)
        back[L:] = q[L:]
        fwd = np.zeros(n, bool)
        fwd[:n - L] = q[L:]
        ok = ok & back & fwd
    m = cfg['margin']
    ok[:m] = False
    ok[max(0, n - 1 - m) + 1:] = False
    return ok


@dataclass
class Scan:
    last_ok: int
    end: str = 'edge'                             # how it ended: 'edge' | 'gap' | 'motion'
    passing: list = field(default_factory=list)   # positions within t_anchor of B, in scan order


def extend_interval(b, step, n, pair_e, cfg) -> Scan:
    """Scan from b in direction step, comparing every frame with b itself so that a slow drift or a hidden move ends the
    interval where it exceeds t_anchor. Unknown frames between two known failures do not reset the hold count."""
    sc = Scan(last_ok=b)
    unk, fails = 0, []
    i = b
    while True:
        i += step
        if i < 0 or i >= n:
            return sc
        e, known = pair_e(b, i)
        if not known:
            unk += 1
            if unk > cfg['gap']:
                sc.end = 'gap'
                return sc
            continue
        unk = 0
        if e > cfg['t_anchor']:
            fails.append(i)
            if len(fails) >= cfg['hold']:
                sc.end = 'motion'
                return sc
            continue
        fails = []
        sc.passing.append(i)
        sc.last_ok = i


def a_windows(b, lo: Scan, hi: Scan, cfg) -> dict:
    """Windows to search A in: 'onset' if the forward scan ended in motion (of b and its passing frames, the w_a nearest
    the motion, ordered from there toward b), and 'release' likewise for the backward scan."""
    out = {}
    if hi.end == 'motion':
        out['onset'] = sorted([b] + list(hi.passing), reverse=True)[:cfg['w_a']]
    if lo.end == 'motion':
        out['release'] = sorted([b] + list(lo.passing))[:cfg['w_a']]
    return out


def search_a(wins, sides, filt, depth_test) -> tuple:
    """(A, window): the first position in the windows ('onset' first) where the hands flagged there pass the depth
    test; (None, None) if there is none."""
    for end in ('onset', 'release'):
        for t in wins.get(end, []):
            sides_on = [s for s in sides if filt is not None and bool(filt[s][t])]
            if depth_test(t, sides_on):
                return t, end
    return None, None


@dataclass
class Candidate:
    pos: int
    a: float
    rho_occ: float
    rho_edge: float
    visible: bool
    lo: Optional[Scan] = None
    hi: Optional[Scan] = None
    margin_ok: bool = False
    A: Optional[int] = None
    a_end: Optional[str] = None

    @property
    def key(self) -> tuple:
        """Ranking: a full margin, then visible, then an A found, then the larger clear area, then the earlier."""
        return (self.margin_ok, self.visible, self.A is not None, self.a, -self.pos)


def case_of(a_end, lo_end, hi_end) -> str:
    """The record's case from the window where A was found (None: no A) and how the backward / forward scans ended."""
    if a_end == 'onset':
        return 'start' if lo_end == 'edge' else 'interior_start'
    if a_end == 'release':
        return 'end' if hi_end == 'edge' else 'interior_end'
    if lo_end == 'edge':
        return 'start'
    if hi_end == 'edge':
        return 'end'
    return 'interior_start'


def decide(F: ClipFeatures, D: Derived, pair_e, cfg, contact, depth_test) -> dict:
    """Choose B and A (as positions) and return dict(B, A, case, tier, flags). contact is {'sides', 'filt': the
    flash-filtered flags per side}, or None when contact is unknown (A is then searched with no hand)."""
    n = F.n
    out = dict(flags=[] if contact is not None else ['contact_unavailable'])
    elig = eligible(D, n, cfg)
    cands = []
    for s, last in segments(labels(D, n, cfg), cfg):
        ii = np.arange(s, last + 1)
        ok = elig[ii]
        if not ok.any():
            continue
        jj = ii[ok]
        jj = jj[np.lexsort((jj, -F.a[jj].astype(float)))]       # a descending, then position ascending
        pick, visible = int(jj[0]), False
        for j in jj[:cfg['max_gate_tries']]:
            if D.rho_occ[int(j)] <= cfg['rho_occ_max'] and D.rho_edge[int(j)] <= cfg['rho_edge_max']:
                pick, visible = int(j), True
                break
        cands.append(Candidate(pos=pick, a=float(F.a[pick]), rho_occ=float(D.rho_occ[pick]),
                               rho_edge=float(D.rho_edge[pick]), visible=visible))
    cands.sort(key=lambda cd: (not cd.visible, -cd.a, cd.pos))
    sides = list(contact['sides']) if contact else []
    filt = contact['filt'] if contact else None
    if cands:
        evaluated = []
        for cd in cands:
            if len(evaluated) >= cfg['max_cand'] or any(e.lo.last_ok <= cd.pos <= e.hi.last_ok for e in evaluated):
                continue
            cd.lo = extend_interval(cd.pos, -1, n, pair_e, cfg)
            cd.hi = extend_interval(cd.pos, +1, n, pair_e, cfg)
            cd.margin_ok = bool(cd.pos - cd.lo.last_ok >= cfg['margin'] and cd.hi.last_ok - cd.pos >= cfg['margin'])
            cd.A, cd.a_end = search_a(a_windows(cd.pos, cd.lo, cd.hi, cfg), sides, filt, depth_test)
            evaluated.append(cd)
        chosen = max(evaluated, key=lambda cd: cd.key)
        if not chosen.margin_ok:
            out['flags'].append('short_rest')
        if chosen.rho_occ > cfg['rho_occ_max']:
            out['flags'].append('b_occluded')
        if chosen.rho_edge > cfg['rho_edge_max']:
            out['flags'].append('b_truncated')
        tier = (1 if chosen.A is not None else 2) if chosen.margin_ok and chosen.visible else 3
        if chosen.A is None:
            out['flags'].append('a_null')
        out.update(case=case_of(chosen.a_end, chosen.lo.end, chosen.hi.end), B=chosen.pos, A=chosen.A, tier=tier)
        return out
    # no still frame anywhere: B = the largest object mask (ties: earliest), no A
    area = np.asarray(F.area_O, dtype=float)
    if area.size == 0 or float(area.max()) <= 0.0:
        out.update(B=None, A=None, case='none', tier=None)
        return out
    b = int(np.argmax(area))
    out['flags'].append('largest_mask')
    vals = [float(D.e[L][j]) for L in cfg['lags'] for j in (b, b + L) if L <= j < n and D.k[L][j]]
    if len(vals) >= 2 and max(vals) > cfg['t_move']:
        out['flags'].append('b_moving')
    out.update(B=b, A=None, case='start', tier=4)
    return out


# ---------------------------------------------------------------------------------------------------- depth overlap
def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


class DepthReader:
    """Anchored depth samples of a frame: the object pixels away from the person and, per hand, the pixels of its
    visible vertices (front-most, inside the person mask, outside the object). crops(i) returns the (object, person)
    crops of position i at the frame size."""

    def __init__(self, work: Path, frames, hw, crops):
        clip = work / 'clip'
        self.depth_dir, self.frames, self.crops = clip / 'moge3_depth', frames, crops
        self.H, self.W = hw
        self.r = int(round(PERSON_DILATE_AT_1440 * max(self.H, self.W) / 1440.0))
        anchor = json.loads((work / 'object' / 'depth_anchor.json').read_text())
        self.dz = {int(k): float(v) for k, v in anchor['dz_smooth'].items()}
        img_h, img_w = image_hw(clip)
        body = np.load(clip / 'body_sam3d.npz')
        self.row_of = {int(x): i for i, x in enumerate(body['frame'])}
        self.body_ok = body['valid'].astype(bool)
        self.K = np.asarray(body['K'], float)
        self.V = body['verts_cam']
        self.faces = np.asarray(body['faces'], np.int64)
        self.sx, self.sy = self.W / float(img_w), self.H / float(img_h)
        self.hands = hand_vertices()

    def clip_roi(self, roi, p) -> list:
        y0, y1, x0, x1 = roi
        return [max(0, y0 - p), min(self.H, y1 + p), max(0, x0 - p), min(self.W, x1 + p)]

    def dilated_person(self, P, roi) -> np.ndarray:
        """The person mask dilated by r on roi (read with an r margin so the dilation is exact at the roi edge)."""
        big = self.clip_roi(roi, self.r + 1)
        p = region(P, big).astype(np.uint8)
        d = cv2.dilate(p, disk(self.r)) > 0 if self.r > 0 else p > 0
        y0, x0 = roi[0] - big[0], roi[2] - big[2]
        return d[y0:y0 + roi[1] - roi[0], x0:x0 + roi[3] - roi[2]]

    def stats(self, i) -> dict:
        """Depth samples at position i: dict(obj=..., hand={side: ...}), each a float32 array or None."""
        f = int(self.frames[i])
        st = dict(obj=None, hand={s: None for s in self.hands})
        if f not in self.dz:
            return st
        Oc, Pc = self.crops(i)
        hand_px, hroi = {}, None
        row = self.row_of.get(f)
        if row is not None and self.body_ok[row]:
            V = self.V[row].astype(np.float64)
            ok = V[:, 2] > 1e-3
            u = np.full(len(V), -1)
            v = np.full(len(V), -1)
            u[ok] = np.round((self.K[0, 0] * V[ok, 0] / V[ok, 2] + self.K[0, 2]) * self.sx).astype(int)
            v[ok] = np.round((self.K[1, 1] * V[ok, 1] / V[ok, 2] + self.K[1, 2]) * self.sy).astype(int)
            inb = ok & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
            hand_idx = np.concatenate([idx[inb[idx]] for idx in self.hands.values()])
            if len(hand_idx):                  # the window around the hands
                hroi = self.clip_roi([int(v[hand_idx].min()), int(v[hand_idx].max()) + 1,
                                      int(u[hand_idx].min()), int(u[hand_idx].max()) + 1], 3)
                zb = front_z(V, self.faces, self.K, self.sx, self.sy, (hroi[1] - hroi[0], hroi[3] - hroi[2]),
                             x0=hroi[2], y0=hroi[0])
                person, obj = region(Pc, hroi), region(Oc, hroi)
                for s, idx in self.hands.items():
                    idx = idx[inb[idx]]
                    uu, vv, zz = u[idx] - hroi[2], v[idx] - hroi[0], V[idx, 2]
                    vis = (zz <= zb[vv, uu] + VIS_TOL) & person[vv, uu] & ~obj[vv, uu]
                    hand_px[s] = (vv[vis] + hroi[0], uu[vis] + hroi[2])
        oroi = None
        if Oc is not None:
            oroi = self.clip_roi(Oc.roi, self.r + 2)
            clear = region(Oc, oroi) & ~self.dilated_person(Pc, oroi)
            clear_eroded = cv2.erode(clear.astype(np.uint8), disk(OBJECT_ERODE)) > 0
        rois = [x for x in (oroi, hroi) if x is not None]
        if not rois:
            return st
        y0, y1 = min(x[0] for x in rois), max(x[1] for x in rois)
        D = np.load(self.depth_dir / f'{f:05d}.npy', mmap_mode='r')
        depth = np.array(D[y0:y1], dtype=np.float64) - self.dz[f]
        good = (depth >= DEPTH_VALID[0]) & (depth <= DEPTH_VALID[1]) & np.isfinite(depth)
        if oroi is not None:
            sl = (slice(oroi[0] - y0, oroi[1] - y0), slice(oroi[2], oroi[3]))
            dd, gg = depth[sl], good[sl]
            use = clear_eroded & gg
            if use.sum() < OVERLAP_MIN_SAMPLES:
                use = clear & gg
            vals = dd[use]
            if vals.size >= OVERLAP_MIN_SAMPLES:
                st['obj'] = vals.astype(np.float32)
        for s, (vv, uu) in hand_px.items():
            st['hand'][s] = depth[vv - y0, uu][good[vv - y0, uu]].astype(np.float32)
        return st


def overlap(st, sides_on) -> bool:
    """Depth-overlap test: the pooled samples of the hands sides_on and the object's samples, at least
    OVERLAP_MIN_SAMPLES each, overlap in [min, max] depth."""
    if st['obj'] is None:
        return False
    samples = [st['hand'][s] for s in sides_on if st['hand'].get(s) is not None and len(st['hand'][s])]
    if not samples:
        return False
    h, zo = np.concatenate(samples), st['obj']
    if h.size < OVERLAP_MIN_SAMPLES:
        return False
    return bool(max(float(h.min()), float(zo.min())) <= min(float(h.max()), float(zo.max())))


def overlap_tester(work: Path, frames):
    """The depth-overlap test as test(position, sides in contact), reading each frame's masks from disk; the IoU
    fallback searches its contact frame with it."""
    clip = work / 'clip'
    hw = image_hw(clip)

    def crops(i):
        f = int(frames[i])
        return (crop_of(read_mask(clip / 'object_mask' / f'{f:05d}.png', hw)),
                crop_of(read_mask(clip / 'human_mask' / f'{f:05d}.png', hw)))
    reader = DepthReader(work, frames, hw, crops)
    return lambda i, sides_on: overlap(reader.stats(i), sides_on)


# ---------------------------------------------------------------------------------------------------- the step
def select(work: Path) -> dict:
    """Write object/init_frames.json with A, B, case, tier, flags and frame_rule: the selector's B with the A of its
    search; without an A, the overlap frame as both A and B; failing that, the selector's B alone."""
    clip = work / 'clip'
    frames = clip_frames(clip)
    cfg = config.INIT_FRAMES
    F, store = mask_pass(clip, frames, cfg)
    try:
        on, _ = contact_flags(work, frames)
        contact = dict(sides=list(SIDES), filt={s: flash_filter(on[s]) for s in SIDES})
    except NoGateFrame as ex:
        print(f'init frames: {ex}: no frame is in contact', flush=True)
        on, contact = {s: np.zeros(len(frames), bool) for s in SIDES}, None
    reader = DepthReader(work, frames, (F.H, F.W), lambda i: (store.O[i], store.P[i]))
    cache = {}

    def depth_test(i, sides_on):
        if i not in cache:
            cache[i] = reader.stats(i)
        return overlap(cache[i], sides_on)

    D = derive(F, cfg)

    def pair_e(b, i):
        X, U, Si, Sj = store.pair(b, i)
        return e_of(X, Si, Sj), bool(U >= D.U_req)

    decision = decide(F, D, pair_e, cfg, contact, depth_test)
    cache.clear()
    flags = list(decision['flags'])
    frame = lambda i: None if i is None else int(F.frames[i])  # noqa: E731
    if decision['case'] == 'none':
        A = B = frame_rule = None
        case = 'none'
    elif decision['A'] is not None:            # the selector's B with the A of its search
        A, B, case, frame_rule = frame(decision['A']), frame(decision['B']), decision['case'], 'rest_interval'
    else:                                      # no A: the overlap frame as both A and B
        pos = {int(f): i for i, f in enumerate(F.frames)}
        areas_of = lambda fl: [int(F.area_O[pos[int(f)]]) for f in fl]  # noqa: E731
        ov = largest_overlap_frame(F.frames, list(SIDES), on, areas_of,
                                   lambda i, sides_on: overlap(reader.stats(i), sides_on))
        if ov['B'] is not None:
            A = B = ov['B']
            case, frame_rule = 'start', 'overlap_frame'
            flags.append('overlap_frame')
        else:
            A, B, case, frame_rule = None, frame(decision['B']), decision['case'], 'b_only'
            flags.append('no_overlap_frame')
            if decision['tier'] == 4:          # no still frame: the largest object mask among the contact frames
                b_contact = largest_contact_frame(F.frames, list(SIDES), on, areas_of)
                if b_contact is None:
                    flags.append('no_contact_frame')
                else:
                    B = b_contact
    if A is not None:
        flags = [x for x in flags if x != 'a_null']
    record = dict(A=A, B=B, case=case, tier=decision['tier'], flags=flags, frame_rule=frame_rule)
    (work / 'object' / 'init_frames.json').write_text(json.dumps(record, indent=1))
    print(f'init frames: tier {record["tier"]} case {case} {frame_rule}: B {B} A {A} flags {flags}', flush=True)
    if case == 'none':
        raise SystemExit('init frames: no frame shows the object (every object mask is empty)')
    return record
