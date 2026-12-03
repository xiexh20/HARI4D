"""Hand-object contact from HOI-DETR: match its boxes to our object mask and to the body's hands, flag per hand and
frame whether the hand touches the object, and find the contact frames the object initialization searches."""
import json
from pathlib import Path

import cv2
import numpy as np

from hari4d import config

SIDES = ('R', 'L')
MASK_THRESHOLD = 127      # a mask pixel is set when its 8-bit gray value is above this
MIN_JOINT_Z = 0.05        # m: a body frame is usable when every joint is this far in front of the camera
OBJECT_COVER = 0.5        # a linked object box must hold at least this share of our object mask
FLASH_MIN_ON = 10         # flash filter (frames): shorter contact runs are dropped,
FLASH_FILL_OFF = 10       # then shorter gaps between two runs are filled


class NoGateFrame(ValueError):
    """No HOI-DETR frame has a usable body, so contact is unknown on every frame."""


def clip_frames(clip: Path) -> list:
    return sorted(int(p.stem) for p in (clip / 'rgb').glob('*.jpg'))


def image_hw(clip: Path) -> list:
    return json.loads((clip / 'camera.json').read_text())['hw']


def read_mask(path, hw=None):
    """Read a mask image as a bool array, nearest-resized to hw = (H, W) if given; None if it cannot be read."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    if hw is not None and gray.shape[:2] != (int(hw[0]), int(hw[1])):
        gray = cv2.resize(gray, (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_NEAREST)
    return gray > MASK_THRESHOLD


def hand_joints(side: str) -> list:
    """The 21 MHR-70 joint ids of one hand in MANO order: the wrist, then the four joints of each finger, reversed."""
    base, wrist = {'R': (21, 41), 'L': (42, 62)}[side]
    return [wrist] + [base + 4 * f + k for f in range(5) for k in (3, 2, 1, 0)]


# ---------------------------------------------------------------------------------------------------- association
def mask_box(m) -> tuple:
    """Bounding box (x0, y0, x1, y1) of the mask with x1, y1 exclusive; all zeros for an empty mask."""
    if not int(m.sum()):
        return (0, 0, 0, 0)
    ys, xs = np.where(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def box_overlap(box, m, mbox, npx) -> tuple:
    """Overlap of a box (in mask pixels) with the mask m: (IoU with the mask's bounding box mbox, share of the mask's
    npx pixels inside the box, share of the box covered by the mask)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    H, W = m.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0 or npx == 0:
        return 0.0, 0.0, 0.0
    inter = int(m[y0:y1, x0:x1].sum())
    area = (x1 - x0) * (y1 - y0)
    bx0, by0, bx1, by1 = mbox
    ib = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
    union = area + (bx1 - bx0) * (by1 - by0) - ib
    return ib / max(union, 1), inter / npx, inter / area


def assoc_row(r: dict, m, scale: tuple) -> dict:
    """One row of hoidetr_assoc.json: HOI-DETR's record r of a frame scored against that frame's object mask m. scale is
    (sx, sy), detector pixels per mask pixel."""
    sx, sy = scale
    npx = int(m.sum())
    mbox = mask_box(m)
    firsts = []
    for first in r['firsts']:
        b = first['box']
        iou, cov, prec = box_overlap([b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy], m, mbox, npx)
        firsts.append(dict(box=[float(x) for x in b], score=float(first['score']), iou=iou, cov=cov, prec=prec))
    return dict(frame=int(r['frame']), index=int(r['index']), ok=True,
                n_hands=len(r['hands']), n_first=len(r['firsts']), mask_px=npx, mask_box=list(mbox),
                hands=[dict(box=[float(x) for x in h['box']], score=float(h['score'])) for h in r['hands']],
                firsts=firsts,
                links=[dict(hand=int(k['hand']), first=int(k['first']), prob=float(k['prob']), inter=bool(k['inter']))
                       for k in r['links']])


def associate(work: Path) -> None:
    """Write object/hoidetr_assoc.json (HOI-DETR's boxes scored against our object masks) and object/body_joints.npz
    (the SAM 3D Body joints the contact gate reads; a frame is valid only if every joint is in front of the camera)."""
    clip, out = work / 'clip', work / 'object'
    out.mkdir(parents=True, exist_ok=True)
    rows, scales, sizes = [], set(), set()
    for r in json.loads((clip / 'hoidetr.json').read_text())['frames']:
        frame = int(r['frame'])
        m = read_mask(clip / 'object_mask' / f'{frame:05d}.png') if r.get('ok') else None
        if m is None:
            why = 'no mask' if r.get('ok') else r.get('why', 'raw detection not ok')
            rows.append(dict(frame=frame, index=int(r['index']), ok=False, why=why))
            continue
        sizes.add(m.shape)
        scale = (int(r['img_w']) / m.shape[1], int(r['img_h']) / m.shape[0])
        scales.add(scale)
        rows.append(assoc_row(r, m, scale))
    hw = image_hw(clip)
    if not scales:
        raise SystemExit('HOI-DETR: no frame has both a detection and an object mask')
    if sizes != {tuple(hw)}:
        raise SystemExit(f'object masks of size {sorted(sizes)}, frames of size {hw}')
    if len(scales) != 1 or len(set(next(iter(scales)))) != 1:
        raise SystemExit(f'HOI-DETR image / mask scale is not one number for the clip: {sorted(scales)}')
    ids = [r['frame'] for r in rows]
    steps = sorted({b - a for a, b in zip(ids[:-1], ids[1:])})
    meta = dict(stride=steps[0] if steps else None, n=len(rows), scale=next(iter(scales))[0],
                n_ok=sum(bool(r['ok']) for r in rows), mask=dict(hw=list(next(iter(sizes)))))
    (out / 'hoidetr_assoc.json').write_text(json.dumps(dict(meta=meta, frames=rows)))

    body = np.load(clip / 'body_sam3d.npz')
    J = body['joints_cam']
    in_front = np.isfinite(J).all(axis=(1, 2)) & (J[..., 2] > MIN_JOINT_Z).all(axis=1)
    valid = body['valid'].astype(bool) & in_front
    np.savez_compressed(out / 'body_joints.npz', frame=body['frame'].astype(np.int64), valid=valid, joints_cam=J,
                        K_pred=np.asarray(body['K'], np.float64))
    print(f'HOI-DETR association: {meta["n"]} frames, {meta["n_ok"]} with detections, scale {meta["scale"]}, '
          f'body valid on {int(valid.sum())}', flush=True)


# ---------------------------------------------------------------------------------------------------- contact gate
def box_iou(a, b) -> float:
    """IoU of two boxes, with the union floored at one pixel."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1)


def joint_boxes(J, K, S) -> dict:
    """Box [x0, y0, x1, y1] of each hand's 21 joints in J (70, 3), projected with K and scaled by S to detector px."""
    out = {}
    for s in SIDES:
        p = (K @ J[hand_joints(s)].T).T
        p = p[:, :2] / p[:, 2:3]
        out[s] = [p[:, 0].min() * S, p[:, 1].min() * S, p[:, 0].max() * S, p[:, 1].max() * S]
    return out


def assign_hands(hands, jb) -> dict:
    """Match each side to the detected hand box its joint box overlaps most: greedy by IoU (ties by side, then box), one
    side per box, never on zero overlap. Returns {side: index into hands}."""
    got, used = {}, set()
    for v, s, i in sorted([(-box_iou(jb[s], h['box']), s, i) for s in SIDES for i, h in enumerate(hands)]):
        if v >= 0 or s in got or i in used:
            continue
        got[s] = i
        used.add(i)
    return got


def hand_meets_object(hand_box, mbox, hand_gap, S, H, W) -> bool:
    """Whether the gap between the hand box (moved to mask pixels, clipped to the H x W mask) and the mask box is at
    most hand_gap * sqrt(hand box area) pixels; the gap is 0 when the boxes touch."""
    x0, y0, x1, y1 = [int(round(c / S)) for c in hand_box]
    hb = [max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)]
    M = [int(v) for v in mbox]
    dx = max(0, max(hb[0], M[0]) - min(hb[2], M[2]))
    dy = max(0, max(hb[1], M[1]) - min(hb[3], M[3]))
    area = max(0, hb[2] - hb[0]) * max(0, hb[3] - hb[1])
    return float(np.hypot(dx, dy)) <= hand_gap * float(np.sqrt(max(area, 1)))


def row_flags(row, got, rule, S, H, W) -> dict:
    """Contact per side for one association row: the hand has an interaction link to a first-object box that is our
    object (covers our mask, overlaps its box), and the hand box meets the mask box."""
    out = {}
    for s in SIDES:
        on = got.get(s) is not None and any(
            k['inter'] and row['firsts'][k['first']]['cov'] >= OBJECT_COVER
            and row['firsts'][k['first']]['iou'] >= rule['min_iou']
            for k in row['links'] if k['hand'] == got[s])
        out[s] = on and hand_meets_object(row['hands'][got[s]]['box'], row['mask_box'], rule['hand_gap'], S, H, W)
    return out


def gate(assoc: dict, joints: dict, rule=config.HOIDETR_RULE) -> dict:
    """Contact {frame: {side: bool}} on every association row that is ok and has a valid body. joints holds the arrays
    frame, valid, joints_cam (MHR-70, camera frame) and K_pred of body_joints.npz."""
    S = assoc['meta']['scale']
    H, W = (int(v) for v in assoc['meta']['mask']['hw'])
    J, K = joints['joints_cam'], joints['K_pred']
    row_of = {int(f): i for i, f in enumerate(joints['frame'].astype(int)) if joints['valid'][i]}
    out = {}
    for r in assoc['frames']:
        if r.get('ok') and r['frame'] in row_of:
            got = assign_hands(r['hands'], joint_boxes(J[row_of[r['frame']]], K, S))
            out[r['frame']] = row_flags(r, got, rule, S, H, W)
    return out


def runs(b) -> list:
    """(start, end) positions, both inclusive, of the True runs of a bool array."""
    b = np.asarray(b, bool)
    if not b.any():
        return []
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def time_filter(on, rule) -> np.ndarray:
    """One hand's flags with gaps of at most fill_off_max frames between two contact runs filled, then runs of at most
    drop_on_max frames dropped."""
    out = np.asarray(on, bool).copy()
    r = runs(out)
    for (_, b0), (a1, _) in zip(r[:-1], r[1:]):
        if a1 - b0 - 1 <= rule['fill_off_max']:
            out[b0 + 1:a1] = True
    for a, e in runs(out):
        if e - a + 1 <= rule['drop_on_max']:
            out[a:e + 1] = False
    return out


def flags(assoc: dict, joints: dict, frames, rule=config.HOIDETR_RULE) -> tuple:
    """Contact flags per side at `frames`, and the gate's frames. Each frame of the body file takes the flags of its
    nearest gate frame (ties to the earlier) and the time filter runs on that axis. NoGateFrame if there is none."""
    gated = gate(assoc, joints, rule)
    if not gated:
        raise NoGateFrame('no HOI-DETR frame has a valid body: contact is unknown')
    gate_frames = np.array(sorted(gated))
    axis = np.unique(joints['frame'].astype(int))
    pos = {int(f): i for i, f in enumerate(axis)}
    want = [int(f) for f in np.asarray(frames).reshape(-1)]
    missing = sorted({f for f in want if f not in pos})
    if missing:
        raise SystemExit(f'frames {missing[:5]} have no row in the body joints ({len(axis)} rows)')
    near = gate_frames[np.abs(gate_frames[None] - axis[:, None]).argmin(1)]
    idx = np.array([pos[f] for f in want], np.int64)
    return {s: time_filter(np.array([bool(gated[int(f)][s]) for f in near]), rule)[idx] for s in SIDES}, gate_frames


def contact_flags(work: Path, frames) -> tuple:
    """The clip's contact flags (see flags), from object/hoidetr_assoc.json and object/body_joints.npz."""
    assoc = json.loads((work / 'object' / 'hoidetr_assoc.json').read_text())
    joints = dict(np.load(work / 'object' / 'body_joints.npz'))
    return flags(assoc, joints, frames)


def raw_contact_flags(work: Path, frames) -> tuple:
    """(sides, {side: contact flag per frame}) before the flash filter."""
    return list(SIDES), contact_flags(work, frames)[0]


def flash_filter(on, min_on=FLASH_MIN_ON, fill_off=FLASH_FILL_OFF) -> np.ndarray:
    """Contact runs shorter than min_on frames dropped, then gaps shorter than fill_off between two runs filled."""
    out = np.asarray(on, bool).copy()
    for a, b in runs(out):
        if b - a + 1 < min_on:
            out[a:b + 1] = False
    r = runs(out)
    for (_, b0), (a1, _) in zip(r[:-1], r[1:]):
        if a1 - b0 - 1 < fill_off:
            out[b0 + 1:a1] = True
    return out


# ---------------------------------------------------------------------------------------------------- contact frames
def mask_areas(clip: Path, frames, hw) -> list:
    """Object mask pixel count per frame, read at hw (0 when the mask is missing)."""
    out = []
    for f in frames:
        m = read_mask(clip / 'object_mask' / f'{int(f):05d}.png', hw)
        out.append(0 if m is None else int(m.sum()))
    return out


def largest_contact_frame(frames, sides, on, areas_of):
    """The frame with the largest object mask among those where a hand is in contact (ties to the earliest), or None.
    areas_of(frames) returns the mask areas."""
    cand = [f for i, f in enumerate(frames) if any(bool(on[s][i]) for s in sides)]
    best = None
    for f, a in zip(cand, areas_of(cand)):
        if best is None or a > best[1] or (a == best[1] and f < best[0]):
            best = (int(f), int(a))
    return None if best is None else best[0]


def largest_overlap_frame(frames, sides, on, areas_of, test) -> dict:
    """The overlap frame: of the frames where a hand is in contact, by decreasing mask area (ties to the earliest), the
    first where test(position, sides in contact) holds, e.g. the depth-overlap test of frames.overlap_tester.
    Returns dict(B, pos, mask_px, sides, n_contact_frames, n_tested); B is None if no frame passes."""
    pos = [i for i in range(len(frames)) if any(bool(on[s][i]) for s in sides)]
    out = dict(B=None, pos=None, mask_px=None, sides=None, n_contact_frames=len(pos), n_tested=0)
    if not pos:
        return out
    area = [int(x) for x in areas_of([int(frames[i]) for i in pos])]
    for k in sorted(range(len(pos)), key=lambda k: (-area[k], int(frames[pos[k]]))):
        i = pos[k]
        sides_on = [s for s in sides if bool(on[s][i])]
        out['n_tested'] += 1
        if test(i, sides_on):
            out.update(B=int(frames[i]), pos=int(i), mask_px=area[k], sides=sides_on)
            return out
    return out
