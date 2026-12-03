"""HOI-DETR (Co-DETR, ViT-L) on every frame: hand, first- and second-object boxes and hand x first-object contact links.

python -m hari4d.preprocess.hoidetr WORK  ->  WORK/clip/hoidetr.json
"""
import json
import sys
from pathlib import Path

from hari4d import config

MODEL_CONFIG = 'projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_with_relation_only_all_losses_custom.py'
CHECKPOINT = 'checkpoints/epoch_5.pth'
CLASSES = ['hand', 'firstobject', 'secondobject']
SCORE_THR, NMS_IOU = 0.3, 0.5
DEVICE = 'cuda:0'
MEM_CAP_GB = 8.0  # cap of the torch allocator on the shared GPU


class SizeTap:
    """Wraps the test pipeline to remember the (h, w) of the last decoded image."""

    def __init__(self, pipe):
        self.pipe, self.hw = pipe, None

    def __call__(self, results):
        data = self.pipe(results)
        self.hw = [int(v) for v in data['img_metas'][0].data['ori_shape'][:2]]
        return data


def main(work: Path):
    clip = work / 'clip'
    frames = sorted(int(p.stem) for p in (clip / 'rgb').glob('*.jpg'))
    repo = str(config.HOIDETR_REPO)
    sys.path[:0] = [repo + '/demo', repo]  # first on the path: demo/helpers.py, HOI-DETR's mmdet fork and `projects`
    import mmcv  # HOI-DETR's mmcv 1.x and mmdet fork must load before torch
    import mmdet
    import torch
    from mmdet.apis import init_detector
    from mmdet.datasets.pipelines import Compose
    import projects  # registers the Co-DETR modules
    from helpers import call_interaction, find_interaction_branch, run_inference

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, MEM_CAP_GB * 1024 ** 3 / total), 0)
    model = init_detector(f'{repo}/{MODEL_CONFIG}', f'{repo}/{CHECKPOINT}', device=DEVICE)
    model.eval()
    pipe = SizeTap(Compose(model.cfg.data.test.pipeline))
    branch = find_interaction_branch(model.query_head)

    def boxes(dets):
        return [dict(box=[float(v) for v in d['box']], score=float(d['score'])) for d in dets]

    rows = []
    for i, fr in enumerate(frames):
        row = dict(index=i, frame=fr)
        try:
            dets, emb = run_inference(model, pipe, str(clip / 'rgb' / f'{fr:05d}.jpg'), device=DEVICE,
                                      class_names=CLASSES, score_thr=SCORE_THR, nms_iou=NMS_IOU)
        except Exception as e:
            print(f'frame {fr}: {e}', flush=True)
            rows.append(dict(row, ok=False, why=str(e)))
            continue
        hands = [d for d in dets if d['class_id'] == 0]
        firsts = [d for d in dets if d['class_id'] == 1]
        seconds = [d for d in dets if d['class_id'] == 2]
        links = []
        for hi, hd in enumerate(hands):
            for fi, fd in enumerate(firsts):
                inter, prob = call_interaction(branch, emb[hd['query_idx']], emb[fd['query_idx']])
                links.append(dict(hand=hi, first=fi, prob=float(prob), inter=bool(inter)))
        h, w = pipe.hw
        rows.append(dict(row, img_w=w, img_h=h, ok=True, hands=boxes(hands), firsts=boxes(firsts),
                         seconds=boxes(seconds), links=links))
    with open(clip / 'hoidetr.json', 'w') as f:
        json.dump(dict(frames=rows), f)
    print(f'{sum(r["ok"] for r in rows)}/{len(rows)} frames ok', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
