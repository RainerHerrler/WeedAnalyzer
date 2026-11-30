"""COCO bbox/segm AP and thresholded class-aware one-to-one matching."""
import numpy as np
import torch
from torchvision.ops import box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def match(pred, target, threshold=.5):
    scores = pred['scores'].detach().cpu()
    boxes, labels = pred['boxes'].detach().cpu(), pred['labels'].detach().cpu()
    gt_boxes, gt_labels = target['boxes'].cpu(), target['labels'].cpu()
    ious = box_iou(boxes, gt_boxes)
    used, correct = set(), np.zeros(len(scores), bool)
    for i in scores.argsort(descending=True).tolist():
        candidates = [j for j in range(len(gt_labels)) if j not in used and labels[i] == gt_labels[j] and ious[i, j] >= threshold]
        if candidates:
            j = max(candidates, key=lambda j: float(ious[i, j])); used.add(j); correct[i] = True
    return correct


def summarize(predictions, targets, score_threshold=.5, instance=False):
    metric = MeanAveragePrecision(iou_type=('bbox', 'segm') if instance else 'bbox', class_metrics=True)
    preds, truths = [], []
    tp, fp, fn, errors, scores_all, correct_all = 0, 0, 0, [], [], []
    for pred, target in zip(predictions, targets):
        p = {k: v.cpu() for k, v in pred.items() if k in ['boxes', 'labels', 'scores', 'masks']}
        t = {k: v.cpu() for k, v in target.items() if k in ['boxes', 'labels', 'masks', 'iscrowd', 'area']}
        if instance:
            p['masks'] = p['masks'][:, 0] >= .5; t['masks'] = t['masks'].bool()
        preds.append(p); truths.append(t)
        correct = match(p, t); selected = p['scores'].numpy() >= score_threshold
        hits = int(correct[selected].sum())
        tp += hits; fp += int(selected.sum())-hits; fn += len(t['boxes'])-hits
        errors.append(int(selected.sum())-len(t['boxes']))
        scores_all.extend(p['scores'].tolist()); correct_all.extend(correct.tolist())
    metric.update(preds, truths)
    ap = metric.compute()
    clean = lambda value: value.tolist() if value.ndim else float(value)
    from weedanalyzer.evaluation.metrics import ece
    return dict(coco={k: clean(v) for k, v in ap.items()}, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None, count_mae=float(np.abs(errors).mean()),
                count_bias=float(np.mean(errors)), score_ece=ece(scores_all, correct_all),
                score_ece_definition='All predictions matched class-wise at IoU .5; not COCO AP',
                score_threshold=score_threshold)
