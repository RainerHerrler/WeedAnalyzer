import numpy as np


def regression(truth, prediction):
    a, b = np.asarray(truth, float), np.asarray(prediction, float)
    if a.shape != b.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Paired finite observations required')
    e = b-a
    return dict(n=int(a.size), mae=float(abs(e).mean()), rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()))


def confusion(truth, pred, classes=5):
    valid = truth != 255
    return np.bincount((truth[valid]*classes+pred[valid]).ravel(), minlength=classes**2).reshape(classes, classes)


def segmentation(cm):
    cm = np.asarray(cm, float)
    tp, gt, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    div = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)
    iou = div(tp, gt+predicted-tp)
    clean = lambda x: [float(v) if np.isfinite(v) else None for v in x]
    return dict(iou=clean(iou), mean_iou=float(np.nanmean(iou)), dice=clean(div(2*tp, gt+predicted)),
                precision=clean(div(tp, predicted)), recall=clean(div(tp, gt)), confusion=cm.astype(int).tolist())


def ece(confidence, correct, bins=15):
    confidence, correct = np.asarray(confidence), np.asarray(correct)
    if not len(confidence):
        return None
    result = 0.
    for lo, hi in zip(np.linspace(0, 1, bins+1)[:-1], np.linspace(0, 1, bins+1)[1:]):
        select = (confidence >= lo) & ((confidence < hi) if hi < 1 else (confidence <= hi))
        if select.any():
            result += select.mean()*abs(confidence[select].mean()-correct[select].mean())
    return float(result)
