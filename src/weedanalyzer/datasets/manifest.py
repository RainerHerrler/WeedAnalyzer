"""Versioned JSONL manifest. Absent supervision stays absent (None)."""
import json
import os
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from weedanalyzer.utils.io import read_rgb, read_mask, sha256, write_json
from weedanalyzer.utils.parallel import ordered_jobs

CLASS_NAMES = ['soil', 'weed', 'crop', 'trunk', 'obstacle']
IGNORE = 255


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty manifest')
    return rows


def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _inspection_key(row):
    files = [row['image']]
    files += [row[k] for k in ['mask', 'roi'] if row.get(k)]
    files += [o['mask'] for o in row.get('objects') or [] if o.get('mask')]
    stamps = [(str(p), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in files]
    return (tuple(stamps), json.dumps(row.get('objects'), sort_keys=True))


def _inspect_row(r):
    image = read_rgb(r['image'])
    h, w = image.shape[:2]
    pixels = np.zeros(5, dtype=np.int64)
    if r.get('mask'):
        m = read_mask(r['mask'])
        histogram = np.bincount(m.ravel(), minlength=256)
        if m.shape != (h, w) or not set(np.flatnonzero(histogram)).issubset({0, 1, 2, 3, 4, 255}):
            raise ValueError('Mask shape or class IDs invalid')
        pixels += histogram[:5]
    if r.get('roi'):
        roi = read_mask(r['roi'])
        if roi.shape != (h, w) or not (roi > 0).any():
            raise ValueError('Empty/mismatched ground ROI')
    for obj in r.get('objects') or []:
        x1, y1, x2, y2 = obj['bbox']
        if not np.isfinite([x1, y1, x2, y2]).all() or not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h or obj['label'] < 1 or int(obj['label']) != obj['label']:
            raise ValueError(f'Invalid object {obj}')
        if obj.get('mask'):
            mask = read_mask(obj['mask'])
            if mask.shape != (h, w) or not mask.any():
                raise ValueError('Instance mask shape mismatch')
    return sha256(r['image']), h, w, pixels.tolist()


def validate(rows, workers=1, cache=None):
    rows = list(rows)
    ids, group_splits = set(), {}
    for r in rows:
        if r['image_id'] in ids:
            raise ValueError('Duplicate image_id')
        ids.add(r['image_id'])
        if not r.get('group') or not r.get('license'):
            raise ValueError('Acquisition/plot group and license required')
        split = r.get('split')
        if r['group'] in group_splits and group_splits[r['group']] != split:
            raise ValueError('Acquisition group leaks across splits')
        group_splits[r['group']] = split
    inspections = [None]*len(rows)
    missing, keys = [], {}
    for index, row in enumerate(rows):
        key = _inspection_key(row) if cache is not None else None
        if cache is not None and key in cache:
            inspections[index] = cache[key]
        else:
            missing.append(index)
            keys[index] = key
    jobs = [rows[i] for i in missing]
    for index, info in zip(missing, ordered_jobs(_inspect_row, jobs, workers, 'Image/annotation validation')):
        inspections[index] = info
        if cache is not None:
            cache[keys[index]] = info
    hashes, resolutions = {}, set()
    class_pixels = np.zeros(5, dtype=np.int64)
    for row, (digest, h, w, pixels) in zip(rows, inspections):
        split = row.get('split')
        if digest in hashes and hashes[digest] != split:
            raise ValueError('Identical image across splits')
        hashes[digest] = split
        resolutions.add((h, w))
        class_pixels += pixels
    return {'images': len(rows), 'groups': len(group_splits), 'classes': CLASS_NAMES,
            'licenses': sorted({r['license'] for r in rows}),
            'splits': {s: sum(r.get('split') == s for r in rows) for s in ['train', 'val', 'calibration', 'test']},
            'segmentation_images': sum(bool(r.get('mask')) for r in rows),
            'detection_images': sum(r.get('objects') is not None for r in rows),
            'class_pixels': {str(k):int(v) for k,v in enumerate(class_pixels)},
            'resolutions': sorted(resolutions)}


def split_groups(rows, seed=42, test_sites=None, workers=1, cache=None):
    """All related crops, flights at same plot and sequences must share group upstream."""
    cache = {} if cache is None else cache
    validate(rows, workers=workers, cache=cache)
    groups = np.array([r['group'] for r in rows])
    idx = np.arange(len(rows))
    if test_sites:
        test = np.array([i for i, r in enumerate(rows) if r.get('site') in test_sites], dtype=int)
        rest = np.setdiff1d(idx, test)
        if not len(test):
            raise ValueError('Requested test sites absent')
        if set(groups[rest]) & set(groups[test]):
            raise ValueError('Test site shares acquisition group with development data')
    else:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(idx, groups=groups))
        rest, test = idx[a], idx[b]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+1).split(rest, groups=groups[rest]))
    train, held = rest[a], rest[b]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+2).split(held, groups=groups[held]))
    for name, indices in [('train', train), ('val', held[a]), ('calibration', held[b]), ('test', test)]:
        for i in indices:
            rows[i]['split'] = name
    validate(rows, workers=workers, cache=cache)
    return rows


def check_usage(rows, commercial=False):
    if commercial and any(r.get('usage') != 'commercial_permitted' for r in rows):
        raise ValueError('Commercial run contains research-only/unverified data')
