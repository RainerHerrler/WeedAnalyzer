"""Lossless COCO box export for RF-DETR; never derive masks from boxes."""
from pathlib import Path
from PIL import Image
from weedanalyzer.datasets.manifest import load, validate, check_usage
from weedanalyzer.utils.io import sha256, write_json


def export_coco(manifest, output, group_names, splits=('train', 'val'), workers=1,
                commercial=False, limit=None):
    rows = load(manifest)
    validate(rows, workers=workers)
    check_usage(rows, commercial)
    labels = sorted(int(k) for k in group_names)
    if labels != list(range(1, len(labels)+1)):
        raise ValueError('Expected contiguous WeedAnalyzer foreground labels starting at 1')
    categories = [dict(id=i, name=group_names[str(i)], supercategory='weed') for i in labels]
    root = Path(output); root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in splits:
        selected = [r for r in rows if r.get('split') == split]
        if limit is not None: selected = selected[:limit]
        if not selected: raise ValueError(f'Empty split: {split}')
        folder = root/('valid' if split == 'val' else split)
        folder.mkdir(exist_ok=True)
        images, annotations = [], []
        for index, row in enumerate(selected, 1):
            if row.get('objects') is None: raise ValueError('Missing box supervision')
            source = Path(row['image']).resolve()
            # Stable numeric names avoid collisions between source folders; no image copies.
            filename = f'{index:07d}{source.suffix.lower()}'
            target = folder/filename
            if target.is_symlink():
                if target.resolve() != source: raise ValueError('Existing export refers to different source')
            elif target.exists(): raise FileExistsError(target)
            else: target.symlink_to(source)
            with Image.open(source) as im: width, height = im.size
            images.append(dict(id=index, file_name=filename, width=width, height=height,
                               source_image_id=row['image_id'], acquisition_group=row['group']))
            for obj in row['objects']:
                label = int(obj['label'])
                if label not in labels: raise ValueError(f'Unknown class {label}')
                x1,y1,x2,y2 = map(float,obj['bbox'])
                annotations.append(dict(id=len(annotations)+1, image_id=index, category_id=label,
                    bbox=[x1,y1,x2-x1,y2-y1], area=(x2-x1)*(y2-y1), iscrowd=int(obj.get('iscrowd',0))))
        write_json(folder/'_annotations.coco.json', dict(images=images, annotations=annotations,
            categories=categories, info={'description':'WeedAnalyzer research-only manifest export'}))
        counts[split] = dict(images=len(images), boxes=len(annotations))
    write_json(root/'export.json', dict(manifest=str(Path(manifest).resolve()),
        manifest_sha256=sha256(manifest), partitions=counts,
        weedanalyzer_label_to_rfdetr={str(i):i-1 for i in labels},
        note='Training export contains no calibration or test images unless explicitly requested.'))
    return counts
