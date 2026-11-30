"""Import explicit file pairs. Never interpret bounding boxes as pixel masks."""
import csv
import json
import os
from pathlib import Path
import cv2
import numpy as np
from weedanalyzer.utils.io import read_rgb, read_mask
from weedanalyzer.utils.parallel import ordered_jobs


def record(image, dataset, group, license_name, usage, mask=None, **extra):
    p = Path(image).resolve()
    return dict(image_id=f'{dataset}:{p.stem}', image=str(p), mask=str(Path(mask).resolve()) if mask else None,
                dataset=dataset, group=group, license=license_name, usage=usage, **({'objects': None} | extra))


def mapped_mask(source, destination, mapping):
    original = read_mask(source)
    if original.dtype.kind not in 'ui':
        raise ValueError('Source masks must contain unsigned/integer class IDs')
    histogram = np.bincount(original.ravel(), minlength=256)
    unknown = set(np.flatnonzero(histogram)) - set(mapping)
    if unknown:
        raise ValueError(f'Unmapped label IDs: {unknown}')
    for old, new in mapping.items():
        if not isinstance(old, int) or old < 0 or not isinstance(new, int) or not 0 <= new <= 255:
            raise ValueError('Class mapping must contain nonnegative integer IDs and uint8 targets')
    lookup = np.full(max(len(histogram), max(mapping, default=0)+1), 255, dtype=np.uint8)
    for old, new in mapping.items():
        lookup[old] = new
    result = lookup[original]
    destination_path = Path(destination)
    if destination_path.exists():
        try:
            previous = read_mask(destination_path)
            if np.array_equal(previous, result):
                return destination
        except ValueError:
            pass
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(f'.{destination_path.stem}.{os.getpid()}.tmp.png')
    try:
        if not cv2.imwrite(str(temporary), result):
            raise OSError(destination)
        temporary.replace(destination_path)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def import_cwfid(root, output, group='cwfid:field_unknown'):
    """Upstream RGB annotations: black soil, red weed, green crop. No instances."""
    rows = []
    for image in sorted((Path(root)/'images').glob('*_image.png')):
        annotation = Path(root)/'annotations'/image.name.replace('_image', '_annotation')
        rgb = read_rgb(annotation)
        mask = np.full(rgb.shape[:2], 255, np.uint8)
        for color, value in [((0, 0, 0), 0), ((255, 0, 0), 1), ((0, 255, 0), 2)]:
            mask[np.all(rgb == color, axis=-1)] = value
        if (mask == 255).any():
            raise ValueError(f'Unexpected annotation colors: {annotation}')
        path = Path(output)/f'{image.stem}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), mask)
        rows.append(record(image, 'cwfid', group, 'CWFID non-commercial research', 'research_only', path))
    if not rows:
        raise ValueError('No CWFID *_image.png files found')
    return rows


def _cropandweed_record(job):
    root, output, mapping, variant, annotation, detection_mapping = job
    root, annotation = Path(root), Path(annotation)
    image = root/'images'/f'{annotation.stem}.jpg'
    if not image.exists():
        image = image.with_suffix('.png')
    mask = mapped_mask(annotation, Path(output)/annotation.name, mapping)
    session = '-'.join(annotation.stem.split('-')[:2])
    row = record(image, 'cropandweed', f'cropandweed:{session}',
                 'AIT non-commercial; no data redistribution', 'research_only', mask)
    bbox = root/'bboxes'/variant/f'{annotation.stem}.csv'
    if not bbox.exists():
        bbox = root/'bboxes'/f'{annotation.stem}.csv'
    if bbox.exists():
        objects = []
        with bbox.open() as handle:
            for fields in csv.reader(handle):
                if not fields:
                    continue
                if len(fields) != 7:
                    raise ValueError(f'Expected 7 bbox columns: {bbox}')
                x1, y1, x2, y2, label, sx, sy = map(float, fields)
                target = (detection_mapping if detection_mapping is not None else mapping).get(int(label), 255)
                keep = target not in [0, 255] if detection_mapping is not None else target == 1
                if keep:
                    objects.append(dict(bbox=[x1, y1, x2, y2], label=int(target), stem=[sx, sy], source_label=int(label)))
        row['objects'] = objects
        row['count_unit'] = 'annotated_plant'
    return row


def import_cropandweed(root, output, mapping, variant='CropAndWeed', image_stems=None, detection_mapping=None, workers=1):
    """Mapping supplied from chosen upstream variant. Ambiguous vegetation -> 255."""
    annotations = [a for a in sorted((Path(root)/'labelIds'/variant).glob('*.png'))
                   if image_stems is None or a.stem in image_stems]
    jobs = [(str(root), str(output), mapping, variant, str(a), detection_mapping) for a in annotations]
    rows = list(ordered_jobs(_cropandweed_record, jobs, workers, 'CropAndWeed import'))
    if not rows:
        raise ValueError('No semantic masks in labelIds/variant')
    return rows


def import_yolo_boxes(pairs_csv, mapping, dataset='campaneta'):
    """CSV image,label,group,site; explicit associations, no assumed archive layout."""
    rows = []
    for item in csv.DictReader(open(pairs_csv, encoding='utf-8')):
        image = read_rgb(item['image'])
        h, w = image.shape[:2]
        objects = []
        for line in Path(item['label']).read_text().splitlines():
            if not line.strip():
                continue
            fields = list(map(float, line.split()))
            if len(fields) != 5:
                raise ValueError('Expected YOLO bounding box, not polygon')
            cls, cx, cy, bw, bh = fields
            if cls != int(cls) or int(cls) not in mapping:
                raise ValueError('Unmapped source class')
            target = mapping[int(cls)]
            if target == 255:
                continue
            if not (0 < bw <= 1 and 0 < bh <= 1 and 0 <= cx-bw/2 < cx+bw/2 <= 1 and 0 <= cy-bh/2 < cy+bh/2 <= 1):
                raise ValueError('Invalid normalized bbox')
            objects.append(dict(bbox=[(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h], label=target,
                                source_label=int(cls)))
        rows.append(record(item['image'], dataset, item['group'], 'CC-BY-4.0', 'commercial_permitted',
                           objects=objects, site=item.get('site'), count_unit='annotated_object'))
    return rows


def import_reference(csv_path, rights_confirmed=False):
    """Relative file paths resolved against CSV. Fachbonitur never becomes a mask."""
    if not rights_confirmed:
        raise ValueError('Confirm rights for own reference data using --rights-confirmed')
    base = Path(csv_path).resolve().parent
    rows = []
    for item in csv.DictReader(open(csv_path, encoding='utf-8-sig')):
        for key in ['image_id', 'image', 'measurement_id', 'site', 'plot', 'sequence', 'timestamp', 'treatment']:
            if not item.get(key):
                raise ValueError(f'Reference field required: {key}')
        resolve = lambda x: str((base/x).resolve()) if x else None
        row = record(resolve(item['image']), 'reference', f"reference:{item['site']}:{item['plot']}",
                     'user-confirmed rights', 'commercial_permitted', resolve(item.get('mask')),
                     roi=resolve(item.get('roi')), site=item['site'], plot=item['plot'],
                     timestamp=item['timestamp'], measurement_id=item['measurement_id'],
                     sequence=item['sequence'], treatment=item['treatment'])
        row['image_id'] = item['image_id']
        for key in ['coverage_percent', 'plant_count', 'plants_per_m2', 'area_m2']:
            value = item.get(key)
            row['reference_'+key] = float(value) if value else None
        if row['reference_coverage_percent'] is not None and (not np.isfinite(row['reference_coverage_percent']) or not 0 <= row['reference_coverage_percent'] <= 100):
            raise ValueError('Reference coverage outside [0,100]')
        for key in ['plant_count', 'plants_per_m2', 'area_m2']:
            value = row['reference_'+key]
            if value is not None and (not np.isfinite(value) or value < 0 or (key == 'area_m2' and value == 0)):
                raise ValueError(f'Invalid reference {key}')
        row['conditions'] = {k: item.get(k, 'unknown') for k in ['soil', 'lighting', 'stage', 'density']}
        row['weed_groups_reference'] = json.loads(item.get('weed_groups') or '{}')
        if item.get('objects'):
            row['objects'] = json.loads(Path(resolve(item['objects'])).read_text())
            for obj in row['objects']:
                if obj.get('mask'):
                    obj['mask'] = resolve(obj['mask'])
            row['count_unit'] = item.get('count_unit', 'unknown')
        rows.append(row)
    return rows
