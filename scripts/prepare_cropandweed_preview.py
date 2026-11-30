"""Bounded real-data research preview from the official CropAndWeed archives.

No source images/annotations are included in the open-source repository.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request
from weedanalyzer.datasets.importers import import_cropandweed
from weedanalyzer.datasets.manifest import save, split_groups, validate
from weedanalyzer.utils.io import write_json

BASE = 'https://vitro-testing.com/wp-content/uploads/2022/12/'
LICENSE = 'https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/LICENCE'
LABELS = 'https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/cnw/utilities/datasets.py'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'WeedAnalyzer non-commercial research'}), timeout=90)


def definitions(text):
    tree = ast.parse(text)
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            key = node.targets[0].slice
            if isinstance(key, ast.Constant) and key.value in ['CropAndWeed', 'CropOrWeed2']:
                result[key.value] = ast.literal_eval(node.value.args[0])
    return result


def prepare(root, max_images=128, per_group=4, max_stream_mb=512):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    with request(LICENSE) as r: license_bytes = r.read()
    (root/'SOURCE_LICENCE.txt').write_bytes(license_bytes)
    with request(LABELS) as r: label_text = r.read().decode()
    spec = definitions(label_text)
    (root/'source_labels.txt').write_text(label_text, encoding='utf-8')
    annotation_archive = root/'cropandweed_annotations.tar'
    if not annotation_archive.exists():
        temporary = annotation_archive.with_suffix('.part')
        with request(BASE+annotation_archive.name) as source, temporary.open('wb') as destination:
            transferred = 0
            while chunk := source.read(1024*1024):
                transferred += len(chunk)
                if transferred > 200*1024**2: raise ValueError('Annotation archive exceeded expected size')
                destination.write(chunk)
        temporary.replace(annotation_archive)
    # Known regular files only, flattened explicitly; tar paths never passed to extractall.
    with tarfile.open(annotation_archive, 'r:') as archive:
        for member in archive:
            if not member.isfile(): continue
            path = Path(member.name)
            if member.name.startswith('bboxes/') and path.suffix == '.csv':
                target = root/'bboxes'/path.name
            elif member.name.startswith('labelIds/CropAndWeed/') and path.suffix == '.png':
                target = root/'labelIds'/'CropAndWeed'/path.name
            else: continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists(): target.write_bytes(archive.extractfile(member).read())
    images = root/'images'; images.mkdir(exist_ok=True)
    if not (root/'download_complete.json').exists():
        groups = Counter(); selected = []
        from weedanalyzer.utils.download import HTTPRangeReader
        reader = HTTPRangeReader(BASE+'cropandweed_images1of4.tar', max_stream_mb*1024**2)
        try:
            with tarfile.open(fileobj=reader, mode='r|') as archive:
                for member in archive:
                    p = Path(member.name)
                    if not member.isfile() or p.suffix.lower() not in ['.jpg', '.png', '.jpeg']: continue
                    group = '-'.join(p.stem.split('-')[:2])
                    if groups[group] >= per_group or not (root/'labelIds/CropAndWeed'/f'{p.stem}.png').exists(): continue
                    (images/p.name).write_bytes(archive.extractfile(member).read())
                    selected.append(p.name); groups[group] += 1
                    if len(selected) % 16 == 0: print(f'Downloaded {len(selected)} real images in {len(groups)} sessions', flush=True)
                    if len(selected) >= max_images: break
        except ValueError as exc:
            if 'budget' not in str(exc): raise
            print(str(exc), flush=True)
        write_json(root/'download_complete.json', dict(selected=selected, bytes_streamed=reader.count,
            source=BASE+'cropandweed_images1of4.tar', archive_prefix_sample=True))
    # Import only images actually selected, while retaining original annotations separately.
    mask_subset = root/'selected'/'labelIds'/'CropAndWeed'; mask_subset.mkdir(parents=True, exist_ok=True)
    import shutil
    for image in images.iterdir(): shutil.copyfile(root/'labelIds/CropAndWeed'/f'{image.stem}.png', mask_subset/f'{image.stem}.png')
    mapping = {i: 255 for i in range(100)} | {0: 0, 255: 255}
    for i in spec['CropOrWeed2'][0][2]: mapping[i] = 2
    for i in spec['CropOrWeed2'][1][2]: mapping[i] = 1
    # Per-source importer accepts explicit locations, avoiding any copies of RGB data.
    rows = import_cropandweed(root, root/'harmonized', mapping, image_stems={p.stem for p in images.iterdir()})
    rows = split_groups(rows, seed=42)
    save(root/'manifest.jsonl', rows); write_json(root/'statistics.json', validate(rows))
    counts = Counter(o['source_label'] for r in rows if r['split'] == 'train' for o in r['objects'])
    classes = {str(k): {'name': spec['CropAndWeed'][k][0], 'train_objects': n} for k,n in counts.most_common()}
    write_json(root/'available_weed_species.json', classes)
    print(json.dumps({'images':len(rows), 'groups':len({r['group'] for r in rows}), 'train_species':classes}, indent=2), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', default='data/cropandweed_preview')
    p.add_argument('--max-images', type=int, default=128); p.add_argument('--per-group', type=int, default=4)
    p.add_argument('--max-stream-mb', type=int, default=512)
    a = p.parse_args(); prepare(a.root, a.max_images, a.per_group, a.max_stream_mb)
