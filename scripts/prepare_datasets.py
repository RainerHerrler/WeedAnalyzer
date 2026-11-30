"""CLI import, verify, split, write statistics. No automatic bulk downloads."""
import argparse
import json
from pathlib import Path
from weedanalyzer.datasets.importers import import_cwfid, import_cropandweed, import_yolo_boxes, import_reference
from weedanalyzer.datasets.manifest import save, load, validate, split_groups
from weedanalyzer.utils.io import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['cwfid', 'cropandweed', 'campaneta', 'reference', 'merge'], required=True)
    p.add_argument('--input', nargs='+', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--mapping', help='JSON source ID -> harmonized target ID')
    p.add_argument('--variant', default='CropAndWeed')
    p.add_argument('--split', action='store_true')
    p.add_argument('--test-sites', nargs='*')
    p.add_argument('--rights-confirmed', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args(); out = Path(a.output)
    masks = out.parent/(out.stem+'_masks')
    mapping = {int(k): v for k, v in json.loads(Path(a.mapping).read_text()).items()} if a.mapping else None
    if a.dataset == 'cwfid': rows = import_cwfid(a.input[0], masks)
    elif a.dataset == 'cropandweed':
        if mapping is None: p.error('--mapping required')
        rows = import_cropandweed(a.input[0], masks, mapping, a.variant, workers=a.workers)
    elif a.dataset == 'campaneta':
        if mapping is None: p.error('--mapping required; verify source class order')
        rows = import_yolo_boxes(a.input[0], mapping)
    elif a.dataset == 'reference': rows = import_reference(a.input[0], a.rights_confirmed)
    else: rows = [r for path in a.input for r in load(path)]
    cache = {}
    if a.split: rows = split_groups(rows, a.seed, a.test_sites, workers=a.workers, cache=cache)
    stats = validate(rows, workers=a.workers, cache=cache)
    save(out, rows); write_json(out.with_suffix('.statistics.json'), stats)
    print(json.dumps(stats, indent=2))

if __name__ == '__main__': main()
