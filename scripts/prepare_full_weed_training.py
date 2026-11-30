"""Import complete CropAndWeed, freeze group splits, then create A100 configs."""
import argparse
from collections import Counter
from pathlib import Path
import json
from weedanalyzer.datasets.importers import import_cropandweed
from weedanalyzer.datasets.manifest import load, save, split_groups, validate
from weedanalyzer.utils.io import write_json
from prepare_cropandweed_preview import definitions
from configure_weed_pretraining import configure


def prepare(root, output, preserve_split=None, max_species=8, source_ids=None, exclude_test_groups='configs/weed_pretraining/partition_groups.json', workers=16):
    root, output = Path(root), Path(output)
    spec = definitions((root/'source_labels.txt').read_text(encoding='utf-8'))
    mapping = {i:255 for i in range(100)} | {0:0,255:255}
    for k in spec['CropOrWeed2'][0][2]: mapping[k] = 2
    for k in spec['CropOrWeed2'][1][2]: mapping[k] = 1
    rows = import_cropandweed(root, root/'harmonized', mapping, workers=workers)
    cache = {}
    rows = split_groups(rows, seed=42, workers=workers, cache=cache)
    if preserve_split:
        # No source image paths are reused; only known acquisition-group assignments.
        fixed = {r['group']:r['split'] for r in load(preserve_split)}
        for r in rows:
            if r['group'] in fixed: r['split'] = fixed[r['group']]
    excluded = set()
    if exclude_test_groups:
        path = Path(exclude_test_groups)
        if path.exists():
            excluded = set(json.loads(path.read_text())['groups'])
            # All exploratory pilot frames become development data in the final experiment.
            for r in rows:
                if r['group'] in excluded: r['split'] = 'train'
    write_json(root/'test_excluded_pilot_groups.json', {'groups':sorted(excluded)})
    stats = validate(rows, workers=workers, cache=cache)
    save(root/'manifest.jsonl', rows)
    write_json(root/'statistics.json', stats)
    configure(root, output, max_species=max_species, source_ids=source_ids, workers=workers, validation_cache=cache)
    write_json(root/'preparation_runtime.json', {'workers':workers,'mask_mapping':'lookup_table',
        'ordered_results':True,'opencv_threads_per_worker':1,'images':len(rows)})

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', default='data/cropandweed')
    p.add_argument('--output', default='configs/weed_pretraining_full'); p.add_argument('--preserve-split')
    p.add_argument('--exclude-test-groups', default='configs/weed_pretraining/partition_groups.json')
    p.add_argument('--max-species', type=int, default=8); p.add_argument('--source-ids', nargs='+', type=int)
    p.add_argument('--workers',type=int,default=16)
    a = p.parse_args(); prepare(a.root, a.output, a.preserve_split, a.max_species, a.source_ids, a.exclude_test_groups, a.workers)
