"""Generate reproducible species manifests + CPU pilot and A100 configurations."""
import argparse
import json
from pathlib import Path
import yaml
from weedanalyzer.datasets.manifest import load, save, validate
from weedanalyzer.datasets.weed_species import species_manifest
from weedanalyzer.utils.io import write_json
from prepare_cropandweed_preview import definitions


def configure(root, output, epochs=2, max_species=5, source_ids=None, workers=1, validation_cache=None):
    root, output = Path(root), Path(output); output.mkdir(parents=True, exist_ok=True)
    spec = definitions((root/'source_labels.txt').read_text(encoding='utf-8'))
    names = {k:v[0] for k,v in spec['CropAndWeed'].items()}
    rows, mapping = species_manifest(load(root/'manifest.jsonl'), names, source_ids, max_species=max_species)
    manifest = root/'species_manifest.jsonl'; save(manifest, rows)
    write_json(output/'species_mapping.json', mapping)
    write_json(output/'partition_groups.json', {'groups':sorted({r['group'] for r in rows}),
        'purpose':'Exploratory pilot groups must not enter the final A100 test'})
    write_json(output/'data_statistics.json', validate(rows,workers=workers,cache=validation_cache))
    cfg = dict(seed=42, manifest=str(manifest), output='outputs/weed_pretraining/pilot_detector',
               model=dict(architecture='fasterrcnn_mobilenet320', classes=mapping['classes'], pretrained=False,
                   pretrained_detector=True, size=320, max_size=576, box_detections_per_img=100),
               size=320, batch_size=2, learning_rate=.0003, epochs=epochs, lr_step=10, patience=8,
               device='cpu', threads=4, amp=False, commercial=False, score_threshold=.5,
               selection_metric='map', log_every=10, weed_labels=list(range(1,mapping['classes'])),
               group_names=mapping['group_names'], count_unit='individual_plant')
    (output/'pilot_detection.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    cfg.update(output='outputs/weed_pretraining/a100_detector', device='cuda', batch_size=8, epochs=60,
               amp=True, patience=12, data_workers=workers)
    cfg['model'] = dict(architecture='rfdetr', variant='small', classes=mapping['classes'],
                        resolution=768, max_detections=100)
    cfg.update(batch_size=8, grad_accum_steps=2, learning_rate=.0001,
               lr_encoder=.00015, loader_workers=workers)
    cfg['manifest'] = 'data/cropandweed/species_manifest.jsonl'
    (output/'a100_detection.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    seg = dict(seed=42, manifest=str(root/'manifest.jsonl'), output='outputs/weed_pretraining/pilot_segmentation',
               model=dict(architecture='unet', encoder='resnet18', classes=5, pretrained=True), size=256,
               batch_size=4, learning_rate=.0003, epochs=epochs, lr_step=10, patience=8, device='cpu',
               threads=4, amp=False, commercial=False, log_every=10)
    (output/'pilot_segmentation.yaml').write_text(yaml.safe_dump(seg, sort_keys=False))
    seg.update(manifest='data/cropandweed/manifest.jsonl', output='outputs/weed_pretraining/a100_segmentation',
               size=512, batch_size=16, epochs=80, patience=15, device='cuda', amp=True, data_workers=workers)
    (output/'a100_segmentation.yaml').write_text(yaml.safe_dump(seg, sort_keys=False))
    print(json.dumps(mapping, indent=2), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', default='data/cropandweed_preview')
    p.add_argument('--output', default='configs/weed_pretraining'); p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--max-species', type=int, default=5); p.add_argument('--source-ids', nargs='+', type=int)
    p.add_argument('--workers',type=int,default=1)
    a = p.parse_args(); configure(a.root, a.output, a.epochs, a.max_species, a.source_ids, a.workers)
