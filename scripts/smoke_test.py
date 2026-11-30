"""Synthetic engineering test, explicitly NOT agricultural validation."""
import argparse
import copy
from pathlib import Path
import cv2
import numpy as np
import torch
from weedanalyzer.datasets.importers import record
from weedanalyzer.datasets.manifest import save, validate
from weedanalyzer.training.engine import fit
from weedanalyzer.evaluation.calibrate import calibrate
from weedanalyzer.evaluation.evaluate import evaluate
from weedanalyzer.inference.bonitur import Bonitur
from weedanalyzer.utils.io import config, read_rgb, write_json


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12); rows = []
    for i, split in enumerate(['train']*4+['val']*2+['calibration']*2+['test']*2):
        rgb = np.clip(rng.normal([100, 72, 40], 7, (64, 64, 3)), 0, 255).astype(np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        center = (int(rng.integers(15, 50)), int(rng.integers(15, 50)))
        cv2.circle(mask, center, 7+i%5, 1, -1)
        rgb[mask == 1] = [40, 165, 55]
        image_path, mask_path = out/f'image_{i}.png', out/f'mask_{i}.png'
        cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)); cv2.imwrite(str(mask_path), mask)
        ys, xs = np.where(mask == 1)
        instance = out/f'instance_{i}.png'; cv2.imwrite(str(instance), (mask == 1).astype(np.uint8))
        rows.append(record(image_path, 'synthetic_engineering_only', f'synthetic:{i}', 'generated test data',
                           'synthetic_only', mask_path, split=split, site=f'synthetic:{i}', count_unit='individual_plant',
                           objects=[dict(bbox=[float(xs.min()), float(ys.min()), float(xs.max()+1), float(ys.max()+1)],
                                         label=1, mask=str(instance.resolve()))]))
    validate(rows); save(out/'manifest.jsonl', rows)
    return rows


def run(out, detection=False):
    rows = generate(out)
    cfg = config('configs/dev.yaml'); cfg['manifest'] = str(out/'manifest.jsonl'); cfg['output'] = str(out/'train')
    checkpoint = fit(cfg)
    # Exercise exact-state continuation at epoch boundary (one extra epoch).
    cfg['epochs'] = 3; cfg['resume'] = str(out/'train'/'last.pt')
    fit(cfg)
    calibrated = out/'calibrated.pt'; calibrate(checkpoint, cfg['manifest'], calibrated, 'cpu')
    metrics = evaluate(calibrated, cfg['manifest'], out/'evaluation', device='cpu')
    b = Bonitur(calibrated, device='cpu')
    rgb = read_rgb(rows[-1]['image'])
    result, mask = b.assess(rgb, 'synthetic_only', roi=np.ones(rgb.shape[:2], bool))
    write_json(out/'bonitur.json', result)
    # Exercise second production architecture, no downloads.
    from weedanalyzer.models.segmentation import build
    network = build(dict(architecture='deeplabv3plus', encoder='resnet18', classes=5)).eval()
    with torch.inference_mode(): assert network(torch.zeros(1, 3, 64, 64)).shape == (1, 5, 64, 64)
    if detection:
        dc = copy.deepcopy(cfg); dc.pop('resume', None)
        dc.update(output=str(out/'detector'), epochs=1, batch_size=2, score_threshold=.5,
                  model=dict(architecture='maskrcnn', classes=2, pretrained=False, size=64, max_size=64))
        fit(dc, 'detection'); evaluate(out/'detector'/'best.pt', cfg['manifest'], out/'detection_eval', task='detection', device='cpu')
    write_json(out/'verification.json', dict(synthetic_only=True, segmentation_training=True, resume=True,
        calibration=True, evaluation=True, bonitur_export=True, deeplab_forward=True, detection_training=detection,
        cuda_available=torch.cuda.is_available(), scientific_validation=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', default='outputs/smoke'); p.add_argument('--detection', action='store_true')
    a = p.parse_args(); run(Path(a.output), a.detection)
