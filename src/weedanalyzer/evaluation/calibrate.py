import argparse
from pathlib import Path
import numpy as np
import torch
from weedanalyzer.datasets.manifest import load, validate
from weedanalyzer.datasets.torchdata import SegmentationData, DetectionData
from weedanalyzer.models import segmentation, detection
from weedanalyzer.utils.io import seed_all, device_for
from weedanalyzer.utils.calibration import fit_temperature


def calibrate(checkpoint, manifest, output, device='auto', max_pixels=200000):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    rows = load(manifest); validate(rows, workers=state['config'].get('data_workers', 1))
    rows = [r for r in rows if r.get('split') == 'calibration']
    if not rows: raise ValueError('Dedicated calibration partition missing')
    if {r['group'] for r in rows} & set(state.get('development_groups', [])):
        raise ValueError('Calibration groups overlap training/model-selection history')
    seed_all(state['config']['seed']); dev = device_for(device)
    cfg = state['config']
    if state['task'] == 'segmentation':
        data = SegmentationData(rows, cfg['size'])
        model = segmentation.build(cfg['model'], download=False).to(dev).eval()
        model.load_state_dict(state['model'])
        xs, ys = [], []
        per_image = max(1, max_pixels//len(data))
        with torch.inference_mode():
            for image, target in data:
                logits = model(image[None].to(dev))[0].permute(1, 2, 0).reshape(-1, cfg['model']['classes']).cpu()
                target = target.flatten()
                valid = torch.where(target != 255)[0]
                selected = valid[torch.randperm(len(valid))[:per_image]]
                xs.append(logits[selected]); ys.append(target[selected])
        state['temperature'] = fit_temperature(torch.cat(xs), torch.cat(ys))
    else:
        from sklearn.isotonic import IsotonicRegression
        from weedanalyzer.evaluation.detection import match
        data = DetectionData(rows, cfg['model']['architecture'] == 'maskrcnn')
        model = detection.build(cfg['model'], download=False).to(dev).eval(); model.load_state_dict(state['model'])
        scores, correct = [], []
        with torch.inference_mode():
            for image, target in data:
                prediction = model([image.to(dev)])[0]
                scores.extend(prediction['scores'].cpu().tolist()); correct.extend(match(prediction, target).tolist())
        if len(set(correct)) < 2:
            raise ValueError('Need both true and false detections for score calibration')
        calibrator = IsotonicRegression(out_of_bounds='clip').fit(scores, np.asarray(correct, float))
        state['score_calibration'] = dict(x=calibrator.X_thresholds_.tolist(), y=calibrator.y_thresholds_.tolist(), iou=.5)
    state['calibration_groups'] = sorted({r['group'] for r in rows})
    state['calibration_images'] = [r['image_id'] for r in rows]
    Path(output).parent.mkdir(parents=True, exist_ok=True); torch.save(state, output)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['checkpoint', 'manifest', 'output']: p.add_argument('--'+k, required=True)
    p.add_argument('--device', default='auto')
    a = p.parse_args(); calibrate(a.checkpoint, a.manifest, a.output, a.device)
