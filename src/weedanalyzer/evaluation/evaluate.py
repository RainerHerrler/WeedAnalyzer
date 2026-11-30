import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from weedanalyzer.datasets.manifest import load, validate
from weedanalyzer.datasets.torchdata import DetectionData
from weedanalyzer.models import detection
from weedanalyzer.inference.bonitur import Bonitur
from weedanalyzer.evaluation.metrics import confusion, segmentation, regression, ece
from weedanalyzer.utils.calibration import coverage
from weedanalyzer.utils.io import read_rgb, read_mask, write_json, device_for
from weedanalyzer.utils.visualization import panel, error_plots


def evaluate(checkpoint, manifest, output, split='test', task='segmentation', device='auto', detector=None):
    state_header = torch.load(checkpoint, map_location='cpu', weights_only=False)
    rows = load(manifest); validate(rows, workers=state_header['config'].get('data_workers', 1))
    rows = [r for r in rows if r.get('split') == split]
    if not rows: raise ValueError('Empty evaluation partition')
    if split == 'test':
        if {r['group'] for r in rows} & (set(state_header.get('development_groups', [])) | set(state_header.get('calibration_groups', []))):
            raise ValueError('Test groups overlap development history')
        if {r['image_id'] for r in rows} & set(state_header.get('calibration_images', [])):
            raise ValueError('Test images were used for calibration')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    if task == 'detection':
        from weedanalyzer.evaluation.detection import summarize
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        cfg = state['config']; instance = cfg['model']['architecture'] == 'maskrcnn'
        model = detection.build(cfg['model'], download=False).to(device_for(device)).eval()
        model.load_state_dict(state['model']); dataset = DetectionData(rows, instance)
        predictions, targets = [], []
        with torch.inference_mode():
            for index, (image, target) in enumerate(dataset):
                prediction = {k: v.cpu() for k, v in model([image.to(device_for(device))])[0].items()}
                predictions.append(prediction); targets.append(target)
                if index < 20:
                    from weedanalyzer.utils.visualization import detection_panel
                    detection_panel(read_rgb(dataset.rows[index]['image']), prediction, target, out/f'detection_{index:03d}.png',cfg.get('group_names'),cfg.get('score_threshold',.5))
        result = summarize(predictions, targets, cfg.get('score_threshold', .5), instance)
        if state.get('score_calibration'):
            from weedanalyzer.evaluation.detection import match
            sc = state['score_calibration']
            scores = [s for p in predictions for s in np.interp(p['scores'].numpy(), sc['x'], sc['y'])]
            correct = [c for p, t in zip(predictions, targets) for c in match(p, t)]
            result['calibrated_score_ece'] = ece(scores, correct)
        from weedanalyzer.inference.plants import prediction_record
        predictions_export = [prediction_record(p,r['image_id'],cfg,cfg.get('score_threshold',.5),state.get('score_calibration'))
                              for r,p in zip(dataset.rows,predictions)]
        from weedanalyzer.datasets.manifest import save
        save(out/'predictions.jsonl', predictions_export)
        counts = [dict(image_id=r['image_id'], reference_objects=len(t['boxes']),
                       predicted_objects=int((p['scores'] >= cfg.get('score_threshold', .5)).sum()))
                  for r, p, t in zip(dataset.rows, predictions, targets)]
        pd.DataFrame(counts).to_csv(out/'per_image_counts.csv', index=False)
        write_json(out/'metrics.json', result); return result
    bonitur = Bonitur(checkpoint, detector=detector, device=device)
    cm, records, confidences, corrects = np.zeros((5, 5), np.int64), [], [], []
    for index, row in enumerate(rows):
        rgb = read_rgb(row['image']); start = time.perf_counter()
        roi = read_mask(row['roi']) > 0 if row.get('roi') else np.ones(rgb.shape[:2], bool)
        if row.get('reference_coverage_percent') is not None and not row.get('roi'):
            raise ValueError('Expert comparison requires an explicit matching measurement ROI')
        metadata = {'measurement_id': row.get('measurement_id'), 'area_m2': row.get('reference_area_m2'),
                    'area_roi_confirmed': bool(row.get('roi'))}
        result, pred = bonitur.assess(rgb, row['image_id'], metadata, roi=roi)
        record = dict(image_id=row['image_id'], measurement_id=row.get('measurement_id'), site=row.get('site'),
                      predicted_coverage=result['coverage_percent'], uncertainty=result['uncertain_pixel_fraction'],
                      inference_seconds=time.perf_counter()-start, **row.get('conditions', {}))
        mask = read_mask(row['mask']) if row.get('mask') else None
        if mask is not None:
            cm += confusion(mask, pred)
            valid = mask != 255
            _, probs = bonitur.predict_mask(rgb)
            # Deterministic spatial sample for calibration metrics; all pixels used for segmentation.
            confidence = probs.max(0)[valid][::max(1, int(valid.sum())//10000)]
            correct = (pred[valid] == mask[valid])[::max(1, int(valid.sum())//10000)]
            confidences.extend(confidence.tolist()); corrects.extend(correct.tolist())
            record['pixel_error'] = float((pred[valid] != mask[valid]).mean())
            measurement_roi = roi & valid
            record['reference_coverage'] = coverage(mask, measurement_roi)
            record['predicted_coverage'] = coverage(pred, measurement_roi)
            record['coverage_reference_type'] = 'pixel_annotation'
        if row.get('reference_coverage_percent') is not None:
            record['expert_coverage'] = row['reference_coverage_percent']
            record['expert_predicted_coverage'] = result['coverage_percent']
            record['expert_error_pp'] = result['coverage_percent']-row['reference_coverage_percent']
        for key in ['plant_count', 'plants_per_m2']:
            if result[key] is not None and row.get('reference_'+key) is not None:
                record['predicted_'+key] = result[key]
                record['reference_'+key] = row['reference_'+key]
        if 'reference_coverage' in record:
            record['error_pp'] = record['predicted_coverage']-record['reference_coverage']
        records.append(record)
        if index < 20: panel(rgb, mask, pred, [], out/f'sample_{index:03d}.png')
    if confidences:
        from weedanalyzer.utils.visualization import reliability_plot
        reliability_plot(confidences, corrects, out/'reliability.png')
    table = pd.DataFrame(records); table.to_csv(out/'per_image.csv', index=False)
    result = dict(images=len(rows), split=split, model=bonitur.version,
                  parameter_count=sum(p.numel() for p in bonitur.model.parameters()),
                  weights_bytes=Path(checkpoint).stat().st_size,
                  mean_inference_seconds=float(table.inference_seconds.mean()),
                  calibration_ece=ece(confidences, corrects),
                  calibrated=bonitur.temperature is not None)
    if cm.sum(): result['segmentation'] = segmentation(cm)
    if 'reference_coverage' in table:
        paired = table.dropna(subset=['reference_coverage'])
        result['coverage_pp'] = regression(paired.reference_coverage, paired.predicted_coverage)
        error_plots(paired.reference_coverage, paired.predicted_coverage, out)
    if 'expert_coverage' in table:
        paired = table.dropna(subset=['expert_coverage'])
        result['expert_coverage_pp'] = regression(paired.expert_coverage, paired.expert_predicted_coverage)
    if 'pixel_error' in table and len(table) >= 3 and table.uncertainty.nunique() > 1:
        corr = table[['uncertainty', 'pixel_error']].corr(method='spearman').iloc[0, 1]
        result['uncertainty_error_spearman'] = float(corr) if np.isfinite(corr) else None
    for key in ['plant_count', 'plants_per_m2']:
        if 'reference_'+key in table:
            paired = table.dropna(subset=['reference_'+key, 'predicted_'+key])
            result['reference_'+key] = regression(paired['reference_'+key], paired['predicted_'+key])
    strata = {}
    for key in ['site', 'soil', 'lighting', 'stage', 'density']:
        if key in table and 'error_pp' in table:
            strata[key] = {str(k): regression(t.reference_coverage, t.predicted_coverage)
                           for k, t in table.dropna(subset=['reference_coverage']).groupby(key)}
    result['strata'] = strata
    table.sort_values('uncertainty', ascending=False).to_csv(out/'uncertain_images.csv', index=False)
    write_json(out/'metrics.json', result)
    return result

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ['checkpoint', 'manifest', 'output']: p.add_argument('--'+k, required=True)
    p.add_argument('--split', choices=['train','val','calibration','test'], default='test')
    p.add_argument('--task', choices=['segmentation','detection'], default='segmentation')
    p.add_argument('--device', default='auto'); p.add_argument('--detector')
    a = p.parse_args(); evaluate(a.checkpoint, a.manifest, a.output, a.split, a.task, a.device, a.detector)
