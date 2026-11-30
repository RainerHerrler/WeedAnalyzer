"""Single RGB assessment. Does not infer plant numbers from connected components."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from weedanalyzer.models import segmentation, detection
from weedanalyzer.datasets.transforms import tensor
from weedanalyzer.utils.io import read_rgb, read_mask, write_json, device_for, sha256
from weedanalyzer.utils.calibration import coverage


class Bonitur:
    def __init__(self, checkpoint, detector=None, device='auto', score_threshold=.5, unknown_threshold=.6):
        self.device = device_for(device)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.cfg = state['config']; self.temperature = state.get('temperature')
        self.model = segmentation.build(self.cfg['model'], download=False).to(self.device).eval()
        self.model.load_state_dict(state['model'])
        self.version = f"v0.1:{sha256(checkpoint)[:12]}:epoch{state['epoch']}"
        self.data_usage = state.get('data_usage', [])
        self.detector = None; self.detector_cfg = None; self.score_calibration = None
        self.score_threshold, self.unknown_threshold = score_threshold, unknown_threshold
        if detector:
            d = torch.load(detector, map_location='cpu', weights_only=False)
            self.detector_cfg = d['config']
            self.detector = detection.build(d['config']['model'], download=False).to(self.device).eval()
            self.detector.load_state_dict(d['model'])
            self.score_calibration = d.get('score_calibration')
            self.data_usage = sorted(set(self.data_usage) | set(d.get('data_usage', [])))

    @torch.inference_mode()
    def predict_mask(self, rgb):
        size = self.cfg['size']
        small = cv2.resize(rgb, (size, size))
        logits = self.model(tensor(small).unsqueeze(0).to(self.device))
        logits = F.interpolate(logits, size=rgb.shape[:2], mode='bilinear', align_corners=False)[0]
        probabilities = (logits/(self.temperature or 1.)).softmax(0)
        return probabilities.argmax(0).cpu().numpy().astype(np.uint8), probabilities.cpu().numpy()

    @torch.inference_mode()
    def assess(self, rgb, image_id, metadata=None, roi=None, regions=None, pixel_area_m2=None):
        metadata = metadata or {}
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('Expected uint8 RGB HxWx3')
        mask, p = self.predict_mask(rgb)
        flags = []
        if roi is None:
            roi = np.ones(mask.shape, bool); flags.append('ground_roi_missing_full_image_proxy')
        roi = np.asarray(roi, bool)
        if roi.shape != mask.shape or not roi.any():
            raise ValueError('Empty or mismatched ROI')
        if pixel_area_m2 is None:
            flags.append('image_plane_coverage_perspective_sensitive')
        conf = p.max(0)
        confidence = float(conf[roi].mean()) if self.temperature is not None else None
        if self.temperature is None: flags.append('segmentation_confidence_uncalibrated')
        uncertain_fraction = float((conf[roi] < self.unknown_threshold).mean())
        if uncertain_fraction > .2: flags.append('uncertain_segmentation')
        if (rgb.mean(2)[roi] < 30).mean() > .2: flags.append('dark_or_shadowed_image')
        if float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) < 20:
            flags.append('blur_possible')
        if coverage(mask, roi, pixel_area_m2) > 60: flags.append('dense_vegetation_count_may_be_incomplete')
        positions, weed_groups, count = [], {}, None
        if self.detector is None:
            flags.append('plant_detector_unavailable')
        else:
            det = self.detector([tensor(rgb).to(self.device)])[0]
            cfg = self.detector_cfg
            weed_labels = cfg.get('weed_labels', [1])
            for box, label, score in zip(det['boxes'].cpu().numpy(), det['labels'].cpu().numpy(), det['scores'].cpu().numpy()):
                if float(score) < self.score_threshold or int(label) not in weed_labels: continue
                x, y = (box[:2]+box[2:])/2
                if not roi[min(int(y), roi.shape[0]-1), min(int(x), roi.shape[1]-1)]: continue
                group = cfg.get('group_names', {}).get(str(int(label)), 'unbekannt')
                group_confidence = float(np.interp(score, self.score_calibration['x'], self.score_calibration['y'])) if self.score_calibration else float(score)
                if group_confidence < self.unknown_threshold: group = 'unbekannt'
                weed_groups[group] = weed_groups.get(group, 0)+1
                positions.append(dict(bbox=box.tolist(), center=[float(x), float(y)], label=int(label),
                                      group=group, problem_weed=group in cfg.get('problem_groups', []), score=float(score), calibrated_probability=(
                                          float(np.interp(score, self.score_calibration['x'], self.score_calibration['y']))
                                          if self.score_calibration else None)))
            if not self.score_calibration: flags.append('detection_scores_uncalibrated')
            if cfg.get('count_unit') == 'individual_plant':
                count = len(positions)
                flags.append('visible_detected_plants_only_occlusion_unresolved')
            else:
                flags.append('detected_objects_not_verified_individual_plants')
        area = metadata.get('area_m2')
        if pixel_area_m2 is not None:
            area = float(np.asarray(pixel_area_m2)[roi].sum())
        if area is not None and 'ground_roi_missing_full_image_proxy' in flags:
            raise ValueError('Metric density requires an explicit ground ROI')
        if np.isin(mask[roi], [3, 4]).any(): flags.append('ground_roi_contains_predicted_obstacles_or_occlusions')
        if area is not None and (not np.isfinite(area) or area <= 0):
            raise ValueError('Metric ground area must be finite and positive')
        if area is None: flags.append('metric_calibration_missing')
        if area is not None and metadata.get('area_roi_confirmed') is not True and pixel_area_m2 is None:
            raise ValueError('Confirm area refers exactly to supplied ROI via area_roi_confirmed')
        regions_result = {}
        for name, region in (regions or {}).items():
            region = np.asarray(region, bool)
            if region.shape != roi.shape: raise ValueError('Region shape mismatch')
            regions_result[name] = coverage(mask, roi & region, pixel_area_m2)
        result = dict(image_id=image_id, timestamp=metadata.get('timestamp'), position=metadata.get('position'),
                      measurement_id=metadata.get('measurement_id'), coverage_percent=coverage(mask, roi, pixel_area_m2),
                      plant_count=count, plants_per_m2=count/area if count is not None and area is not None else None,
                      weed_groups=weed_groups, problem_weed_groups={g: n for g, n in weed_groups.items()
                          if self.detector_cfg and g in self.detector_cfg.get('problem_groups', [])}, confidence=confidence, quality_flags=flags, model_version=self.version,
                      coverage_by_region=regions_result, uncertain_pixel_fraction=uncertain_fraction,
                      detected_objects=positions, data_usage=self.data_usage)
        return result, mask


def main():
    import json
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True); p.add_argument('--image', required=True)
    p.add_argument('--detector'); p.add_argument('--roi'); p.add_argument('--metadata')
    p.add_argument('--pixel-area', help='NPY metric pixel-area map in square metres')
    p.add_argument('--output', required=True); p.add_argument('--device', default='auto')
    a = p.parse_args()
    metadata = json.loads(Path(a.metadata).read_text()) if a.metadata else None
    rgb = read_rgb(a.image)
    result, mask = Bonitur(a.checkpoint, a.detector, a.device).assess(rgb, Path(a.image).stem, metadata,
        read_mask(a.roi) > 0 if a.roi else None, pixel_area_m2=np.load(a.pixel_area) if a.pixel_area else None)
    write_json(a.output, result)
    cv2.imwrite(str(Path(a.output).with_suffix('.mask.png')), mask)
    from weedanalyzer.utils.visualization import panel
    panel(rgb, None, mask, result['detected_objects'], Path(a.output).with_suffix('.png'))

if __name__ == '__main__': main()
