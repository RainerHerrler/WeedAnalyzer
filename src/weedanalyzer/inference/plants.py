"""Standalone species/individual-plant detection, independent of coverage segmentation."""
import argparse
from pathlib import Path
import numpy as np
import torch
from weedanalyzer.models.detection import build
from weedanalyzer.datasets.transforms import tensor
from weedanalyzer.utils.io import read_rgb, write_json, device_for, sha256


def prediction_record(prediction, image_id, cfg, threshold=.5, score_calibration=None):
    objects, groups = [], {}
    names = cfg.get('group_names', {})
    for box, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']):
        score, label = float(score), int(label)
        if score < threshold or label not in cfg.get('weed_labels', list(range(1,cfg['model']['classes']))): continue
        name = names.get(str(label), 'unbekannt')
        probability = float(np.interp(score, score_calibration['x'], score_calibration['y'])) if score_calibration else None
        coordinates = box.detach().cpu().tolist()
        groups[name] = groups.get(name,0)+1
        objects.append(dict(bbox=coordinates, label=label, species=name, score=score,
                            calibrated_probability=probability))
    flags = ['visible_detected_plants_only', 'source_domain_not_validated_on_target_platform']
    if not score_calibration: flags.append('detection_scores_uncalibrated')
    if not objects: flags.append('no_detections_does_not_prove_no_weeds')
    return dict(image_id=image_id, plant_count=len(objects) if cfg.get('count_unit')=='individual_plant' else None,
                detected_object_count=len(objects), plants_per_m2=None, counts_by_species=groups,
                detections=objects, score_threshold=threshold, quality_flags=flags)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True); p.add_argument('--output',required=True)
    p.add_argument('--threshold', type=float, default=.5); p.add_argument('--device',default='auto')
    a = p.parse_args(); dev = device_for(a.device)
    state = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if state.get('task') != 'detection': raise ValueError('Expected an independently trained detection checkpoint')
    cfg = state['config']; model=build(cfg['model'],download=False).to(dev).eval(); model.load_state_dict(state['model'])
    rgb = read_rgb(a.image)
    with torch.inference_mode(): prediction={k:v.cpu() for k,v in model([tensor(rgb).to(dev)])[0].items()}
    result=prediction_record(prediction,Path(a.image).stem,cfg,a.threshold,state.get('score_calibration'))
    result['model_version']=sha256(a.checkpoint)[:12]; result['data_usage']=state.get('data_usage',[])
    write_json(a.output,result)
    from weedanalyzer.utils.visualization import detection_panel
    empty = dict(boxes=torch.empty((0,4)),labels=torch.empty((0,),dtype=torch.int64))
    detection_panel(rgb,prediction,empty,Path(a.output).with_suffix('.png'),cfg.get('group_names'),a.threshold)
    if 'masks' in prediction:
        selected=prediction['scores']>=a.threshold
        np.savez_compressed(Path(a.output).with_suffix('.instances.npz'), masks=prediction['masks'][selected].numpy())
    print(f"Exported {result['detected_object_count']} detected objects",flush=True)

if __name__=='__main__': main()
