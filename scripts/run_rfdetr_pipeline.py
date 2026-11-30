"""Durable sequential RF-DETR -> calibration/test -> semantic coverage pipeline."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone
from weedanalyzer.utils.io import write_json


def run(root,skip_smoke=False):
    root=Path(root).resolve()
    status=dict(started_at=datetime.now(timezone.utc).isoformat(),pipeline_pid=os.getpid(),stage='starting',completed=[])
    def stage(name,command):
        status.update(stage=name,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'pipeline_status.json',status)
        print(f'BEGIN {name}',flush=True)
        with (root/'logs'/f'{name}.log').open('a') as f:
            subprocess.run([sys.executable,*command],stdout=f,stderr=subprocess.STDOUT,check=True)
        status['completed'].append(name)
        print(f'DONE {name}',flush=True)
    def detector_finish(task,folder,manifest):
        checkpoint=root/folder/'best.pt';calibrated=root/folder/'calibrated.pt'
        try:
            stage(f'{task}_calibration',['-m','weedanalyzer.evaluation.calibrate','--checkpoint',str(checkpoint),
                '--manifest',str(manifest),'--output',str(calibrated),'--device','cuda'])
        except subprocess.CalledProcessError:
            log=(root/'logs'/f'{task}_calibration.log').read_text()
            if 'Need both true and false detections for score calibration' not in log:raise
            status.setdefault('quality_flags',[]).append('detection_scores_uncalibrated_insufficient_calibration_classes')
            calibrated=checkpoint
        stage(f'{task}_test',['-m','weedanalyzer.evaluation.evaluate','--checkpoint',str(calibrated),
            '--manifest',str(manifest),'--task',task,'--output',str(root/f'{folder}_test'),'--device','cuda'])
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if gpu:raise RuntimeError('GPU already occupied: '+gpu)
        if not skip_smoke:
            stage('smoke_training',['-m','weedanalyzer.training.train_detection','--config',str(root/'configs/smoke.yaml')])
            stage('smoke_evaluation',['-m','weedanalyzer.evaluation.evaluate','--checkpoint',str(root/'smoke/best.pt'),
                '--manifest',str(root/'inputs/smoke.jsonl'),'--split','val','--task','detection',
                '--output',str(root/'smoke_evaluation'),'--device','cuda'])
        stage('training_detection',['-m','weedanalyzer.training.train_detection','--config',str(root/'configs/rfdetr.yaml')])
        detector_finish('detection','detector',root/'inputs/species_manifest.jsonl')
        stage('training_segmentation',['-m','weedanalyzer.training.train_segmentation','--config',str(root/'configs/segmentation.yaml')])
        detector_finish('segmentation','segmentation',root/'inputs/manifest.jsonl')
        status.update(stage='complete',updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'pipeline_status.json',status)
    except Exception as exc:
        status.update(stage='failed',error=str(exc),updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'pipeline_status.json',status)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--skip-smoke',action='store_true')
    a=p.parse_args();run(a.run,a.skip_smoke)
