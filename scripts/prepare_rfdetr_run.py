"""Freeze an RF-DETR run from an existing experiment, without changing its split."""
import argparse
import json
import shutil
from pathlib import Path
import yaml
from weedanalyzer.datasets.manifest import load, save
from weedanalyzer.utils.io import sha256, write_json


def prepare(previous, output):
    previous, output=Path(previous).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'inputs').mkdir();(output/'configs').mkdir();(output/'logs').mkdir()
    for name in ['species_manifest.jsonl','manifest.jsonl']:
        shutil.copyfile(previous/'inputs'/name,output/'inputs'/name)
    old=json.loads((previous/'weed_pretraining/a100_detector/config.json').read_text())
    cfg=yaml.safe_load(Path('configs/rfdetr.yaml').read_text())
    for key in ['group_names','weed_labels','count_unit']:cfg[key]=old[key]
    cfg['model']['classes']=old['model']['classes']
    cfg['manifest']=str(output/'inputs/species_manifest.jsonl')
    cfg['output']=str(output/'detector')
    (output/'configs/rfdetr.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    rows=load(cfg['manifest'])
    smoke_rows=[r for split,n in [('train',16),('val',8)] for r in [r for r in rows if r['split']==split][:n]]
    save(output/'inputs/smoke.jsonl',smoke_rows)
    smoke=json.loads(json.dumps(cfg));smoke.update(manifest=str(output/'inputs/smoke.jsonl'),
        output=str(output/'smoke'),epochs=1,batch_size=2,grad_accum_steps=1,loader_workers=2,data_workers=2)
    smoke['model']['resolution']=512
    (output/'configs/smoke.yaml').write_text(yaml.safe_dump(smoke,sort_keys=False))
    seg=yaml.safe_load((previous/'configs/a100_segmentation.yaml').read_text())
    seg.update(manifest=str(output/'inputs/manifest.jsonl'),output=str(output/'segmentation'))
    (output/'configs/segmentation.yaml').write_text(yaml.safe_dump(seg,sort_keys=False))
    write_json(output/'provenance.json',dict(previous_run=str(previous),
        manifests={p.name:sha256(p) for p in (output/'inputs').glob('*.jsonl')},
        architecture='RF-DETR Small',classes=cfg['model']['classes']-1,
        note='Exact same full image/group assignments as previous experiment. Smoke uses development data only.'))
    print(output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();prepare(a.previous,a.output)
