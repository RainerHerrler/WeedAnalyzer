"""Official RF-DETR training, frozen splits and shared evaluation export."""
import json
import platform
from pathlib import Path
from importlib.metadata import version
import torch
from weedanalyzer.datasets.manifest import load, save, check_usage
from weedanalyzer.datasets.rfdetr import export_coco
from weedanalyzer.utils.io import seed_all, device_for, sha256, write_json


def export_checkpoint(cfg):
    out=Path(cfg['output'])
    source=out/'checkpoint_best_total.pth'
    payload=torch.load(source,map_location='cpu',weights_only=False)
    from weedanalyzer.models.rfdetr import RFDETRAdapter
    adapter=RFDETRAdapter(cfg['model'])
    adapter.network.load_state_dict(payload['model'])
    rows=load(cfg['manifest'])
    seen=[r for r in rows if r['split'] in ['train','val']]
    prior={}
    if cfg.get('init_checkpoint'):
        prior=torch.load(cfg['init_checkpoint'],map_location='cpu',weights_only=False)
    state=dict(model=adapter.state_dict(),config=cfg,task='detection',epoch=payload.get('epoch',-1),
        data_usage=sorted({r['usage'] for r in rows}|set(prior.get('data_usage',[]))),temperature=None,
        manifest_sha256=sha256(cfg['manifest']),
        development_groups=sorted({r['group'] for r in seen}|set(prior.get('development_groups',[]))),
        development_image_ids=sorted({r['image_id'] for r in seen}|set(prior.get('development_image_ids',[]))),
        native_checkpoint_sha256=sha256(source),rfdetr_version=version('rfdetr'))
    temporary=out/'best.tmp';torch.save(state,temporary);temporary.replace(out/'best.pt')
    return out/'best.pt'


def fit_rfdetr(cfg):
    seed_all(cfg['seed']);torch.set_num_threads(cfg.get('threads',4))
    dev=device_for(cfg.get('device','auto'))
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(json.dumps(cfg))
    cfg['model']['class_names']=[cfg['group_names'][str(i)] for i in range(1,cfg['model']['classes'])]
    rows=load(cfg['manifest']);check_usage(rows,cfg.get('commercial',False))
    if cfg.get('commercial') and not cfg.get('pretrained_weights_rights_confirmed'):
        raise ValueError('Commercial initialization requires documented weight and data rights')
    if cfg.get('count_unit')=='individual_plant' and any(r.get('count_unit')!='individual_plant' for r in rows):
        raise ValueError('Individual plant counts require individual annotations')
    if cfg.get('resume'):
        prior=json.loads((out/'config.json').read_text())
        for key in ['manifest','model','group_names','seed','batch_size','grad_accum_steps','learning_rate']:
            if cfg.get(key)!=prior.get(key):raise ValueError(f'Resume config changed: {key}')
        env=json.loads((out/'environment.json').read_text())
        if env['manifest_sha256']!=sha256(cfg['manifest']):raise ValueError('Resume manifest changed')
    dataset=out/'coco'
    counts=export_coco(cfg['manifest'],dataset,cfg['group_names'],workers=cfg.get('data_workers',16),
                       commercial=cfg.get('commercial',False))
    write_json(out/'config.json',cfg)
    save(out/'manifest.jsonl',rows)
    write_json(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,
        rfdetr=version('rfdetr'),device=str(dev),manifest_sha256=sha256(cfg['manifest']),partitions=counts))
    from weedanalyzer.models.rfdetr import native_model
    # RF-DETR owns augmentation, optimizer, EMA, scheduler, AMP, logging and checkpoints.
    model_cfg=dict(cfg['model']);model_cfg['resolution']=512 if model_cfg.get('variant','small')=='small' else 576
    model=native_model(model_cfg,pretrained=not bool(cfg.get('init_checkpoint') or cfg.get('resume')))
    if cfg.get('init_checkpoint'):
        state=torch.load(cfg['init_checkpoint'],map_location='cpu',weights_only=False)
        if state['config']['group_names']!=cfg['group_names']:raise ValueError('Fine-tuning class mapping changed')
        # Use native stripped weights for initialization so train() does not restart from COCO.
        initial=out/'finetune_initial.pth'
        torch.save({'model':{k.removeprefix('network.'):v for k,v in state['model'].items()}},initial)
        model.model_config.pretrain_weights=str(initial.resolve())
        # Preserve all development provenance for downstream held-out overlap checks.
        if set(state.get('development_groups',[])) & {r['group'] for r in rows if r['split']=='test'}:
            raise ValueError('Fine-tuning test groups overlap previous development')
    args=dict(dataset_dir=str(dataset.resolve()),output_dir=str(out.resolve()),
        epochs=cfg['epochs'],batch_size=cfg['batch_size'],grad_accum_steps=cfg.get('grad_accum_steps',2),
        lr=cfg['learning_rate'],lr_encoder=cfg.get('lr_encoder',1.5e-4),
        resolution=cfg['model'].get('resolution',768),device=str(dev),
        num_workers=cfg.get('loader_workers',16),seed=cfg['seed'],
        use_ema=True,early_stopping=True,early_stopping_patience=cfg.get('patience',12),
        early_stopping_min_delta=0.,early_stopping_use_ema=True,
        checkpoint_interval=cfg['epochs']+1,run_test=False,eval_max_dets=100,eval_backend='faster_coco_eval',
        multi_scale=False,expanded_scales=False,scale_jitter=False,
        amp_dtype='bf16' if dev.type=='cuda' else None,augmentation_backend='cpu',
        tensorboard=True,wandb=False,mlflow=False,save_dataset_grids=False,
        class_names=cfg['model']['class_names'],progress_bar='tqdm',
        warmup_epochs=1.,lr_scheduler='cosine',notes={'experiment':'WeedAnalyzer EXP-002','manifest_sha256':sha256(cfg['manifest'])})
    if cfg.get('resume'):args['resume']=cfg['resume']
    write_json(out/'train_arguments.json',args)
    model.train(**args)
    del model
    if dev.type=='cuda':torch.cuda.empty_cache()
    return export_checkpoint(cfg)
