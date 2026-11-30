"""Shared trainer with resumable optimizer/scheduler/scaler/RNG and best export."""
import argparse
import copy
import json
import platform
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from weedanalyzer.datasets.manifest import load, validate, check_usage
from weedanalyzer.datasets.torchdata import SegmentationData, DetectionData, detection_collate
from weedanalyzer.models import segmentation, detection
from weedanalyzer.utils.io import config, seed_all, device_for, rng_state, restore_rng, sha256, write_json


def seg_loss(logits, labels):
    valid = labels != 255
    if not valid.any():
        return logits.sum()*0
    ce = F.cross_entropy(logits, labels, ignore_index=255)
    p = logits.softmax(1)[:, 1]*valid
    y = (labels == 1).float()
    dice = 1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
    return ce+dice


def fit(cfg, task='segmentation'):
    if task == 'detection' and cfg['model']['architecture'] == 'rfdetr':
        from weedanalyzer.training.rfdetr import fit_rfdetr
        return fit_rfdetr(cfg)
    seed_all(cfg['seed'])
    torch.hub.set_dir(str(Path(cfg.get('torch_cache', 'data/torch_cache')).resolve()))
    torch.set_num_threads(cfg.get('threads', 4))
    device = device_for(cfg.get('device', 'auto'))
    rows = load(cfg['manifest'])
    stats = validate(rows, workers=cfg.get('data_workers', 1))
    check_usage(rows, cfg.get('commercial', False))
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
    write_json(out/'config.json', cfg)
    write_json(out/'data_statistics.json', stats)
    write_json(out/'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
        device=str(device), manifest_sha256=sha256(cfg['manifest']),
        sources=sorted({r['dataset'] for r in rows}), usage=sorted({r['usage'] for r in rows})))
    shutil.copyfile(cfg['manifest'], out/'manifest.jsonl')
    train_rows, val_rows = ([r for r in rows if r.get('split') == split] for split in ['train', 'val'])
    is_seg = task == 'segmentation'
    if not is_seg and cfg.get('count_unit') == 'individual_plant':
        if any(r.get('count_unit') != 'individual_plant' for r in rows if r.get('objects') is not None):
            raise ValueError('Individual plant count requires verified individual annotations')
    model_cfg = cfg['model']
    if cfg.get('commercial') and (model_cfg.get('pretrained') or model_cfg.get('pretrained_detector')) and not cfg.get('pretrained_weights_rights_confirmed'):
        raise ValueError('Commercial run requires documented rights for external pretrained weights')
    if not is_seg and any(o['label'] >= model_cfg['classes'] for r in rows for o in r.get('objects') or []):
        raise ValueError('Detection label outside configured class head')
    seen_groups = {r['group'] for r in rows if r.get('split') in ['train', 'val']}
    seen_ids = {r['image_id'] for r in rows if r.get('split') in ['train', 'val']}
    model = (segmentation if is_seg else detection).build(model_cfg, download=not bool(cfg.get('resume') or cfg.get('init_checkpoint'))).to(device)
    if cfg.get('init_checkpoint'):
        initial = torch.load(cfg['init_checkpoint'], map_location='cpu', weights_only=False)
        old_cfg = initial['config']
        if not is_seg and old_cfg.get('group_names', {}) != cfg.get('group_names', {}):
            raise ValueError('Fine-tuning detector class names/IDs changed; explicit head migration required')
        if old_cfg['model']['classes'] != model_cfg['classes']:
            raise ValueError('Fine-tuning requires identical label head; explicitly migrate changed heads')
        model.load_state_dict(initial['model'])
        old_usage = initial.get('data_usage', ['unverified'])
        seen_groups |= set(initial.get('development_groups', []))
        seen_ids |= set(initial.get('development_image_ids', []))
        if cfg.get('commercial') and any(u != 'commercial_permitted' for u in old_usage):
            raise ValueError('Research-only pretrained checkpoint in commercial run')
    else:
        old_usage = []
    data_usage = sorted(set(old_usage) | {r['usage'] for r in rows})
    if is_seg:
        datasets = [SegmentationData(r, cfg['size'], i == 0) for i, r in enumerate([train_rows, val_rows])]
    else:
        instance = model_cfg['architecture'] == 'maskrcnn'
        datasets = [DetectionData(r, instance, i == 0) for i, r in enumerate([train_rows, val_rows])]
    # workers=0 preserves augmentation RNG across exact epoch-boundary resumes.
    loaders = [DataLoader(d, batch_size=cfg['batch_size'], shuffle=i == 0, num_workers=0,
                           collate_fn=None if is_seg else detection_collate) for i, d in enumerate(datasets)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg.get('weight_decay', .0001))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.get('lr_step', 10), gamma=.5)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and cfg.get('amp', True))
    best, bad_epochs, start = float('inf'), 0, 0
    history = []
    if cfg.get('resume'):
        state = torch.load(cfg['resume'], map_location='cpu', weights_only=False)
        for key in ['model', 'size', 'batch_size', 'learning_rate', 'manifest', 'seed',
                    'selection_metric', 'group_names', 'count_unit', 'weed_labels']:
            if state['config'].get(key) != cfg.get(key):
                raise ValueError(f'Resume config changed: {key}')
        if state['manifest_sha256'] != sha256(cfg['manifest']):
            raise ValueError('Resume manifest content changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'])
        start, best, bad_epochs, history = state['epoch']+1, state['best'], state['bad_epochs'], state['history']
        data_usage = state['data_usage']
        seen_groups |= set(state.get('development_groups', []))
        seen_ids |= set(state.get('development_image_ids', []))
    writer = SummaryWriter(str(out/'tensorboard'))
    for epoch in range(start, cfg['epochs']):
        losses = []
        for training, loader in zip([True, False], loaders):
            model.train(training)
            total, n = 0., 0
            val_predictions, val_targets = [], []
            for step, (images, targets) in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=scaler.is_enabled()):
                    if is_seg:
                        images, targets = images.to(device), targets.to(device)
                        loss = seg_loss(model(images), targets)
                    else:
                        images = [x.to(device) for x in images]
                        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                        if training:
                            loss = sum(model(images, targets).values())
                        else:
                            # Validation selection uses count MAE; AP measured separately on held-out sets.
                            predictions = model(images)
                            if cfg.get('selection_metric') == 'map':
                                val_predictions.extend({k: v.detach().cpu() for k, v in p.items() if k in ['boxes', 'labels', 'scores']} for p in predictions)
                                val_targets.extend({k: v.detach().cpu() for k, v in t.items() if k in ['boxes', 'labels', 'iscrowd', 'area']} for t in targets)
                            loss = torch.tensor(np.mean([abs(int((p['scores'] >= cfg.get('score_threshold', .5)).sum())-len(t['boxes']))
                                                        for p, t in zip(predictions, targets)]), device=device)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training/validation loss')
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    scaler.step(optimizer); scaler.update()
                total += float(loss.detach())*len(images); n += len(images)
                if training and (step+1) % cfg.get('log_every', 20) == 0:
                    print(json.dumps(dict(epoch=epoch, step=step+1, train_loss=total/n)), flush=True)
            if not training and not is_seg and cfg.get('selection_metric') == 'map':
                from torchmetrics.detection.mean_ap import MeanAveragePrecision
                metric = MeanAveragePrecision()
                metric.update(val_predictions, val_targets)
                validation_map = float(metric.compute()['map'])
                losses.append(1-validation_map)
            else:
                losses.append(total/n)
        scheduler.step()
        improved = losses[1] < best
        best, bad_epochs = (losses[1], 0) if improved else (best, bad_epochs+1)
        entry = dict(epoch=epoch, train_loss=losses[0], validation_loss=losses[1], lr=optimizer.param_groups[0]['lr'])
        if not is_seg and cfg.get('selection_metric') == 'map': entry['validation_map'] = validation_map
        history.append(entry)
        for k, v in entry.items():
            if k != 'epoch': writer.add_scalar(k, v, epoch)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(), rng=rng_state(), epoch=epoch, best=best, bad_epochs=bad_epochs,
                     config=cfg, history=history, task=task, temperature=None, data_usage=data_usage,
                     manifest_sha256=sha256(cfg['manifest']), development_groups=sorted(seen_groups),
                     development_image_ids=sorted(seen_ids))
        temporary = out/'last.tmp'; torch.save(state, temporary); temporary.replace(out/'last.pt')
        if improved:
            shutil.copyfile(out/'last.pt', out/'best.pt')
        write_json(out/'history.json', history)
        print(json.dumps(entry), flush=True)
        if bad_epochs >= cfg.get('patience', 10): break
    writer.close()
    if is_seg:
        state = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model']); model.cpu().eval()
        example = torch.zeros(1, 3, cfg['size'], cfg['size'])
        traced = torch.jit.trace(model, example, check_trace=False)
        traced.save(str(out/'best.torchscript.pt'))
    from weedanalyzer.utils.visualization import plot_history
    plot_history(history, out/'learning_curve.png')
    return out/'best.pt'


def main(task='segmentation'):
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume')
    a = p.parse_args(); cfg = config(a.config)
    if a.resume: cfg['resume'] = a.resume
    fit(cfg, task)
