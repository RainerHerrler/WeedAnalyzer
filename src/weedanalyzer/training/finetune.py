import argparse
from weedanalyzer.utils.io import config
from weedanalyzer.training.engine import fit

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--task', choices=['segmentation', 'detection'], default='segmentation')
    a = p.parse_args(); cfg = config(a.config)
    cfg['init_checkpoint'] = a.checkpoint
    cfg['model']['pretrained'] = False
    fit(cfg, a.task)
