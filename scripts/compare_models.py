"""Combine already measured runs; makes no claims before real runs exist."""
import argparse
import json
from pathlib import Path
import pandas as pd

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('metrics', nargs='+'); p.add_argument('--output', required=True)
    a = p.parse_args(); rows = []
    for path in a.metrics:
        m = json.loads(Path(path).read_text())
        rows.append(dict(run=path, miou=m['segmentation']['mean_iou'], weed_iou=m['segmentation']['iou'][1],
                         coverage_mae_pp=m.get('coverage_pp', {}).get('mae'), parameters=m['parameter_count'],
                         checkpoint_bytes=m['weights_bytes'], seconds=m['mean_inference_seconds']))
    pd.DataFrame(rows).to_csv(a.output, index=False)
