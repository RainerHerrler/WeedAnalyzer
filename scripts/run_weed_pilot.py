"""Short real-data preflight; A100 is used only after this completes."""
import json
from pathlib import Path
import time
from configure_weed_pretraining import configure
from weedanalyzer.training.engine import fit
from weedanalyzer.evaluation.evaluate import evaluate
from weedanalyzer.utils.io import config, write_json


def main():
    started=time.perf_counter()
    configure('data/cropandweed_preview','configs/weed_pretraining',epochs=1,max_species=5)
    output=Path('outputs/weed_pretraining'); output.mkdir(parents=True,exist_ok=True)
    cfg=config('configs/weed_pretraining/pilot_detection.yaml')
    best=fit(cfg,'detection')
    # Preview test is exploratory only; the final full-data test is reserved for the A100 experiment.
    metrics=evaluate(best,cfg['manifest'],output/'pilot_detection_test',task='detection',device='cpu')
    report=dict(real_data=True,synthetic=False,epochs=1,device='cpu',checkpoint=str(best),
                elapsed_seconds=time.perf_counter()-started,
                purpose='technical transfer-learning preflight, not final scientific test',
                test_metrics=metrics)
    write_json(output/'pilot_verification.json',report)
    print('REAL-DATA PILOT COMPLETE; A100 handoff can begin',flush=True)

if __name__=='__main__': main()
