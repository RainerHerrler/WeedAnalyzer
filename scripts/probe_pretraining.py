import json
import os
from pathlib import Path
import torch
from weedanalyzer.utils.io import write_json

report = dict(torch=torch.__version__, cuda=torch.cuda.is_available(), cpus=os.cpu_count(),
              existing_manifests=[str(p) for p in Path('data').rglob('*.jsonl')])
if torch.cuda.is_available(): report['gpu'] = torch.cuda.get_device_name(0)
write_json('outputs/pretraining_hardware.json', report)
print(json.dumps(report, indent=2))
