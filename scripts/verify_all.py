"""Execute tests plus synthetic pipeline, write durable verification evidence."""
import importlib
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path
import pytest
from smoke_test import run


def main():
    status = pytest.main(['-q', 'tests'])
    if status: raise SystemExit(status)
    run(Path('outputs/smoke'), detection=True)
    modules = ['torch', 'torchvision', 'segmentation_models_pytorch', 'cv2', 'numpy', 'pandas', 'sklearn', 'yaml',
               'matplotlib', 'tensorboard', 'torchmetrics', 'pytest']
    versions = {m: getattr(importlib.import_module(m), '__version__', 'unknown') for m in modules}
    versions['python'] = platform.python_version(); versions['platform'] = platform.platform()
    Path('docs/test_environment.json').write_text(json.dumps(versions, indent=2), encoding='utf-8')
    distributions = {d.metadata['Name'].lower(): d.version for d in md.distributions(path=[str(Path('.test-deps').resolve())])}
    # Override versions for actually imported pinned packages, regardless of stale target metadata.
    for m, dist in [('numpy','numpy'),('matplotlib','matplotlib'),('yaml','pyyaml')]:
        distributions[dist] = versions[m]
    Path('docs/test-environment-lock.txt').write_text(''.join(f'{name}=={version}\n' for name,version in sorted(distributions.items())), encoding='utf-8')
    report = json.loads(Path('outputs/smoke/verification.json').read_text())
    report.update(unit_test_exit_code=int(status), date='2026-11-23', environment=versions)
    Path('docs/verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('VERIFIED: unit tests + synthetic CPU pipeline; no scientific validation', flush=True)

if __name__ == '__main__': main()
