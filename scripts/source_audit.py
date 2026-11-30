"""Read primary metadata and probe official downloads without bulk data transfer."""
import json
import urllib.request
from pathlib import Path


def fetch(url, limit=2_000_000):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'WeedAnalyzer research source audit'}), timeout=40) as r:
        return r.read(limit)


def main():
    results = {}
    for name, url in {
        'cwfid_tree': 'https://api.github.com/repos/cwfid/dataset/git/trees/master?recursive=1',
        'cwfid_releases': 'https://api.github.com/repos/cwfid/dataset/releases',
        'campaneta1': 'https://zenodo.org/api/records/15826915',
        'campaneta2': 'https://zenodo.org/api/records/17214769',
    }.items():
        try: results[name] = json.loads(fetch(url))
        except Exception as exc: results[name] = {'error': str(exc)}
    for name, url in {
        'cwfid_license': 'https://raw.githubusercontent.com/cwfid/dataset/master/README.md',
        'cnw_license': 'https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/LICENCE',
        'cnw_labels': 'https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/cnw/utilities/datasets.py',
    }.items():
        try: results[name] = fetch(url).decode()
        except Exception as exc: results[name] = {'error': str(exc)}
    results['probes'] = {}
    urls = ['https://vitro-testing.com/wp-content/uploads/2022/12/'+x+'.tar' for x in
            ['cropandweed_annotations','cropandweed_images1of4','cropandweed_images2of4','cropandweed_images3of4','cropandweed_images4of4']]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'Range': 'bytes=0-511', 'User-Agent': 'WeedAnalyzer source audit'})
            with urllib.request.urlopen(req, timeout=30) as r:
                results['probes'][url] = dict(status=r.status, content_type=r.headers.get('Content-Type'),
                    content_length=r.headers.get('Content-Length'), content_range=r.headers.get('Content-Range'),
                    prefix_hex=r.read(32).hex())
        except Exception as exc: results['probes'][url] = {'error': str(exc)}
    Path('outputs/audit').mkdir(parents=True, exist_ok=True)
    Path('outputs/audit/source_checks.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print({k: ('error' if isinstance(v, dict) and 'error' in v else 'ok') for k,v in results.items()})

if __name__ == '__main__': main()
