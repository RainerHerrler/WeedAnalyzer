"""Build an inspectable source release without images, datasets or model weights."""
from pathlib import Path
import zipfile


def package(destination='outputs/releases/weedanalyzer-bonitur-source.zip'):
    root=Path(__file__).resolve().parents[1]
    selected=[root/name for name in ['README.md','LICENSE','THIRD_PARTY.md','requirements.txt','requirements-rfdetr.txt','pyproject.toml','.gitignore','bonitur.py']]
    for directory in ['src','scripts','tests','configs']:
        selected.extend(p for p in (root/directory).rglob('*') if p.is_file() and p.suffix in ['.py','.yaml','.json'])
    selected.extend(p for p in (root/'docs').iterdir() if p.is_file() and p.suffix in ['.md','.csv'])
    path=root/destination; path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(selected): archive.write(p,'weedanalyzer-bonitur/'+str(p.relative_to(root)).replace('\\','/'))
    print(f'Packaged {len(selected)} source files: {path}')
    return path

if __name__=='__main__': package()
