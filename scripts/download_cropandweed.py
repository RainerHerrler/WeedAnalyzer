"""Download/extract the complete official research dataset for an A100 run.

Explicit regular-file copies prevent archive path traversal. Interrupted downloads
resume at the last completed HTTP-range block. Requires roughly 25 GB free space
when source archives are retained. Data is never included in a source release.
"""
import argparse
from pathlib import Path
import json
import shutil
import tarfile
from weedanalyzer.utils.download import HTTPRangeReader
from weedanalyzer.utils.io import sha256, write_json
from prepare_cropandweed_preview import BASE, LICENSE, LABELS, request


def download(url, destination):
    destination = Path(destination)
    if destination.exists(): return
    partial = destination.with_suffix(destination.suffix+'.part')
    reader = HTTPRangeReader(url, max_bytes=20*1024**3, block_size=8*1024**2)
    if partial.exists(): reader.count = partial.stat().st_size
    with partial.open('ab') as out:
        while block := reader.read(reader.block_size):
            if shutil.disk_usage(destination.parent).free < len(block)+2*1024**3:
                raise OSError('Download stopped: keep at least 2 GiB free on the data volume')
            out.write(block); out.flush()
            print(f'{destination.name}: {out.tell()/1024**2:.0f} MiB', flush=True)
    partial.replace(destination)


def main(root, discard_archives=False):
    root = Path(root); archives = root/'archives'; archives.mkdir(parents=True, exist_ok=True)
    for name,url in [('SOURCE_LICENCE.txt',LICENSE), ('source_labels.txt',LABELS)]:
        with request(url) as response: (root/name).write_bytes(response.read())
    audit_path = root/'archive_checksums.json'
    previous = {r['url']:r for r in json.loads(audit_path.read_text())} if audit_path.exists() else {}
    audit = []
    for stem in ['cropandweed_annotations']+[f'cropandweed_images{i}of4' for i in range(1,5)]:
        path = archives/f'{stem}.tar'
        url = BASE+path.name
        old = previous.get(url)
        if discard_archives and old and old.get('members') and not path.exists():
            if all((root/item['path']).is_file() and (root/item['path']).stat().st_size == item['bytes']
                   for item in old['members']):
                audit.append(old)
                print(f'{path.name}: verified extracted files retained; archive already discarded', flush=True)
                continue
        download(url, path)
        members = []
        with tarfile.open(path, 'r:') as archive:
            for member in archive:
                if not member.isfile(): continue
                p = Path(member.name)
                if member.name.startswith('images/') and p.suffix.lower() in ['.jpg','.png','.jpeg']:
                    target = root/'images'/p.name
                elif member.name.startswith('bboxes/') and p.suffix == '.csv': target = root/'bboxes'/p.name
                elif member.name.startswith('labelIds/CropAndWeed/') and p.suffix == '.png':
                    target = root/'labelIds'/'CropAndWeed'/p.name
                else: continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or target.stat().st_size != member.size:
                    if shutil.disk_usage(target.parent).free < member.size+2*1024**3:
                        raise OSError('Extraction stopped: keep at least 2 GiB free on the data volume')
                    temp = target.with_suffix(target.suffix+'.part')
                    temp.write_bytes(archive.extractfile(member).read()); temp.replace(target)
                members.append(dict(path=str(target.relative_to(root)), bytes=member.size))
        audit.append(dict(url=url, bytes=path.stat().st_size, sha256=sha256(path), members=members,
                          discard_requested=discard_archives))
        write_json(root/'archive_checksums.json', audit)
        if discard_archives:
            path.unlink()
            print(f'{path.name}: checksum recorded, extracted files retained, archive removed', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', default='data/cropandweed')
    p.add_argument('--discard-archives', action='store_true', help='Remove verified source archives after extraction')
    args = p.parse_args()
    main(args.root, args.discard_archives)
