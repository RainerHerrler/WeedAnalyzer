"""Bounded HTTP range stream, retrying a failed block without duplicating bytes."""
import io
import re
import urllib.request


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url, max_bytes, block_size=4*1024**2, retries=4):
        self.url, self.max_bytes, self.block_size, self.retries = url, max_bytes, block_size, retries
        self.count, self.transferred, self.total, self.buffer = 0, 0, None, b''

    def readable(self): return True

    def _block(self):
        if self.total is not None and self.count >= self.total: return b''
        end = min(self.count+self.block_size, self.max_bytes)-1
        if end < self.count: raise ValueError('Preview download budget exceeded')
        if self.total is not None: end = min(end, self.total-1)
        last_error = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.count}-{end}',
                    'User-Agent': 'WeedAnalyzer non-commercial research'})
                with urllib.request.urlopen(req, timeout=60) as response:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if response.status != 206 or not match or int(match[1]) != self.count:
                        raise ValueError('Server did not honor exact HTTP range')
                    payload = response.read()
                    if len(payload) != int(match[2])-int(match[1])+1: raise OSError('Truncated range response')
                    self.total = int(match[3]); self.transferred += len(payload)
                    return payload
            except (OSError, ValueError) as exc:
                last_error = exc
                print(f'Retry download block at {self.count}: {type(exc).__name__}', flush=True)
        raise OSError(f'Range download failed at {self.count}') from last_error

    def read(self, size=-1):
        if size < 0: raise ValueError('An explicit bounded read size is required')
        parts = []
        remaining = size
        while remaining:
            if not self.buffer:
                self.buffer = self._block()
                if not self.buffer: break
            take = min(remaining, len(self.buffer))
            parts.append(self.buffer[:take]); self.buffer = self.buffer[take:]
            remaining -= take; self.count += take
        return b''.join(parts)


def ensure_weight_cached(url, directory=None):
    """Cache an official hash-named PyTorch weight file with resumable block IO."""
    from pathlib import Path
    from urllib.parse import urlparse
    import torch
    from weedanalyzer.utils.io import sha256
    directory = Path(directory) if directory else Path(torch.hub.get_dir())/'checkpoints'
    directory.mkdir(parents=True,exist_ok=True)
    filename = Path(urlparse(url).path).name
    target = directory/filename
    expected = re.search(r'-([0-9a-f]{8,64})\.',filename)
    if target.exists():
        if expected and not sha256(target).startswith(expected[1]): raise ValueError(f'Weight hash mismatch: {target}')
        return target
    partial = target.with_suffix(target.suffix+'.part')
    reader = HTTPRangeReader(url,max_bytes=2*1024**3,block_size=4*1024**2)
    if partial.exists(): reader.count=partial.stat().st_size
    with partial.open('ab') as destination:
        while block := reader.read(reader.block_size):
            destination.write(block); destination.flush()
            print(f'Weight cache {filename}: {destination.tell()/1024**2:.0f} MiB',flush=True)
    if expected and not sha256(partial).startswith(expected[1]): raise ValueError(f'Weight hash mismatch: {partial}')
    partial.replace(target)
    return target
