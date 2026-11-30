"""Ordered, portable process workers for deterministic file preparation."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os


def _initialize_worker():
    import cv2
    cv2.setNumThreads(1)


def ordered_jobs(function, jobs, workers=1, description='Preparation'):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    total = len(jobs)
    if total:
        print(f'{description}: {total} files, {workers} process(es)', flush=True)
    if workers == 1:
        results = map(function, jobs)
        for index, result in enumerate(results, 1):
            if index % 250 == 0 or index == total:
                print(f'{description}: {index}/{total}', flush=True)
            yield result
        return
    thread_keys = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
    previous = {key: os.environ.get(key) for key in thread_keys}
    try:
        os.environ.update({key: '1' for key in thread_keys})
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_initialize_worker) as pool:
            for index, result in enumerate(pool.map(function, jobs, chunksize=8), 1):
                if index % 250 == 0 or index == total:
                    print(f'{description}: {index}/{total}', flush=True)
                yield result
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
