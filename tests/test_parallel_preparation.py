import copy
from pathlib import Path
import cv2
import numpy as np
import pytest
from weedanalyzer.datasets.importers import import_cropandweed, mapped_mask
from weedanalyzer.datasets.manifest import validate, split_groups


def make_dataset(root, count=24):
    for folder in ['images', 'labelIds/CropAndWeed', 'bboxes']:
        (root/folder).mkdir(parents=True)
    for index in range(count):
        stem = f'ave-{index//2:04d}-{index:04d}'
        image = np.full((16, 16, 3), index, np.uint8)
        source = np.zeros((16, 16), np.uint8)
        source[2:8, 2:8] = 33
        source[10:14, 10:14] = 7
        assert cv2.imwrite(str(root/'images'/f'{stem}.png'), image)
        assert cv2.imwrite(str(root/'labelIds/CropAndWeed'/f'{stem}.png'), source)
        (root/'bboxes'/f'{stem}.csv').write_text('2,2,8,8,33,4,4\n10,10,14,14,7,12,12\n')


@pytest.mark.parametrize('dtype,labels', [(np.uint8, [0, 7, 33, 255]), (np.uint16, [0, 7, 1000, 65535])])
def test_lookup_matches_reference_for_indexed_masks(tmp_path, dtype, labels):
    rng = np.random.default_rng(42)
    original = np.asarray(labels, dtype=dtype)[rng.integers(0, 4, (64, 64))]
    mapping = dict(zip(labels, [0, 2, 1, 255]))
    source, output = tmp_path/'source.png', tmp_path/'output.png'
    assert cv2.imwrite(str(source), original)
    mapped_mask(source, output, mapping)
    reference = np.full(original.shape, 255, np.uint8)
    for old, new in mapping.items():
        reference[original == old] = new
    assert np.array_equal(cv2.imread(str(output), cv2.IMREAD_UNCHANGED), reference)


def test_unchanged_mask_is_reused_and_truncated_mask_repaired(tmp_path, monkeypatch):
    source, output = tmp_path/'source.png', tmp_path/'output.png'
    assert cv2.imwrite(str(source), np.ones((8, 8), np.uint8))
    mapped_mask(source, output, {1: 1})
    with monkeypatch.context() as patch:
        patch.setattr(cv2, 'imwrite', lambda *args: pytest.fail('unchanged mask rewritten'))
        mapped_mask(source, output, {1: 1})
    output.write_bytes(b'interrupted old PNG')
    mapped_mask(source, output, {1: 1})
    assert np.all(cv2.imread(str(output), cv2.IMREAD_UNCHANGED) == 1)
    assert not list(tmp_path.glob('.*.tmp.png'))


def test_parallel_import_validation_and_split_match_serial(tmp_path):
    root = tmp_path/'data'; make_dataset(root)
    output = tmp_path/'converted'
    mapping = {0: 0, 7: 2, 33: 1}
    serial = import_cropandweed(root, output, mapping, workers=1)
    parallel = import_cropandweed(root, output, mapping, workers=2)
    assert serial == parallel
    assert validate(serial, workers=1) == validate(parallel, workers=2)
    assert split_groups(copy.deepcopy(serial), workers=1) == split_groups(copy.deepcopy(parallel), workers=2)


def test_validation_cache_reuses_files_but_rechecks_partitions(tmp_path, monkeypatch):
    from weedanalyzer.datasets import manifest
    root = tmp_path/'data'; make_dataset(root, 2)
    rows = import_cropandweed(root, tmp_path/'converted', {0: 0, 7: 2, 33: 1})
    cache = {}
    expected = validate(rows, cache=cache)
    with monkeypatch.context() as patch:
        patch.setattr(manifest, 'read_rgb', lambda *args: pytest.fail('unchanged image decoded again'))
        assert validate(rows, cache=cache) == expected
        rows[0]['split'] = 'train'; rows[1]['split'] = 'test'
        with pytest.raises(ValueError, match='group leaks'):
            validate(rows, cache=cache)
    rows[0]['split'] = rows[1]['split'] = None
    mask = Path(rows[0]['mask'])
    changed = np.full((16, 16), 9, np.uint8)
    assert cv2.imwrite(str(mask), changed)
    with pytest.raises(ValueError, match='class IDs invalid'):
        validate(rows, cache=cache)


def test_parallel_workers_propagate_bad_annotation_errors(tmp_path):
    root = tmp_path/'data'; make_dataset(root, 2)
    with pytest.raises(ValueError, match='Unmapped label IDs'):
        import_cropandweed(root, tmp_path/'converted', {0: 0, 33: 1}, workers=2)
