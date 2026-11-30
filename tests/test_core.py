import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from weedanalyzer.datasets.importers import import_cwfid, import_cropandweed, import_yolo_boxes, import_reference, mapped_mask, record
from weedanalyzer.datasets.manifest import validate, split_groups, save, load, check_usage
from weedanalyzer.utils.calibration import coverage
from weedanalyzer.utils.io import write_json


def png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True); assert cv2.imwrite(str(path), array)
    return path


def test_coverage():
    mask = np.array([[1, 0], [1, 0]], np.uint8)
    assert coverage(mask, np.ones((2, 2), bool)) == 50
    assert coverage(mask, np.array([[1, 0], [1, 0]], bool)) == 100
    assert coverage(mask, np.ones((2, 2), bool), np.array([[3, 1], [3, 1]])) == 75
    with pytest.raises(ValueError): coverage(mask, np.zeros((2, 2), bool))
    with pytest.raises(ValueError): coverage(np.full((2, 2), 255), np.ones((2, 2)))
    with pytest.raises(ValueError): coverage(mask, np.ones((3, 3)))


def test_cwfid(tmp_path):
    image = png(tmp_path/'images/001_image.png', np.full((4, 4, 3), 100, np.uint8))
    ann = np.zeros((4, 4, 3), np.uint8); ann[0, 0] = [0, 0, 255]; ann[0, 1] = [0, 255, 0]
    png(tmp_path/'annotations/001_annotation.png', ann)
    rows = import_cwfid(tmp_path, tmp_path/'converted')
    mask = cv2.imread(rows[0]['mask'], 0)
    assert mask[0, 0] == 1 and mask[0, 1] == 2
    assert rows[0]['objects'] is None
    validate(rows)
    with pytest.raises(ValueError): check_usage(rows, commercial=True)


def test_mapping_does_not_invent_labels(tmp_path):
    p = png(tmp_path/'m.png', np.array([[0, 7], [8, 255]], np.uint8))
    mapped_mask(p, tmp_path/'out.png', {0: 0, 7: 1, 8: 2, 255: 255})
    assert cv2.imread(str(tmp_path/'out.png'), 0).tolist() == [[0, 1], [2, 255]]
    with pytest.raises(ValueError): mapped_mask(p, tmp_path/'bad.png', {0: 0})


def test_cropandweed(tmp_path):
    png(tmp_path/'images/ave-0001-0001.png', np.zeros((10, 10, 3), np.uint8))
    png(tmp_path/'labelIds/CropAndWeed/ave-0001-0001.png', np.ones((10, 10), np.uint8))
    bbox = tmp_path/'bboxes/CropAndWeed/ave-0001-0001.csv'; bbox.parent.mkdir(parents=True)
    bbox.write_text('1,1,5,5,1,3,3\n')
    rows = import_cropandweed(tmp_path, tmp_path/'mapped', {1: 1})
    assert rows[0]['group'] == 'cropandweed:ave-0001'
    assert rows[0]['objects'][0]['stem'] == [3, 3]
    validate(rows)


def test_yolo_no_pseudomask(tmp_path):
    image = png(tmp_path/'i.png', np.zeros((10, 20, 3), np.uint8))
    (tmp_path/'a.txt').write_text('0 .5 .5 .5 .5\n')
    pairs = tmp_path/'pairs.csv'; pairs.write_text(f'image,label,group,site\n{image},{tmp_path}/a.txt,plot1,site1\n')
    rows = import_yolo_boxes(pairs, {0: 1})
    assert rows[0]['mask'] is None and rows[0]['objects'][0]['bbox'] == [5, 2.5, 15, 7.5]
    validate(rows)


def test_leakage(tmp_path):
    rows = []
    for i in range(30):
        image = png(tmp_path/f'{i}.png', np.full((3, 3, 3), i, np.uint8))
        rows.append(record(image, 'test', f'plot:{i//2}', 'test', 'synthetic_only'))
    split_groups(rows)
    for group in {r['group'] for r in rows}:
        assert len({r['split'] for r in rows if r['group'] == group}) == 1
    rows[0]['split'] = 'different'
    with pytest.raises(ValueError): validate(rows)


def test_json_export(tmp_path):
    p = tmp_path/'result.json'; write_json(p, {'plant_count': None, 'plants_per_m2': None, 'coverage_percent': 50.})
    assert json.loads(p.read_text())['plants_per_m2'] is None
    with pytest.raises(ValueError): write_json(p, {'bad': float('nan')})


def test_reference_data_is_not_supervision(tmp_path):
    png(tmp_path/'i.png', np.zeros((3, 3, 3), np.uint8))
    csv = tmp_path/'reference.csv'
    csv.write_text('image_id,image,measurement_id,site,plot,sequence,timestamp,treatment,coverage_percent\ni,i.png,m,s,p,q,2026-11-23T10:00:00Z,control,25\n')
    with pytest.raises(ValueError): import_reference(csv)
    rows = import_reference(csv, True)
    assert rows[0]['mask'] is None and rows[0]['reference_coverage_percent'] == 25
    validate(rows)


def test_detection_rejects_missing_masks(tmp_path):
    from weedanalyzer.datasets.torchdata import DetectionData
    row = {'objects': [{'bbox': [0, 0, 1, 1], 'label': 1}]}
    with pytest.raises(ValueError): DetectionData([row], instance=True)


def test_bonitur_contract_without_trained_model():
    import torch
    from weedanalyzer.inference.bonitur import Bonitur
    b = Bonitur.__new__(Bonitur)
    mask = np.array([[0, 1], [1, 0]], np.uint8)
    b.predict_mask = lambda rgb: (mask, np.ones((5, 2, 2), np.float32)/5)
    b.temperature = None; b.unknown_threshold = .6; b.detector = None; b.version = 'test'; b.data_usage = []
    result, _ = b.assess(np.full((2, 2, 3), 100, np.uint8), 'test', roi=np.ones((2, 2), bool))
    assert result['coverage_percent'] == 50
    assert result['plant_count'] is None and result['plants_per_m2'] is None and result['confidence'] is None
    assert 'metric_calibration_missing' in result['quality_flags']
    with pytest.raises(ValueError):
        b.assess(np.zeros((2, 2, 3), np.uint8), 'test', {'area_m2': 1}, roi=np.ones((2, 2), bool))


def test_matching_is_one_to_one():
    import torch
    from weedanalyzer.evaluation.detection import match
    prediction = dict(boxes=torch.tensor([[0., 0., 5., 5.], [0., 0., 5., 5.]]),
                      labels=torch.tensor([1, 1]), scores=torch.tensor([.9, .8]))
    target = dict(boxes=torch.tensor([[0., 0., 5., 5.]]), labels=torch.tensor([1]))
    assert match(prediction, target).tolist() == [True, False]


def test_metrics_ignore_unknown_and_absent_classes():
    from weedanalyzer.evaluation.metrics import confusion, segmentation, regression
    truth = np.array([[0, 1], [255, 1]])
    pred = np.array([[0, 1], [4, 0]])
    metrics = segmentation(confusion(truth, pred))
    assert metrics['iou'][1] == .5
    assert metrics['iou'][4] is None
    assert regression([10, 30], [15, 25]) == {'n': 2, 'mae': 5., 'rmse': 5., 'bias': 0.}


def test_duplicate_image_across_splits_is_rejected(tmp_path):
    image = png(tmp_path/'same.png', np.zeros((4, 4, 3), np.uint8))
    r = record(image, 'test', 'one', 'test', 'synthetic_only', split='train')
    other = dict(r, image_id='other', group='two', split='test')
    with pytest.raises(ValueError, match='Identical image'): validate([r, other])


def test_species_mapping_uses_train_only_and_keeps_other_weeds():
    from weedanalyzer.datasets.weed_species import species_manifest
    rows = [dict(dataset='cropandweed', split='train', objects=[dict(source_label=33, label=1)]*9),
            dict(dataset='cropandweed', split='test', objects=[dict(source_label=52, label=1)]*20)]
    mapped, spec = species_manifest(rows, {33:'White goosefoot',52:'Field bindweed'}, max_species=3)
    assert spec['source_to_detection'] == {33:2}
    assert mapped[0]['objects'][0]['label'] == 2
    assert mapped[1]['objects'][0]['label'] == 1
    assert rows[0]['objects'][0]['label'] == 1
    assert mapped[0]['count_unit'] == 'individual_plant'


def test_cropandweed_separates_species_boxes_from_semantic_classes(tmp_path):
    png(tmp_path/'images/ave-0001-0001.png', np.zeros((10,10,3),np.uint8))
    png(tmp_path/'labelIds/CropAndWeed/ave-0001-0001.png', np.full((10,10),33,np.uint8))
    p = tmp_path/'bboxes/ave-0001-0001.csv'; p.parent.mkdir()
    p.write_text('1,1,5,5,33,3,3\n')
    rows = import_cropandweed(tmp_path, tmp_path/'mapped', {33:1}, detection_mapping={33:4})
    assert np.unique(cv2.imread(rows[0]['mask'],0)).tolist() == [1]
    assert rows[0]['objects'][0]['label'] == 4


def test_range_reader_retries_without_duplicating_or_skipping_bytes(monkeypatch):
    import re
    from weedanalyzer.utils.download import HTTPRangeReader
    payload=b'abcdefgh'; calls=[]
    class Response:
        status=206
        def __init__(self,start,end):
            self.start,self.end=start,end
            self.headers={'Content-Range':f'bytes {start}-{end}/8'}
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read(self): return payload[self.start:self.end+1]
    def urlopen(request,timeout):
        start,end=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',request.get_header('Range')).groups())
        calls.append((start,end))
        if len(calls)==1: raise OSError('transient network failure')
        return Response(start,min(end,7))
    monkeypatch.setattr('urllib.request.urlopen',urlopen)
    reader=HTTPRangeReader('https://example.invalid/archive',max_bytes=8,block_size=4)
    assert reader.read(3)+reader.read(5)==payload
    assert reader.read(1)==b''
    assert calls==[(0,3),(0,3),(4,7)]


def test_source_package_excludes_restricted_data_and_weights(tmp_path):
    import runpy
    import zipfile
    module=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/package_source.py'))
    path=module['package'](str(tmp_path/'source.zip'))
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
    assert any(p.endswith('/LICENSE') for p in names)
    assert not any('/data/' in p or '/outputs/' in p or '/.test-deps/' in p for p in names)
    assert not any(p.endswith(('.pt','.png','.jpg','.docx','.pdf')) for p in names)


def test_standalone_plant_inference_keeps_species_and_null_density():
    import torch
    from weedanalyzer.inference.plants import prediction_record
    p=dict(boxes=torch.tensor([[0.,0.,4.,4.],[5.,5.,9.,9.]]),labels=torch.tensor([2,1]),scores=torch.tensor([.8,.2]))
    cfg=dict(model={'classes':3},group_names={'2':'Creeping thistle'},weed_labels=[1,2],count_unit='individual_plant')
    result=prediction_record(p,'test',cfg)
    assert result['plant_count']==1
    assert result['counts_by_species']=={'Creeping thistle':1}
    assert result['plants_per_m2'] is None
    assert result['detections'][0]['calibrated_probability'] is None


def test_discard_archives_retains_extracted_data_and_unrelated_files(tmp_path, monkeypatch):
    import importlib
    import io
    import tarfile
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('download_cropandweed')
    monkeypatch.setattr(module, 'request', lambda url: io.BytesIO(b'official source metadata'))
    calls = []
    def fake_download(url, destination):
        calls.append(url)
        with tarfile.open(destination, 'w') as archive:
            payload = b'original image bytes'
            member = tarfile.TarInfo('images/'+destination.stem+'.jpg')
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    monkeypatch.setattr(module, 'download', fake_download)
    archives = tmp_path/'archives'; archives.mkdir()
    unrelated = archives/'unrelated.tar'; unrelated.write_bytes(b'keep me')
    module.main(tmp_path, discard_archives=True)
    assert len(calls) == 5
    assert len(list((tmp_path/'images').glob('*.jpg'))) == 5
    assert list(archives.glob('*.tar')) == [unrelated]
    assert unrelated.read_bytes() == b'keep me'
    audit = json.loads((tmp_path/'archive_checksums.json').read_text())
    assert len(audit) == 5 and all(len(r['sha256']) == 64 for r in audit)
    calls.clear()
    module.main(tmp_path, discard_archives=True)
    assert calls == []


def test_segformer_builds_and_runs():
    torch = pytest.importorskip('torch')
    from weedanalyzer.models import segmentation
    if not hasattr(segmentation.smp, 'Segformer'):
        pytest.skip('smp without Segformer')
    model = segmentation.build({'architecture': 'segformer', 'encoder': 'mit_b0', 'classes': 5}, download=False).eval()
    out = model(torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 5, 64, 64)
    with pytest.raises(ValueError):
        segmentation.build({'architecture': 'segformer', 'encoder': 'resnet18'}, download=False)
