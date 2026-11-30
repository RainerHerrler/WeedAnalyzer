import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from weedanalyzer.datasets.manifest import save
from weedanalyzer.datasets.rfdetr import export_coco
from weedanalyzer.models.rfdetr import convert_prediction


def fixture_manifest(tmp_path):
    rows=[]
    for i,split in enumerate(['train','val','calibration','test']):
        p=tmp_path/f'{i}.png'
        Image.fromarray(np.full((12,20,3),i*40,np.uint8)).save(p)
        rows.append(dict(image_id=str(i),image=str(p),dataset='synthetic',group=str(i),
            split=split,license='test',usage='research_only',count_unit='individual_plant',
            objects=[dict(bbox=[1,2,10,11],label=2)]))
    manifest=tmp_path/'manifest.jsonl';save(manifest,rows)
    return manifest


def test_coco_export_preserves_boxes_and_excludes_holdouts(tmp_path):
    manifest=fixture_manifest(tmp_path)
    counts=export_coco(manifest,tmp_path/'coco',{'1':'other','2':'weed'})
    assert counts=={'train':{'images':1,'boxes':1},'val':{'images':1,'boxes':1}}
    content=json.loads((tmp_path/'coco/train/_annotations.coco.json').read_text())
    assert content['annotations'][0]['bbox']==[1.,2.,9.,9.]
    assert content['annotations'][0]['category_id']==2
    assert content['categories'][0]['id']==1
    assert not (tmp_path/'coco/test').exists()
    assert not (tmp_path/'coco/calibration').exists()
    assert (tmp_path/'coco/train/0000001.png').resolve()==tmp_path/'0.png'
    # Repeat cannot silently replace the source image.
    export_coco(manifest,tmp_path/'coco',{'1':'other','2':'weed'})


def test_coco_rejects_unknown_class(tmp_path):
    manifest=fixture_manifest(tmp_path)
    with pytest.raises(ValueError,match='Unknown class'):
        export_coco(manifest,tmp_path/'coco',{'1':'other'})


def test_rfdetr_zero_based_predictions_become_foreground_labels():
    p=SimpleNamespace(confidence=np.array([.2,.9]),class_id=np.array([0,8]),
                      xyxy=np.array([[0,0,1,1],[2,2,4,4]]))
    result=convert_prediction(p,'cpu',1)
    assert result['labels'].tolist()==[9]
    assert result['boxes'].tolist()==[[2.,2.,4.,4.]]
    empty=SimpleNamespace(confidence=np.array([]),class_id=np.array([],int),xyxy=np.empty((0,4)))
    assert convert_prediction(empty,'cpu')['boxes'].shape==(0,4)


def test_rfdetr_discards_no_object_slot():
    p=SimpleNamespace(confidence=np.array([.9,.8]),class_id=np.array([9,0]),
                      xyxy=np.array([[0,0,1,1],[2,2,4,4]]))
    result=convert_prediction(p,'cpu',100,num_classes=9)
    assert result['labels'].tolist()==[1]
