"""Inspect a tiny official CWFID sample and CropAndWeed archive headers."""
import io
import json
import tarfile
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from weedanalyzer.datasets.importers import import_cwfid
from weedanalyzer.datasets.manifest import validate
from weedanalyzer.utils.io import write_json


def main():
    result = {}
    root = Path('data/source_samples/cwfid')
    for folder, name in [('images', '001_image.png'), ('annotations', '001_annotation.png')]:
        url = f'https://raw.githubusercontent.com/cwfid/dataset/master/{folder}/{name}'
        target = root/folder/name; target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=40) as response: target.write_bytes(response.read())
        a = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
        result[folder] = {'shape': list(a.shape)}
        if folder == 'annotations': result[folder]['colors_bgr'] = np.unique(a.reshape(-1, 3), axis=0).tolist()
    rows = import_cwfid(root, root/'mapped'); result['cwfid_import'] = validate(rows)
    url = 'https://vitro-testing.com/wp-content/uploads/2022/12/cropandweed_annotations.tar'
    with urllib.request.urlopen(url, timeout=60) as response:
        with tarfile.open(fileobj=response, mode='r|') as archive:
            names = []
            for member in archive:
                names.append(member.name)
                if member.name.endswith('.csv'):
                    if 'bbox_example' not in result: result['bbox_example'] = archive.extractfile(member).read(1000).decode()
                if '/labelIds' in member.name or member.name.startswith('labelIds'):
                    result['semantic_path_example'] = member.name
                    if member.name.endswith('.png'):
                        payload = archive.extractfile(member).read()
                        m = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
                        result['semantic_shape'] = list(m.shape)
                        result['semantic_ids'] = np.unique(m).tolist()
                        break
            result['annotation_archive_first_names'] = names[:5]
    image_url = 'https://vitro-testing.com/wp-content/uploads/2022/12/cropandweed_images1of4.tar'
    with urllib.request.urlopen(image_url, timeout=60) as response:
        with tarfile.open(fileobj=response, mode='r|') as archive:
            for member in archive:
                if member.name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    payload = archive.extractfile(member).read()
                    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                    result['cropandweed_rgb_sample'] = {'archive_path': member.name, 'shape': list(img.shape)}
                    break
    tree = json.loads(Path('outputs/audit/source_checks.json').read_text())['cnw_labels']
    # Parse literal AST only, do not execute downloaded code.
    import ast
    node = ast.parse(tree)
    spec = next(n for n in node.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript)
                and isinstance(n.targets[0].slice, ast.Constant) and n.targets[0].slice.value == 'CropOrWeed2')
    labels = ast.literal_eval(spec.value.args[0])
    mapping = {i: 255 for i in range(100)}; mapping[0] = 0; mapping[255] = 255
    for source in labels[0][2]: mapping[source] = 2
    for source in labels[1][2]: mapping[source] = 1
    write_json('configs/cropandweed_mapping.json', mapping)
    write_json('outputs/audit/sample_inspection.json', result)
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
