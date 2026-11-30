"""Species-level detection mapping, independent of five-class semantic masks."""
from collections import Counter
import copy


def species_manifest(rows, names, selected_source_ids=None, max_species=5, min_train_objects=8):
    """Select supported source classes from TRAIN only; remaining weeds retain an explicit other label.

    CropAndWeed source_label IDs are retained. Existing boxes are never filled as masks.
    """
    train = Counter(o['source_label'] for r in rows if r.get('split') == 'train' for o in r.get('objects') or [])
    requested = set(selected_source_ids) if selected_source_ids is not None else set(train)
    candidates = [k for k, count in train.most_common() if k in requested and count >= min_train_objects][:max_species]
    if not candidates: raise ValueError('No requested species with enough training boxes')
    label_map = {source: i+2 for i, source in enumerate(candidates)}
    groups = {'1': 'andere_beikraeuter'} | {str(label_map[k]): names[k] for k in candidates}
    output = copy.deepcopy(rows)
    for r in output:
        if r.get('dataset') != 'cropandweed': raise ValueError('Species mapping supports audited CropAndWeed source IDs only')
        if r.get('objects') is None: continue
        for o in r['objects']:
            o['label'] = label_map.get(o['source_label'], 1)
        r['count_unit'] = 'individual_plant'
    return output, dict(source_to_detection=label_map, group_names=groups, classes=max(label_map.values())+1,
                        selected_by='training annotations only', min_train_objects=min_train_objects,
                        count_unit='individual_plant', unit_basis='CropAndWeed per-plant bbox and stem annotations')
