"""Independent plant detectors; generic pretrained heads are replaced for weed labels."""
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn, fasterrcnn_resnet50_fpn, fasterrcnn_mobilenet_v3_large_320_fpn,
    MaskRCNN_ResNet50_FPN_Weights, FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


def build(cfg, download=True):
    architecture = cfg.get('architecture', 'maskrcnn')
    if architecture == 'rfdetr':
        from weedanalyzer.models.rfdetr import RFDETRAdapter
        return RFDETRAdapter(cfg)
    choices = {
        'maskrcnn': (maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights),
        'fasterrcnn': (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights),
        'fasterrcnn_mobilenet320': (fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights),
    }
    if architecture not in choices: raise ValueError(architecture)
    constructor, weight_enum = choices[architecture]
    classes = cfg.get('classes', 2)
    kwargs = dict(min_size=cfg.get('size', 512), max_size=cfg.get('max_size', 1024))
    for key in ['box_detections_per_img', 'rpn_pre_nms_top_n_train', 'rpn_post_nms_top_n_train',
                'rpn_pre_nms_top_n_test', 'rpn_post_nms_top_n_test', 'box_score_thresh']:
        if key in cfg: kwargs[key] = cfg[key]
    if cfg.get('pretrained_detector', False) and download:
        from weedanalyzer.utils.download import ensure_weight_cached
        ensure_weight_cached(weight_enum.DEFAULT.url)
        model = constructor(weights=weight_enum.DEFAULT, **kwargs)
        inputs = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(inputs, classes)
        if architecture == 'maskrcnn':
            inputs = model.roi_heads.mask_predictor.conv5_mask.in_channels
            model.roi_heads.mask_predictor = MaskRCNNPredictor(inputs, 256, classes)
        return model
    # During inference/resume no implicit weight download, even if training used COCO initialization.
    return constructor(weights=None, weights_backbone='DEFAULT' if cfg.get('pretrained', False) and download else None,
                       num_classes=classes, **kwargs)
