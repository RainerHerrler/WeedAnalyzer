"""RF-DETR inference adapter for the shared WeedAnalyzer checkpoint/bonitur API."""
import torch
from torch import nn


def native_model(cfg, pretrained=False):
    from rfdetr import RFDETRSmall, RFDETRMedium
    choices = {'small':RFDETRSmall, 'medium':RFDETRMedium}
    variant = cfg.get('variant','small')
    if variant not in choices: raise ValueError(f'Unsupported RF-DETR variant: {variant}')
    options = dict(num_classes=cfg['classes']-1, device='cpu', compile=False,
                   resolution=cfg.get('resolution',768), num_select=cfg.get('max_detections',100))
    if not pretrained: options['pretrain_weights'] = None
    model = choices[variant](**options)
    model.model.class_names = cfg.get('class_names', [str(i) for i in range(1,cfg['classes'])])
    return model


def convert_prediction(prediction, device, max_detections=100, num_classes=None):
    scores=torch.as_tensor(prediction.confidence,device=device,dtype=torch.float32)
    labels=torch.as_tensor(prediction.class_id,device=device,dtype=torch.int64)+1
    boxes=torch.as_tensor(prediction.xyxy,device=device,dtype=torch.float32).reshape(-1,4)
    valid=(labels>=1)
    if num_classes is not None:valid &= labels<=num_classes
    boxes,scores,labels=boxes[valid],scores[valid],labels[valid]
    selected=scores.argsort(descending=True)[:max_detections]
    return dict(boxes=boxes[selected],scores=scores[selected],labels=labels[selected])


class RFDETRAdapter(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.native=native_model(cfg,pretrained=False)
        self.network=self.native.model.model

    def forward(self,images,targets=None):
        if targets is not None: raise ValueError('RF-DETR training uses the dedicated Lightning trainer')
        device=next(self.network.parameters()).device
        self.native.model.device=device
        self.native.model.model=self.network
        predictions=self.native.predict(list(images),threshold=0.,include_source_image=False,antialias=True)
        return [convert_prediction(p,device,self.cfg.get('max_detections',100),self.cfg['classes']-1) for p in predictions]
