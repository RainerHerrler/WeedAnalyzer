import torch
from torch import nn
import segmentation_models_pytorch as smp


class Segmenter(nn.Module):
    def __init__(self, architecture='unet', encoder='resnet18', classes=5, pretrained=False):
        super().__init__()
        constructors = {'unet': smp.Unet, 'deeplabv3plus': smp.DeepLabV3Plus}
        if architecture == 'segformer':
            # Transformer-Encoder (MiT-B0..B5). smp >= 0.4 required. Die ImageNet-Gewichte der MiT-Encoder
            # stammen von NVIDIA (Forschungslizenz): vor kommerzieller Nutzung rechtlich pruefen.
            if not hasattr(smp, 'Segformer'):
                raise ValueError('architecture segformer needs segmentation-models-pytorch with smp.Segformer')
            if not str(encoder).startswith('mit_'):
                raise ValueError('segformer requires an MiT encoder, e.g. mit_b1')
            constructors['segformer'] = smp.Segformer
        if architecture not in constructors:
            raise ValueError(f'Unknown architecture: {architecture}')
        self.network = constructors[architecture](encoder_name=encoder, encoder_weights='imagenet' if pretrained else None,
                                                  in_channels=3, classes=classes)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        return self.network((rgb-self.mean)/self.std)


def build(cfg, download=True):
    return Segmenter(cfg.get('architecture', 'unet'), cfg.get('encoder', 'resnet18'),
                     cfg.get('classes', 5), cfg.get('pretrained', False) and download)
