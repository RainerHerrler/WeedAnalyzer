# Scope of the source-code license

LICENSE (MIT) applies to the original implementation, tests, configurations and
original project documentation in this source release. External datasets, original third-party source snapshots, downloaded
weights and trained model artifacts are not included in that grant or in the
source archive. Dependencies retain their own licenses.

- CropAndWeed: AIT custom non-commercial terms. Images/annotations and modified
  datasets must not be redistributed. Derived trained models may not be used
  commercially. Obtain the data directly from the official source using the
  supplied downloader. Cite Steininger et al., WACV 2023. Terms:
  https://github.com/cropandweed/cropandweed-dataset/blob/main/LICENCE
- CWFID: non-commercial research; cite Haug and Ostermann. Terms:
  https://github.com/cwfid/dataset#use
- Campaneta: data license CC BY 4.0 according to the Zenodo records. The article
  license is different. No images are included in the source release.
- torchvision: BSD 3-Clause; segmentation-models-pytorch: MIT. Retain upstream
  notices when distributing dependency binaries.
- Generic pretrained weights have their own training-data/use conditions:
  https://docs.pytorch.org/vision/0.21/models.html
  Their classes are not weed-species models. For transfer learning, the code
  replaces their classification head before supervised weed training.

The open-source license of the code does not convert the research-only dataset
or derived model weights into commercially unrestricted assets. Dataset/model
provenance is preserved in manifests, checkpoints and model documentation.

- RF-DETR: the pinned `rfdetr==1.12.1` package and Small/Medium detection variants
  are Apache-2.0; upstream notices and variant-specific terms remain applicable:
  https://github.com/roboflow/rf-detr . No `rfdetr[plus]` models are used.
  CropAndWeed research-only restrictions still apply to the resulting weed model.

## Data and trained models: not included, research use only

- This repository contains **no images, annotations, trained weights or
  checkpoints**. All results reported in the README were obtained on
  CropAndWeed (non-commercial terms, see above) and must be reproduced by
  downloading the data from the official source.
- Weights trained on CropAndWeed are derived from non-commercial data and may not
  be used commercially or redistributed. They are therefore not published here.
- SegFormer (MiT encoders, via segmentation-models-pytorch): the ImageNet
  pre-trained MiT weights are provided by NVIDIA under a research-only license
  (NVIDIA Source Code License-NC). The code is MIT, the weights are not.
- Reports and figures in this repository are generated from numbers and
  schematic drawings only; they contain no CropAndWeed images.
- Results are research prototypes on agricultural field-crop data. They are not
  validated for orchard tree strips and not suitable for commercial products.
