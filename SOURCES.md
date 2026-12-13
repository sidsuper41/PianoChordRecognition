# Course connections and sources

The models use PyTorch layers and explicit training loops. Lectures 21 and 22
implement the relevant ideas with NumPy; this project adapts the concepts, not
their complete numerical engine. The lecture notebooks are not included.

## Course material

- Jeff Hurley, ECE 4580, Lecture 21, *CNNs and Learned Filtering*, Fall 2026: convolution, ReLU, pooling, feature tensors, and gradient-based learning. These concepts are used in `models.py` and `train.py`.
- Jeff Hurley, ECE 4580, Lecture 22, *Architectures and Transfer*, Fall 2026: residual blocks, BatchNorm behavior, frozen-feature transfer, and fine-tuning. These concepts are used in `BasicBlock`, `ResNet18`, and the two training phases.
- Jeff Hurley, ECE 4580, Lecture 29, *Review Workshop*, and Lecture 30, *Final Day*, Fall 2026: data splitting, leakage checks, validation choices, reproducibility, and limitations. These inform the session split and evaluation workflow.

The ROI/letterbox capture design, grouped clip/session measurements, validation threshold, and software guards are project choices. They should not be described as verbatim professor code. 

## External references

1. K. He, X. Zhang, S. Ren, and J. Sun. "Deep Residual Learning for Image Recognition." CVPR, 2016, pp. 770-778. DOI: 10.1109/CVPR.2016.90. [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). Source for the ResNet18 residual architecture.

2. J. Yosinski, J. Clune, Y. Bengio, and H. Lipson. "How transferable are features in deep neural networks?" NeurIPS, 2014. [Paper](https://arxiv.org/abs/1411.1792). Background for comparing pretrained features with a model trained from scratch; it does not establish performance on this piano dataset.

3. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei. "ImageNet: A Large-Scale Hierarchical Image Database." CVPR, 2009. [Paper](https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf). Source dataset for the pretrained initialization, not the six piano labels.

4. A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." NeurIPS, 2019. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html). Framework used for layers, gradients, and optimization.

5. C. Shorten and T. M. Khoshgoftaar. "A survey on Image Data Augmentation for Deep Learning." Journal of Big Data 6, 60, 2019. DOI: 10.1186/s40537-019-0197-0. [Article](https://link.springer.com/article/10.1186/s40537-019-0197-0). Background for the rotation/brightness ablation. The exact augmentation ranges here are project choices.

6. PyTorch contributors. [Transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial). Reference for freezing a pretrained backbone and fine-tuning with a smaller learning rate. The project's loops are implemented locally.

7. Torchvision contributors. [ResNet18 model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18) and [ResNet source](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py). Consulted for the official pretrained URL, state-dictionary compatibility, normalization, and architecture dimensions. The local implementation was checked against Torchvision using the same official weights during development. Torchvision is not required to run this submission. A high-level model wrapper is not used for project training.

8. J. Lee, B. Doosti, Y. Gu, D. Cartledge, D. J. Crandall, and C. Raphael. "Observing Pianist Accuracy and Form with Computer Vision." WACV, 2019. DOI: 10.1109/WACV.2019.00165. [Author-hosted paper](https://leejang.github.io/papers/leejang_wacv2019.pdf), [publisher record](https://ieeexplore.ieee.org/document/8658842/). Domain background: their audiovisual system detects pressed notes and fingerings. The present project uses a narrower six-shape classification task and does not implement their detector or use audio as model input.

9. K. Su, X. Liu, and E. Shlizerman. "Audeo: Audio Generation for a Silent Performance Video." NeurIPS, 2020. [Conference paper record](https://papers.neurips.cc/paper_files/paper/2020/hash/227f6afd3b7f89b96c4bb91f95d50f6d-Abstract.html), [author manuscript](https://arxiv.org/abs/2006.14348). Domain background: video is converted to a piano-roll representation, refined using temporal information, and used for sound generation. This project does not reproduce that pipeline or compare classification accuracy with its transcription results.

## Pretrained initialization and data

Official initial weights: https://download.pytorch.org/models/resnet18-f37072fd.pth. The file's SHA-256 prefix is checked against `f37072fd`; each trained checkpoint also records the complete initialization hash. The six-class head is newly initialized.

Inputs use ImageNet RGB mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225]. Spatial preprocessing deliberately differs from the standard ImageNet resize-and-center-crop recipe: this project selects the keyboard ROI and fits it into a 224 by 224 canvas while preserving aspect ratio, so the required keys remain visible. Training may rotate by up to five degrees and change brightness by up to 20%; validation and test images receive neither augmentation nor horizontal flips.

Piano data source: 180 recordings in 15 sessions by Sidharth Kaushik, of one player and one piano. No public piano dataset or externally labeled piano images are used. There is no public dataset license to cite; the recordings are intended for this course submission. The supplied recordings are 1,920 by 1,080 pixels; the image manifest and per-session metadata document the extraction and capture conditions. This package does not assert a public redistribution license for recordings or supplied pretrained weights.
