---
title: "Chapter 8 — CNNs in PyTorch"
---

[← Back to Table of Contents](./README.md)

# Chapter 8 — CNNs in PyTorch

> *"Convolutions exploit spatial structure. They're the foundation of all vision models."*

## Topics to Cover

### Conv2d Internals
- `nn.Conv2d`: in_channels, out_channels, kernel_size, stride, padding, dilation, groups
- Output size formula: `(H + 2P - D*(K-1) - 1) / S + 1`
- Parameter count: `out_ch × in_ch × K × K + bias`
- Depthwise separable convolutions (`groups=in_channels`)

### Pooling & Downsampling
- `nn.MaxPool2d`, `nn.AvgPool2d`
- `nn.AdaptiveAvgPool2d` — output-size agnostic
- Strided convolution as learned downsampling

### Building Blocks
- Residual block (ResNet): skip connections
- Bottleneck block: 1×1 → 3×3 → 1×1
- Inverted residual (MobileNet): expand → depthwise → project
- SE block (Squeeze-and-Excitation)

### Modern Architectures
- ResNet / ResNeXt
- EfficientNet
- ConvNeXt — modernizing CNNs with transformer ideas
- Vision Transformer (ViT) hybrid approaches

### Feature Extraction
- Intermediate feature maps via hooks
- `torchvision.models.feature_extraction`
- FPN (Feature Pyramid Network) pattern

### Receptive Field
- Theoretical vs effective receptive field
- Dilated convolutions for larger receptive field
- Computing receptive field for any architecture

### Practical Patterns
- Data augmentation for vision: RandomCrop, Mixup, CutMix
- Batch normalization placement: before vs after activation
- Global average pooling vs flatten + linear

---

*Status: PLANNED — Content to be completed*

[← Previous: Chapter 7 — Loss Functions](./07_loss_functions.md) · **Next: [Chapter 9 — RNNs & LSTMs →](./09_rnns_lstms.md)**
