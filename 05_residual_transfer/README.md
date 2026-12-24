# 05 — Residual CNNs, batch normalization, augmentation and transfer learning

**AI-assisted reference implementation for learning and review.** Training and evaluation use real CIFAR-10 via the Hugging Face Parquet loader in Program 04, not generated examples.

### Experiment design
- A residual block is F(x)+x followed by ReLU. Plain and residual variants have the same layer sizes, initialization seed, optimizer, train/validation/test partitions, augmentation and number of epochs; only the additive skip changes. Both apply batch normalization inside blocks, random crop and horizontal flip on training data, and identical fixed normalization on all splits. The optional --ablation also tests plain without BN and augmentation jointly (not independent causal attribution).
- [SqueezeNet 1.1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_1.html), a small pretrained ImageNet CNN, provides transferred features. Replace the final convolutional classifier with ten logits. Compare training the new head alone (frozen) to training that head and the final Fire feature block (partial fine-tuning). Both start at the same ImageNet weights and seed; feature learning rate is 0.0001 and classifier learning rate 0.001. Resize inputs to 96×96 for a short CPU experiment rather than the usual ImageNet 224×224; use the pretrained model's ImageNet normalization.
- Grad-CAM averages score gradients over spatial locations for each channel, weights the final activation maps with those means, sums across channels, applies ReLU and upsamples. We show the 16 channels with highest spatial variance and the normalized heatmap for a held-out example's predicted class, without redistributing the actual source image. Grad-CAM is a coarse explanation, not evidence of causality or object segmentation.

### Run from the repository root

    python 05_residual_transfer/program.py --cache ./data/cifar10

Optional flags: --ablation, --epochs, --transfer-epochs, --threads, --device cuda, and --skip-transfer (explicit partial run). The default downloads the real pretrained weights via torchvision; --weights-file accepts the official file only when its SHA-256 prefix matches b8a52dc0. Shared dataset cache avoids downloading again after Program 04.

### Read the outputs
Console log, metrics.json, comparison.png, feature_maps.png and grad_cam.png give measured loss, accuracy, parameter counts, times and interpretation. Each group is compared using a fixed balanced split; the transfer subset is smaller than the plain/residual group, so don't directly rank the groups against one another. Results are one small CPU run, not full benchmark or proof that one architecture is superior. No dataset images or pretrained/checkpoint weights are committed.

### Sources
- [CIFAR-10 official source](https://www.cs.toronto.edu/~kriz/cifar.html), [pinned HF dataset](https://huggingface.co/datasets/uoft-cs/cifar10).
- [Torchvision SqueezeNet weights and documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_1.html). Torchvision implementation uses BSD-3-Clause; refer to original model/dataset terms for pretrained weights (not redistributed).
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.

### Verified run (CPU, seed 42, three epochs per variant)

The optional combined ablation was enabled. Plain/residual used 1,200/300/300 balanced train/validation/test samples; transfer used 500/200/200. The official SqueezeNet weight file's full SHA-256 was verified as b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b.

| Variant | Held-out accuracy | Trainable parameters |
|---|---:|---:|
| Plain + BN + augmentation | 27.33% | 32,314 |
| Residual + BN + augmentation | 34.00% | 32,314 |
| Plain without BN or augmentation | 17.67% | 32,170 |
| SqueezeNet frozen feature extractor | 65.00% | 5,130 |
| SqueezeNet partial fine-tuning | 65.50% | 202,314 |

The residual model outperformed its plain counterpart by 6.67 percentage points in this small experiment; fine-tuning only marginally increased accuracy (0.5 points, one of 200 test images), insufficient evidence to claim superiority. Grad-CAM of the first test example predicted ship, true ship, with finite gradients and nonzero attribution. See the [console log](results/console.txt), [metrics](results/metrics.json), [comparison](results/comparison.png), [feature maps](results/feature_maps.png) and [Grad-CAM](results/grad_cam.png).

Reproduce the measured run:

    python 05_residual_transfer/program.py --cache ./data/cifar10 --ablation --seed 42 --threads 2
