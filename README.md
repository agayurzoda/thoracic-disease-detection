# Thoracic disease detection from chest X-rays and CT scans

**Columbia University · Computer vision and advanced deep learning · 2024–2025**

Our first study asked how a convolutional network and a vision transformer performed on chest X-rays and CT scans. We then explored how much a classifier's predictions changed when the same X-rays were paired with different simulated measurements.

| Semester | Study materials | Notebooks |
| --- | --- | --- |
| 1 · 2024 · Image classification | [Paper](docs/2024-research-paper.pdf) · [Slides](docs/2024-presentation.pdf) | [ResNet-50](notebooks/2024-resnet50.ipynb) · [ViT-B/32](notebooks/2024-vit-b32.ipynb) |
| 2 · 2025 · Multimodal classification | [Paper](docs/research-paper.pdf) · [Slides](docs/presentation.pdf) | [ResNet-50 with synthetic inputs](notebooks/resnet50.ipynb) · [Alternative backbones](notebooks/multimodal-backbones.ipynb) |

## Semester 1 · How did performance vary by image type?

For [*Comparing the Application of CNN & ViT Models in a Clinical Setting*](docs/2024-research-paper.pdf), we grouped 15,000 images into six categories and split them into training, validation and test sets in an 80/10/10 ratio. Each model trained on both modalities. We evaluated CT scans and chest X-rays separately.

| Test images | ResNet-50 accuracy | ViT-B/32 accuracy | ResNet-50 macro F1 | ViT-B/32 macro F1 |
| --- | ---: | ---: | ---: | ---: |
| CT (643) | 86% | 89% | 0.87 | 0.90 |
| Chest X-ray (857) | 86% | 87% | 0.87 | 0.86 |

The original classification reports show a trade-off. On X-rays, ViT-B/32 had slightly higher overall accuracy, but ResNet-50 identified 53% of images labeled *Lesions* compared with 40% for ViT-B/32. On CT scans, the corresponding recalls were 63% and 65%. The two models used image-level splits, and the original file lists are unavailable to verify identical splits or patient separation.

**Team.** Hamza Gayurzoda collected COVID-19 images and optimized the ResNet-50 model that Youssf Hegazy initially trained. Ahmad Khalil trained the initial ViT-B/32 and Ahmed Mahmud optimized it. All four authors contributed to data collection. Section 7 of the paper details each contribution.

## Semester 2 · How sensitive was the classifier to synthetic inputs?

The second study used a different label set and X-rays only for the experiment below. Its accuracy cannot be compared directly with the first study's results.

The ResNet-50 model averaged **93.1% accuracy** across 30 passes over the same 1,001 held-out images. The standard deviation across passes was 0.2 percentage points. Each pass used the same checkpoint and a new draw of synthetic inputs.

| Finding | Recorded result |
| --- | ---: |
| Highest mean recall in 30 passes | Bronchitis and tuberculosis, 100% each |
| Lowest mean recall in 30 passes | Viral pneumonia, 83.7% |
| Most frequent error in a separate 64-pass analysis | 11.2% of viral pneumonia images classified as pneumonia |

![Mean confusion rates for seven labels over 64 passes. Viral pneumonia was most often confused with pneumonia.](results/confusion-matrix.png)

Rows show the reference label. Columns show the prediction. The labels follow the source folders, so “Pneumonia” and “Viral Pneumonia” are separate classes in this experiment.

**Interpretation.** Overall accuracy varied little when the simulated inputs changed. The default generator samples independently of the images and labels, so this experiment cannot establish whether measured patient data would help. A stronger comparison would use paired patient data, a patient-level split, and a separately trained image-only baseline. This is academic work with no clinical validation.

**Team.** Hamza Gayurzoda researched convolutional networks and optimized ResNet-50. Yousif Alozairi worked on ViT-B/16 and Youssf Hegazy worked on EfficientNetV2-S. Both also contributed to data collection.

| Component | Implementation in the ResNet-50 notebook |
| --- | --- |
| Image branch | 224 × 224 X-rays, frozen ImageNet ResNet-50, global average pooling |
| Tabular branch | Seven simulated measurements, two dense layers and batch normalization |
| Fusion | Concatenated features, 256-unit hidden layer, dropout and seven-class softmax |
| Evaluation | Stratified 80/10/10 image split, lowest validation-loss checkpoint, repeated test passes |

The [paper](docs/research-paper.pdf) covers a broader eight-class study and discusses Bayesian updating alongside multimodal fusion. The saved ResNet-50 notebook implements direct feature fusion for seven classes. The numbers above come from that notebook. The [PyTorch prototype](notebooks/multimodal-backbones.ipynb) explores other backbones and auxiliary tasks with a separate validation split.

## Running the notebooks

You can read the saved reports directly on GitHub without installing anything. For training, use Python 3.11 or 3.12, open the repository root in a terminal and choose the environment for your notebook. The first run downloads pretrained weights. Both semesters use notebooks with a working directory of `notebooks/`.

### Prepare your images

Use appropriately licensed, de-identified PNG or JPEG files. The papers list the original sources. The dataset, exact split manifests and trained weights are excluded. Use separate roots for each semester, or set the environment variables below before launching Jupyter.

- **Semester 1** uses `THORACIC_DATA` (default `data/2024/`). Place images in `<class>/CT/` and `<class>/X-Ray/` for each of the six classes. Include enough examples for the stratified split and both test reports.
- **Semester 2** uses `XRAY_DATA` (default `data-set/`). Place images directly under each class, with no modality subdirectory.

```text
data/2024/
├── Covid/
│   ├── CT/
│   └── X-Ray/
├── Healthy/
├── Lesions/
├── Lung Cancer/
├── Pneumonia/
└── Unknown/

data-set/
├── Bronchitis/
├── COVID-19/
├── Healthy/
├── Pneumonia/
├── Tuberculosis/
├── Unknown/
└── Viral Pneumonia/
```

### TensorFlow · ResNet-50

```bash
python3 -m venv .venv-tf
source .venv-tf/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/2024-resnet50.ipynb
```

For the 2025 experiment, open `notebooks/resnet50.ipynb` instead. Both ResNet notebooks hold preprocessed images in memory and require several gigabytes of RAM.

### PyTorch · ViT and other backbones

In a fresh terminal at the repository root, run the following commands.

```bash
python3 -m venv .venv-torch
source .venv-torch/bin/activate
python -m pip install -r requirements-torch.txt
jupyter lab notebooks/2024-vit-b32.ipynb
```

For the 2025 prototype, open `notebooks/multimodal-backbones.ipynb` instead. The full 2024 ViT search trains nine configurations before continued training.

## About this release

The notebooks preserve selected historical outputs. The public 2024 editions use configurable data paths and sorted file lists, initialize a missing ResNet backbone, and copy the best ViT weights before continuing training. The 2025 PyTorch prototype uses the team's consolidated training code. Re-running these editions can produce different results. The dependencies describe a new environment, not the original package versions.

The authors are credited in both papers. The public copies omit student IDs. The 2024 slide deck was compressed and excludes one slide showing private correspondence. No class recordings are included.
