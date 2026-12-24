# Thoracic disease detection from chest X-rays

**Columbia University · Computer vision and advanced deep learning · 2024–2025**

How sensitive is a chest X-ray classifier to the measurements that accompany an image? We built a model with two inputs and tested it by keeping the images fixed while repeatedly changing the simulated measurements.

[Research paper](docs/research-paper.pdf) · [Presentation](docs/presentation.pdf) · [ResNet-50 experiment](notebooks/resnet50.ipynb) · [Backbone experiments](notebooks/multimodal-backbones.ipynb)

## Results at a glance

The ResNet-50 model averaged **93.1% accuracy** across 30 passes over the same 1,001 held-out images. The standard deviation across passes was 0.2 percentage points. Each pass used the same checkpoint and a new draw of synthetic inputs.

| Finding | Recorded result |
| --- | ---: |
| Highest mean recall in 30 passes | Bronchitis and tuberculosis, 100% each |
| Lowest mean recall in 30 passes | Viral pneumonia, 83.7% |
| Most frequent error in a separate 64-pass analysis | 11.2% of viral pneumonia images classified as pneumonia |

![Mean confusion rates for seven labels over 64 passes. Viral pneumonia was most often confused with pneumonia.](results/confusion-matrix.png)

Rows show the reference label. Columns show the prediction. The labels follow the source folders, so “Pneumonia” and “Viral Pneumonia” are separate classes in this experiment.

**Interpretation.** Overall accuracy varied little when the simulated inputs changed. The default generator samples independently of the images and labels, so this experiment cannot establish whether measured patient data would help. A stronger comparison would use paired patient data, a patient-level split, and a separately trained image-only baseline. This is academic work with no clinical validation.

## How the project evolved

**2024 · Image-only models.** Our first study compared convolutional networks and vision transformers on chest X-rays and CT scans. The 2025 paper cites that internal report as *Comparing the Application of CNN & ViT Models in a Clinical Setting* by A. Mahmud, A. Khalil, Y. Hegazy and H. Gayurzoda. The original 2024 report is outside this repository.

**2025 · Multimodal models.** We explored ways to combine images with synthetic measurements. Hamza Gayurzoda researched convolutional models and trained and optimized ResNet-50. Yousif Alozairi worked on ViT-B/16 and Youssf Hegazy worked on EfficientNetV2-S. Both also contributed to data collection.

| Component | Implementation in the ResNet-50 notebook |
| --- | --- |
| Image branch | 224 × 224 X-rays, frozen ImageNet ResNet-50, global average pooling |
| Tabular branch | Seven simulated measurements, two dense layers and batch normalization |
| Fusion | Concatenated features, 256-unit hidden layer, dropout and seven-class softmax |
| Evaluation | Stratified 80/10/10 image split, lowest validation-loss checkpoint, repeated test passes |

The [paper](docs/research-paper.pdf) covers a broader eight-class study and discusses Bayesian updating alongside multimodal fusion. The saved ResNet-50 notebook implements direct feature fusion for seven classes. The numbers above come from that notebook. The [PyTorch prototype](notebooks/multimodal-backbones.ipynb) explores other backbones and auxiliary tasks with a separate validation split.

## Running the notebooks

You can read the saved aggregate results directly on GitHub. For a new training run, use Python 3.11 or 3.12 and choose one environment. From the repository root, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/resnet50.ipynb
```

For the PyTorch prototype, use a separate environment with `requirements-torch.txt` and open `notebooks/multimodal-backbones.ipynb`. Both notebooks assume the kernel starts in `notebooks/`. Initial use of the pretrained backbones requires network access.

Supply your own appropriately licensed, de-identified image files under `data-set/`, or set `XRAY_DATA` to an absolute directory before launching Jupyter. Place PNG or JPEG files directly inside each class folder. The recorded ResNet-50 run used these folders:

```text
data-set/
├── Bronchitis/
├── COVID-19/
├── Healthy/
├── Pneumonia/
├── Tuberculosis/
├── Unknown/
└── Viral Pneumonia/
```

The paper lists the source datasets. The original image collection, split manifest and trained weights are unavailable here. The example images embedded in the paper and slides illustrate the study. Expect new results to vary with the files, their order, random inputs and training environment. The ResNet notebook loads images into memory, so the full experiment requires several gigabytes of RAM.

## About this release

These notebooks are edited for readability. The ResNet-50 notebook preserves selected evaluation outputs from the original run. The PyTorch notebook uses the team's consolidated training code with folder-based class counts. The dependency lists are for a new environment, not a record of the original versions. The paper retains the authors’ contributions with student identifiers removed.
