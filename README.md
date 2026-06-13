# Image Classifier — Transfer Learning on a CIFAR-10 Subset

A small image classification project that fine-tunes a pretrained **ResNet18**
(ImageNet weights) to classify a 4-class subset of CIFAR-10:
`airplane`, `automobile`, `bird`, `cat`.

## Project structure

```
project/
├── train.py                       # Training script (data, model, training loop, plots, eval, checkpoint)
├── inference.py                   # Load the saved model and classify a new image
├── image_classifier_notebook.ipynb # Notebook version of the full pipeline, with results
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── outputs/
│   ├── training_curves.png        # Loss & accuracy vs. epoch
│   ├── confusion_matrix.png        # Test-set confusion matrix
│   └── results.json               # Full metrics + training history
└── saved_model/
    └── model.pth                  # Trained model checkpoint
```

## 1. Environment setup

Requires **Python 3.10+**.

```bash
# (optional) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate           # on Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

`requirements.txt` contains:
```
torch>=2.2
torchvision>=0.17
scikit-learn>=1.3
matplotlib>=3.7
numpy>=1.24
pillow>=10.0
jupyter>=1.0
```

## 2. Run training

```bash
python train.py --epochs 8 --batch-size 64 --subset-size 4000
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | `./data` | Where CIFAR-10 is downloaded / cached |
| `--output-dir` | `./outputs` | Where plots and metrics are written |
| `--model-dir` | `./saved_model` | Where the model checkpoint is written |
| `--epochs` | `8` | Number of training epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--lr` | `1e-3` | Learning rate for the trainable parameters |
| `--subset-size` | `4000` | Number of training images sampled from CIFAR-10 (kept small for a fast "small model" run) |
| `--seed` | `42` | Random seed |

What the script does:

1. **Data**: downloads CIFAR-10 (first run only), filters it down to 4 classes,
   and randomly samples `--subset-size` training images (85/15 train/val split)
   plus a held-out test set.
2. **Augmentation**: training images go through `RandomCrop` (with reflect
   padding), `RandomHorizontalFlip`, and `ColorJitter` before normalization
   with ImageNet mean/std.
3. **Model / transfer learning**: loads `ResNet18` with `IMAGENET1K_V1`
   weights, freezes all layers except `layer4`, and replaces the final
   fully-connected layer with a new `Linear(512→256) → ReLU → Dropout →
   Linear(256→4)` head. Only `layer4` + the new head are trained.
4. **Training loop**: Adam optimizer, cross-entropy loss, tracks
   train/val loss and accuracy each epoch, keeps the best-val-accuracy
   weights.
5. **Plots**: saves `outputs/training_curves.png` (loss & accuracy curves)
   and `outputs/confusion_matrix.png` (test-set confusion matrix).
6. **Evaluation**: prints/saves accuracy, macro precision/recall/F1, and a
   full `sklearn` classification report on the held-out test set
   (`outputs/results.json`).
7. **Checkpoint**: saves `saved_model/model.pth`, containing the model
   weights, class names, image size, and normalization stats needed for
   inference.

### Run the notebook instead

```bash
jupyter notebook image_classifier_notebook.ipynb
```

The notebook walks through the same steps interactively with explanatory
markdown cells, and includes the rendered training curves, confusion matrix,
and evaluation report from a completed run.

### Note on network access

`train.py` needs internet access to:
- download CIFAR-10 from `https://www.cs.toronto.edu`
- download ImageNet-pretrained ResNet18 weights from `https://download.pytorch.org`

If either of these is unreachable (e.g. a network-restricted sandbox), the
script **automatically falls back** to `torchvision.datasets.FakeData`
(synthetic random images) and a randomly-initialized ResNet18, so the full
pipeline (training loop, plots, evaluation, checkpoint saving) still runs
end-to-end for demonstration. On a normal machine with internet access, the
real CIFAR-10 data and real ImageNet weights are used automatically with no
code changes.

## 3. Run inference on a new image

```bash
python inference.py --image path/to/your_image.jpg --checkpoint saved_model/model.pth
```

Example output:
```
Predicted class: automobile (confidence: 0.8421)

Class probabilities:
  airplane    : 0.0531
  automobile  : 0.8421
  bird        : 0.0412
  cat         : 0.0636
```

The script resizes the input image to the size used during training,
applies the same normalization, and runs a forward pass through the saved
model — no augmentation is applied at inference time.

## 4. Reproducing results

Results are seeded (`--seed 42` by default) for the data subsampling and
train/val split, but exact numbers can still vary slightly across hardware
and library versions due to non-deterministic GPU operations.

## 5. Extending this project

- Increase `--subset-size` and `--epochs`, and unfreeze more layers
  (e.g. `layer3` and `layer4`) for higher accuracy at the cost of more
  compute.
- Swap `resnet18` for a larger backbone (`resnet34`, `efficientnet_b0`, etc.)
  by changing `build_model()` in `train.py`.
- Add more CIFAR-10 classes by extending `CIFAR10_CLASS_IDX` and
  `CLASS_NAMES`.
