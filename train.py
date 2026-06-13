"""
Image Classifier - Transfer Learning with ResNet18 on a CIFAR-10 subset
=========================================================================

Task: Image classification on a 4-class subset of CIFAR-10
       (airplane, automobile, bird, cat)

Approach:
- Pretrained ResNet18 (ImageNet weights) as a feature extractor
- Fine-tune the last residual block + a new classification head
- Data augmentation: RandomCrop, RandomHorizontalFlip, ColorJitter
- Tracks train/val loss & accuracy curves
- Produces a final evaluation report (accuracy, precision, recall, F1,
  confusion matrix) on a held-out test set
- Saves the trained model + class names for later inference

USAGE
-----
    python train.py --epochs 8 --batch-size 64 --subset-size 4000

NOTE ON SANDBOXED DEMO RUNS
----------------------------
This script needs to reach:
  - https://download.pytorch.org  (ImageNet pretrained ResNet18 weights)
  - https://www.cs.toronto.edu     (CIFAR-10 dataset)

If those hosts are unreachable (e.g. inside a network-restricted sandbox),
the script automatically falls back to:
  - torchvision.datasets.FakeData (randomly generated images) instead of CIFAR-10
  - a randomly-initialized ResNet18 instead of ImageNet weights

This keeps the *entire pipeline* runnable end-to-end for demonstration
purposes (training loop, augmentation, plotting, evaluation, checkpointing)
even without internet access. On a normal machine with internet access,
the real CIFAR-10 data and real ImageNet weights are used automatically -
no code changes needed.
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision import datasets, models, transforms

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLASS_NAMES = ["airplane", "automobile", "bird", "cat"]   # 4-class subset of CIFAR-10
CIFAR10_CLASS_IDX = {0: 0, 1: 1, 2: 2, 3: 3}               # CIFAR-10 indices for the 4 classes above
IMG_SIZE = 64                                              # resize for the pretrained CNN
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomCrop(IMG_SIZE, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def filter_cifar_subset(dataset, wanted_labels):
    """Return indices of samples whose label is in wanted_labels."""
    targets = np.array(dataset.targets)
    mask = np.isin(targets, list(wanted_labels))
    return np.where(mask)[0]


def remap_labels(dataset, indices, label_map):
    """Wrap a Subset so that original CIFAR labels are remapped to 0..N-1."""
    class Remapped(torch.utils.data.Dataset):
        def __init__(self, base, idxs, mapping):
            self.base = base
            self.idxs = idxs
            self.mapping = mapping

        def __len__(self):
            return len(self.idxs)

        def __getitem__(self, i):
            img, label = self.base[self.idxs[i]]
            return img, self.mapping[label]

    return Remapped(dataset, indices, label_map)


def load_data(data_dir, subset_size, batch_size, seed=42):
    """
    Try to load the real CIFAR-10 4-class subset. If the dataset cannot be
    downloaded (no internet in this environment), fall back to FakeData so
    the full pipeline can still be exercised.
    """
    train_tf, eval_tf = build_transforms()
    rng = np.random.RandomState(seed)

    try:
        train_full = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
        test_full = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_tf)

        wanted = set(CIFAR10_CLASS_IDX.values())
        label_map = {orig: new for new, orig in CIFAR10_CLASS_IDX.items()}

        train_idx = filter_cifar_subset(train_full, wanted)
        test_idx = filter_cifar_subset(test_full, wanted)

        # Sub-sample to keep training fast ("small deep learning model")
        if subset_size and len(train_idx) > subset_size:
            train_idx = rng.choice(train_idx, size=subset_size, replace=False)
        if subset_size and len(test_idx) > subset_size // 4:
            test_idx = rng.choice(test_idx, size=subset_size // 4, replace=False)

        train_ds_full = remap_labels(train_full, train_idx, label_map)
        test_ds = remap_labels(test_full, test_idx, label_map)

        data_source = "CIFAR-10 (real dataset, 4-class subset)"
    except Exception as exc:  # pragma: no cover - depends on network access
        print(f"[WARN] Could not load CIFAR-10 ({exc}).")
        print("[WARN] Falling back to torchvision FakeData for a runnable demo.")
        n_train = subset_size or 2000
        n_test = max(200, n_train // 4)
        train_ds_full = datasets.FakeData(
            size=n_train, image_size=(3, IMG_SIZE, IMG_SIZE),
            num_classes=len(CLASS_NAMES), transform=train_tf,
        )
        test_ds = datasets.FakeData(
            size=n_test, image_size=(3, IMG_SIZE, IMG_SIZE),
            num_classes=len(CLASS_NAMES), transform=eval_tf,
        )
        data_source = "FakeData (synthetic placeholder - no internet access in this environment)"

    # 85/15 train/val split
    n_total = len(train_ds_full)
    n_val = max(1, int(0.15 * n_total))
    perm = rng.permutation(n_total)
    val_idx, train_idx2 = perm[:n_val], perm[n_val:]

    train_ds = Subset(train_ds_full, train_idx2)
    val_ds = Subset(train_ds_full, val_idx)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    }
    sizes = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    return loaders, sizes, data_source


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(num_classes, device):
    """
    Transfer-learning model: pretrained ResNet18 backbone + new classifier head.
    Falls back to a randomly-initialized ResNet18 if ImageNet weights cannot
    be downloaded (no internet access in this environment).
    """
    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        pretrained = True
    except Exception as exc:  # pragma: no cover - depends on network access
        print(f"[WARN] Could not download ImageNet weights ({exc}).")
        print("[WARN] Using a randomly-initialized ResNet18 instead.")
        backbone = models.resnet18(weights=None)
        pretrained = False

    # Freeze everything first (transfer learning: feature extractor frozen)
    for param in backbone.parameters():
        param.requires_grad = False

    # Unfreeze the last residual block (layer4) for fine-tuning
    for param in backbone.layer4.parameters():
        param.requires_grad = True

    # Replace the classification head
    in_features = backbone.fc.in_features
    backbone.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    for param in backbone.fc.parameters():
        param.requires_grad = True

    return backbone.to(device), pretrained


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()

    running_loss, running_correct, n_samples = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            n_samples += images.size(0)

    return running_loss / n_samples, running_correct / n_samples


def evaluate_test_set(model, loader, device, class_names):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    report = classification_report(
        all_labels, all_preds, target_names=class_names, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    return {
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "report": report,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_curves(history, out_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, history["train_loss"], "o-", label="Train loss")
    axes[0].plot(epochs, history["val_loss"], "o-", label="Val loss")
    axes[0].set_title("Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "o-", label="Train accuracy")
    axes[1].plot(epochs, history["val_acc"], "o-", label="Val accuracy")
    axes[1].set_title("Accuracy vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Training Curves - ResNet18 Transfer Learning")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix - Test Set")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 subset image classifier (transfer learning)")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--model-dir", default="./saved_model")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--subset-size", type=int, default=4000,
                         help="Number of training images to use (kept small for fast training)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    device = get_device()
    print(f"Device: {device}")

    loaders, sizes, data_source = load_data(args.data_dir, args.subset_size, args.batch_size, args.seed)
    print(f"Data source: {data_source}")
    print(f"Dataset sizes: {sizes}")

    model, pretrained = build_model(len(CLASS_NAMES), device)
    print(f"Backbone: ResNet18 (ImageNet pretrained = {pretrained})")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_state = 0.0, None

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, optimizer, device, train=False)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    elapsed = time.time() - start
    print(f"Training finished in {elapsed:.1f}s. Best val accuracy: {best_val_acc:.4f}")

    # Load best weights before final evaluation
    if best_state is not None:
        model.load_state_dict(best_state)

    # Plot training curves
    curves_path = os.path.join(args.output_dir, "training_curves.png")
    plot_curves(history, curves_path)
    print(f"Saved training curves -> {curves_path}")

    # Final evaluation on the held-out test set
    metrics = evaluate_test_set(model, loaders["test"], device, CLASS_NAMES)
    print("\n=== Test set evaluation ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall    (macro): {metrics['recall_macro']:.4f}")
    print(f"F1        (macro): {metrics['f1_macro']:.4f}")
    print(metrics["report"])

    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plot_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, cm_path)
    print(f"Saved confusion matrix -> {cm_path}")

    # Save metrics + history
    results = {
        "data_source": data_source,
        "pretrained_backbone": pretrained,
        "dataset_sizes": sizes,
        "history": history,
        "test_metrics": {k: v for k, v in metrics.items() if k != "report"},
        "test_report": metrics["report"],
        "training_time_seconds": elapsed,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save model checkpoint + class names
    ckpt_path = os.path.join(args.model_dir, "model.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "img_size": IMG_SIZE,
        "normalize_mean": IMAGENET_MEAN,
        "normalize_std": IMAGENET_STD,
        "architecture": "resnet18",
    }, ckpt_path)
    print(f"Saved model checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
