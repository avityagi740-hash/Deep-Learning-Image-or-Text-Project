"""
Inference script for the CIFAR-10 subset image classifier.

USAGE
-----
    python inference.py --image path/to/image.jpg --checkpoint saved_model/model.pth

The script loads the saved ResNet18 checkpoint (architecture + weights +
class names + preprocessing settings), applies the same preprocessing used
during training (resize + normalize, no augmentation), and prints the
predicted class with per-class probabilities.
"""

import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def build_model(num_classes, architecture="resnet18"):
    if architecture != "resnet18":
        raise ValueError(f"Unsupported architecture: {architecture}")

    backbone = models.resnet18(weights=None)  # weights are loaded from checkpoint
    in_features = backbone.fc.in_features
    backbone.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return backbone


def load_checkpoint(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(len(ckpt["class_names"]), ckpt.get("architecture", "resnet18"))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def preprocess_image(image_path, img_size, mean, std):
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    image = Image.open(image_path).convert("RGB")
    return tf(image).unsqueeze(0)  # add batch dimension


def main():
    parser = argparse.ArgumentParser(description="Run inference with the trained image classifier")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--checkpoint", default="saved_model/model.pth", help="Path to model checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)

    tensor = preprocess_image(
        args.image,
        ckpt["img_size"],
        ckpt["normalize_mean"],
        ckpt["normalize_std"],
    ).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    class_names = ckpt["class_names"]
    pred_idx = probs.argmax()

    print(f"Predicted class: {class_names[pred_idx]} (confidence: {probs[pred_idx]:.4f})")
    print("\nClass probabilities:")
    for name, p in zip(class_names, probs):
        print(f"  {name:12s}: {p:.4f}")


if __name__ == "__main__":
    main()
