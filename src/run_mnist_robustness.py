#!/usr/bin/env python3
"""
MNIST Handwritten Digit Recognition: From Clean Baseline to Real-World Perturbation Robustness.

Controlled progressive experiments & ablation studies:
  Stage 1 (Baseline & Architecture):
    1. MLP-Sigmoid
    2. MLP-ReLU
    3. Base-CNN (no BN, no Dropout, no Augmentation)
  Stage 2 (Systematic Ablation on Base-CNN):
    4. Base-CNN + BatchNorm
    5. Base-CNN + Dropout
    6. Base-CNN + GeomAug (Rotation / Shift / Scale)
    7. Base-CNN + NoiseOccAug (Gaussian Noise + Random Occlusion)
    8. Base-CNN + FullAug (GeomAug + NoiseOccAug)
    9. Full-CNN (Base-CNN + BN + Dropout + FullAug)
   10. Compact-GAP-CNN (3-block Conv + BN + GAP + Dropout + FullAug, ~4x fewer params)
  Stage 3 (Perturbation Severity Sweep):
    - Rotation angle sweep: 0, 10, 20, 30, 45, 60 deg
    - Gaussian noise sweep: sigma = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5
  Stage 4 (Error Analysis Artifacts):
    - Confusion matrices on Combined stress test (Base-CNN vs Full-CNN)
    - Sample corrupted images & misclassified failure cases
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

SEED = 42
BATCH_SIZE = 128
EPOCHS = 12
LR = 1e-3
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    return (x - MNIST_MEAN) / MNIST_STD


# ---------------------------------------------------------------------------
# Perturbation utilities (operating on [0, 1] tensors of shape [C, H, W])
# ---------------------------------------------------------------------------
def apply_random_occlusion(
    x: torch.Tensor, size: int, rng: np.random.Generator, p: float = 1.0
) -> torch.Tensor:
    if rng.random() > p:
        return x
    out = x.clone()
    _, h, w = out.shape
    # Bias occlusion slightly toward the central region where digits live
    top = int(rng.integers(3, max(4, h - size - 2)))
    left = int(rng.integers(3, max(4, w - size - 2)))
    out[:, top : top + size, left : left + size] = 0.0
    return out


def apply_gaussian_noise(
    x: torch.Tensor, sigma: float, rng: np.random.Generator
) -> torch.Tensor:
    if sigma <= 0:
        return x
    noise = torch.from_numpy(rng.normal(0.0, sigma, size=x.shape).astype(np.float32))
    return torch.clamp(x + noise, 0.0, 1.0)


def apply_affine_numpy(
    x: torch.Tensor,
    max_deg: float,
    max_shift: float,
    scale_range: tuple[float, float],
    rng: np.random.Generator,
) -> torch.Tensor:
    angle = float(rng.uniform(-max_deg, max_deg))
    dx = int(round(rng.uniform(-max_shift, max_shift) * x.shape[2]))
    dy = int(round(rng.uniform(-max_shift, max_shift) * x.shape[1]))
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    return TF.affine(x, angle=angle, translate=[dx, dy], scale=scale, shear=[0.0, 0.0], fill=0.0)


class TrainAugmentDataset(torch.utils.data.Dataset):
    """Wraps a subset of raw [0, 1] MNIST tensors with controllable training augmentations."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        geom_aug: bool = False,
        noise_occ_aug: bool = False,
    ):
        self.images = images
        self.labels = labels
        self.geom_aug = geom_aug
        self.noise_occ_aug = noise_occ_aug
        self.affine = transforms.RandomAffine(
            degrees=25, translate=(0.12, 0.12), scale=(0.88, 1.12), fill=0.0
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.images[idx].clone()
        y = self.labels[idx]
        if self.geom_aug:
            x = self.affine(x)
        if self.noise_occ_aug:
            if random.random() < 0.7:
                sigma = random.uniform(0.05, 0.35)
                x = torch.clamp(x + torch.randn_like(x) * sigma, 0.0, 1.0)
            if random.random() < 0.5:
                size = random.randint(5, 8)
                top = random.randint(3, 28 - size - 3)
                left = random.randint(3, 28 - size - 3)
                x[:, top : top + size, left : left + size] = 0.0
        x = normalize_tensor(x)
        return x, y


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, activation: str = "relu"):
        super().__init__()
        act_layer = nn.Sigmoid if activation == "sigmoid" else nn.ReLU
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            act_layer(),
            nn.Linear(256, 128),
            act_layer(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleCNN(nn.Module):
    """Standard 2-block CNN supporting controlled BN and Dropout ablations."""

    def __init__(self, use_bn: bool = False, use_dropout: bool = False):
        super().__init__()
        layers = [nn.Conv2d(1, 32, kernel_size=3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(32))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]

        layers.append(nn.Conv2d(32, 64, kernel_size=3, padding=1))
        if use_bn:
            layers.append(nn.BatchNorm2d(64))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*layers)

        cls_layers = [nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True)]
        if use_dropout:
            cls_layers.append(nn.Dropout(0.3))
        cls_layers.append(nn.Linear(128, 10))
        self.classifier = nn.Sequential(*cls_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CompactGAPCNN(nn.Module):
    """3-block Conv + BN + Global Average Pooling CNN (~4x fewer params than SimpleCNN)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(96, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Deterministic corrupted test suites
# ---------------------------------------------------------------------------
def build_test_suites(test_imgs: torch.Tensor, test_labels: torch.Tensor) -> dict:
    """Create deterministic test sets (in [0, 1] raw space) for identical fair evaluation."""
    suites = {"Clean": test_imgs.clone()}

    # 1. Rotation + Shift + Scale
    rng = np.random.default_rng(SEED + 101)
    rot_shift = torch.stack(
        [apply_affine_numpy(img, max_deg=30.0, max_shift=0.15, scale_range=(0.85, 1.15), rng=rng) for img in test_imgs]
    )
    suites["RotShift"] = rot_shift

    # 2. Gaussian Noise
    rng = np.random.default_rng(SEED + 102)
    noisy = torch.stack([apply_gaussian_noise(img, sigma=0.35, rng=rng) for img in test_imgs])
    suites["Noise"] = noisy

    # 3. Random Occlusion (8x8 box)
    rng = np.random.default_rng(SEED + 103)
    occluded = torch.stack([apply_random_occlusion(img, size=8, rng=rng, p=1.0) for img in test_imgs])
    suites["Occlusion"] = occluded

    # 4. Combined Real-World Stress (Affine + Noise + Occlusion)
    rng = np.random.default_rng(SEED + 104)
    combined_list = []
    for img in test_imgs:
        z = apply_affine_numpy(img, max_deg=25.0, max_shift=0.12, scale_range=(0.90, 1.10), rng=rng)
        z = apply_gaussian_noise(z, sigma=0.25, rng=rng)
        z = apply_random_occlusion(z, size=6, rng=rng, p=1.0)
        combined_list.append(z)
    suites["Combined"] = torch.stack(combined_list)

    return suites


def build_severity_sweeps(test_imgs: torch.Tensor) -> tuple[dict, dict]:
    rot_angles = [0, 10, 20, 30, 45, 60]
    rot_sets = {}
    for deg in rot_angles:
        if deg == 0:
            rot_sets[deg] = test_imgs.clone()
        else:
            rng = np.random.default_rng(SEED + 200 + deg)
            # Sample rotation magnitude around +/- deg (exact +/- deg makes curve sharp and clear)
            imgs = []
            for img in test_imgs:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                imgs.append(TF.rotate(img, angle=sign * float(deg), fill=0.0))
            rot_sets[deg] = torch.stack(imgs)

    noise_sigmas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    noise_sets = {}
    for i, sigma in enumerate(noise_sigmas):
        if sigma == 0.0:
            noise_sets[sigma] = test_imgs.clone()
        else:
            rng = np.random.default_rng(SEED + 300 + i)
            noise_sets[sigma] = torch.stack([apply_gaussian_noise(img, sigma=sigma, rng=rng) for img in test_imgs])

    return rot_sets, noise_sets


# ---------------------------------------------------------------------------
# Train & Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_tensor_set(
    model: nn.Module,
    raw_images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    return_preds: bool = False,
):
    model.eval()
    norm_imgs = normalize_tensor(raw_images)
    loader = DataLoader(TensorDataset(norm_imgs, labels), batch_size=512, shuffle=False)
    correct = 0
    total = 0
    loss_sum = 0.0
    all_preds = []
    all_confs = []
    criterion = nn.CrossEntropyLoss()

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss_sum += loss.item() * yb.size(0)
        probs = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
        if return_preds:
            all_preds.append(preds.cpu().numpy())
            all_confs.append(confs.cpu().numpy())

    acc = 100.0 * correct / total
    avg_loss = loss_sum / total
    if return_preds:
        return acc, avg_loss, np.concatenate(all_preds), np.concatenate(all_confs)
    return acc, avg_loss


def train_model(
    name: str,
    model: nn.Module,
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    val_imgs: torch.Tensor,
    val_labels: torch.Tensor,
    device: torch.device,
    geom_aug: bool = False,
    noise_occ_aug: bool = False,
):
    set_seed(SEED)
    model = model.to(device)
    ds = TrainAugmentDataset(train_imgs, train_labels, geom_aug=geom_aug, noise_occ_aug=noise_occ_aug)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * yb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        val_acc, val_loss = evaluate_tensor_set(model, val_imgs, val_labels, device)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))

    elapsed = time.time() - t0
    print(
        f"[{name:18s}] params={count_params(model):>7,d} | "
        f"train_acc={history['train_acc'][-1]:5.2f}% | val_acc={history['val_acc'][-1]:5.2f}% | "
        f"time={elapsed:5.1f}s",
        flush=True,
    )
    return model, history, round(elapsed, 2)


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    set_seed(SEED)
    # Download raw MNIST as [0, 1] tensors
    full_train = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transforms.ToTensor())
    raw_test = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transforms.ToTensor())

    all_train_imgs = full_train.data.unsqueeze(1).float() / 255.0
    all_train_labels = full_train.targets.long()

    # Deterministic 54k train / 6k val split
    perm = torch.randperm(len(all_train_labels), generator=torch.Generator().manual_seed(SEED))
    train_idx = perm[:54000]
    val_idx = perm[54000:]
    train_imgs, train_labels = all_train_imgs[train_idx], all_train_labels[train_idx]
    val_imgs, val_labels = all_train_imgs[val_idx], all_train_labels[val_idx]

    test_imgs = raw_test.data.unsqueeze(1).float() / 255.0
    test_labels = raw_test.targets.long()

    print("Building deterministic perturbation test suites...", flush=True)
    test_suites = build_test_suites(test_imgs, test_labels)
    rot_sweep_sets, noise_sweep_sets = build_severity_sweeps(test_imgs)

    # Save 10 sample digits (one per class 0..9) across all 5 test suites for visualization
    sample_indices = []
    for digit in range(10):
        idx = int((test_labels == digit).nonzero(as_tuple=True)[0][0].item())
        sample_indices.append(idx)
    sample_dict = {
        k: v[sample_indices].squeeze(1).numpy() for k, v in test_suites.items()
    }
    np.savez_compressed(out_dir / "sample_images.npz", **sample_dict)

    # Define the 10 controlled experiments
    experiments = [
        # Stage 1: Baseline & Architecture
        {"id": "MLP-Sigmoid", "stage": 1, "model_fn": lambda: MLP("sigmoid"), "geom_aug": False, "noise_occ_aug": False},
        {"id": "MLP-ReLU", "stage": 1, "model_fn": lambda: MLP("relu"), "geom_aug": False, "noise_occ_aug": False},
        {"id": "Base-CNN", "stage": 1, "model_fn": lambda: SimpleCNN(False, False), "geom_aug": False, "noise_occ_aug": False},
        # Stage 2: Controlled Ablation on Base-CNN
        {"id": "+BatchNorm", "stage": 2, "model_fn": lambda: SimpleCNN(True, False), "geom_aug": False, "noise_occ_aug": False},
        {"id": "+Dropout", "stage": 2, "model_fn": lambda: SimpleCNN(False, True), "geom_aug": False, "noise_occ_aug": False},
        {"id": "+GeomAug", "stage": 2, "model_fn": lambda: SimpleCNN(False, False), "geom_aug": True, "noise_occ_aug": False},
        {"id": "+NoiseOccAug", "stage": 2, "model_fn": lambda: SimpleCNN(False, False), "geom_aug": False, "noise_occ_aug": True},
        {"id": "+FullAug", "stage": 2, "model_fn": lambda: SimpleCNN(False, False), "geom_aug": True, "noise_occ_aug": True},
        {"id": "Full-CNN", "stage": 2, "model_fn": lambda: SimpleCNN(True, True), "geom_aug": True, "noise_occ_aug": True},
        {"id": "Compact-GAP-CNN", "stage": 2, "model_fn": lambda: CompactGAPCNN(), "geom_aug": True, "noise_occ_aug": True},
    ]

    summary = []
    histories = {}
    sweep_models = {}
    cm_store = {}
    misclassified_store = {}

    for cfg in experiments:
        exp_id = cfg["id"]
        model = cfg["model_fn"]()
        model, hist, elapsed = train_model(
            name=exp_id,
            model=model,
            train_imgs=train_imgs,
            train_labels=train_labels,
            val_imgs=val_imgs,
            val_labels=val_labels,
            device=device,
            geom_aug=cfg["geom_aug"],
            noise_occ_aug=cfg["noise_occ_aug"],
        )
        histories[exp_id] = hist

        row = {
            "id": exp_id,
            "stage": cfg["stage"],
            "params": count_params(model),
            "train_time_sec": elapsed,
            "val_acc": hist["val_acc"][-1],
        }
        for suite_name, suite_imgs in test_suites.items():
            if suite_name == "Combined" and exp_id in ("Base-CNN", "Full-CNN", "Compact-GAP-CNN"):
                acc, _, preds, confs = evaluate_tensor_set(
                    model, suite_imgs, test_labels, device, return_preds=True
                )
                cm_store[exp_id] = confusion_matrix(test_labels.numpy(), preds)
                if exp_id == "Full-CNN":
                    wrong_idx = np.where(preds != test_labels.numpy())[0]
                    # Pick top-12 highest-confidence mistakes for insightful error analysis
                    order = wrong_idx[np.argsort(-confs[wrong_idx])[:12]]
                    misclassified_store["images"] = suite_imgs[order].squeeze(1).numpy()
                    misclassified_store["true"] = test_labels.numpy()[order]
                    misclassified_store["pred"] = preds[order]
                    misclassified_store["conf"] = confs[order]
            else:
                acc, _ = evaluate_tensor_set(model, suite_imgs, test_labels, device)
            row[suite_name] = round(acc, 2)

        # Average accuracy across the 4 perturbed suites
        row["Perturbed_Avg"] = round(
            float(np.mean([row["RotShift"], row["Noise"], row["Occlusion"], row["Combined"]])), 2
        )
        summary.append(row)
        print(
            f"    -> Clean={row['Clean']:5.2f}% | RotShift={row['RotShift']:5.2f}% | "
            f"Noise={row['Noise']:5.2f}% | Occl={row['Occlusion']:5.2f}% | "
            f"Combined={row['Combined']:5.2f}% | AvgPert={row['Perturbed_Avg']:5.2f}%",
            flush=True,
        )

        if exp_id in ("MLP-ReLU", "Base-CNN", "Full-CNN", "Compact-GAP-CNN"):
            sweep_models[exp_id] = model

    # Stage 3: Perturbation severity sweep
    print("\nRunning Stage 3 perturbation severity sweeps...", flush=True)
    rot_sweep_results = {}
    noise_sweep_results = {}
    for exp_id, model in sweep_models.items():
        rot_sweep_results[exp_id] = {}
        for deg, imgs in rot_sweep_sets.items():
            acc, _ = evaluate_tensor_set(model, imgs, test_labels, device)
            rot_sweep_results[exp_id][str(deg)] = round(acc, 2)

        noise_sweep_results[exp_id] = {}
        for sigma, imgs in noise_sweep_sets.items():
            acc, _ = evaluate_tensor_set(model, imgs, test_labels, device)
            noise_sweep_results[exp_id][str(sigma)] = round(acc, 2)

    # Save all artifacts
    meta = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "train_size": len(train_labels),
        "val_size": len(val_labels),
        "test_size": len(test_labels),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": meta,
                "summary": summary,
                "rot_sweep": rot_sweep_results,
                "noise_sweep": noise_sweep_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    np.savez_compressed(out_dir / "confusion_matrices.npz", **cm_store)
    np.savez_compressed(out_dir / "misclassified.npz", **misclassified_store)
    print("\nAll experiments finished and saved to:", out_dir, flush=True)


if __name__ == "__main__":
    main()
