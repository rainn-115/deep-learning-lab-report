#!/usr/bin/env python3
"""
Stage 5: Knowledge Distillation (KD), Static INT8 Quantization (PTQ),
and Edge Single-Frame Inference Latency Benchmarking for Robotic Visual Perception.

Directly extends Stage 1-4 (exact same SEED=42, 54k/6k/10k split, and 5 deterministic
perturbation test suites: Clean, RotShift, Noise, Occlusion, Combined):
  1. Teacher: SimpleCNN trained with FullAug (421,642 params)
  2. Students:
     - Compact-GAP-CNN (75,370 params, 5.6x compression vs Teacher)
     - Micro-DSConv-CNN (~11K params, Depthwise-Separable Conv, ~38x compression)
  3. Controlled KD Hyperparameter Ablation on Compact-GAP-CNN:
     - No-KD baseline (alpha=0.0)
     - Temperature sweep (T in {1, 2, 4, 8} at alpha=0.5)
     - Soft-loss weight sweep (alpha in {0.3, 0.5, 0.7, 0.9} at T=4)
     - Transfer best (T, alpha) to Micro-DSConv-CNN (No-KD vs +KD)
  4. Static INT8 PTQ (Conv+BN+ReLU fusion, x86 backend) + Disk Footprint (KB)
     + Real Single-Frame Edge CPU Latency (ms / FPS, 1-thread & 4-thread)
"""

import copy
import json
import os
import random
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.ao.quantization as tq
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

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
# Identical deterministic perturbations as Stage 1-4
# ---------------------------------------------------------------------------
def apply_random_occlusion(
    x: torch.Tensor, size: int, rng: np.random.Generator, p: float = 1.0
) -> torch.Tensor:
    if rng.random() > p:
        return x
    out = x.clone()
    _, h, w = out.shape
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


def build_test_suites(test_imgs: torch.Tensor) -> dict:
    suites = {"Clean": test_imgs.clone()}

    rng = np.random.default_rng(SEED + 101)
    suites["RotShift"] = torch.stack(
        [apply_affine_numpy(img, max_deg=30.0, max_shift=0.15, scale_range=(0.85, 1.15), rng=rng) for img in test_imgs]
    )

    rng = np.random.default_rng(SEED + 102)
    suites["Noise"] = torch.stack([apply_gaussian_noise(img, sigma=0.35, rng=rng) for img in test_imgs])

    rng = np.random.default_rng(SEED + 103)
    suites["Occlusion"] = torch.stack([apply_random_occlusion(img, size=8, rng=rng, p=1.0) for img in test_imgs])

    rng = np.random.default_rng(SEED + 104)
    combined_list = []
    for img in test_imgs:
        z = apply_affine_numpy(img, max_deg=25.0, max_shift=0.12, scale_range=(0.90, 1.10), rng=rng)
        z = apply_gaussian_noise(z, sigma=0.25, rng=rng)
        z = apply_random_occlusion(z, size=6, rng=rng, p=1.0)
        combined_list.append(z)
    suites["Combined"] = torch.stack(combined_list)
    return suites


class FullAugTrainDataset(torch.utils.data.Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.images = images
        self.labels = labels
        self.affine = transforms.RandomAffine(
            degrees=25, translate=(0.12, 0.12), scale=(0.88, 1.12), fill=0.0
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.images[idx].clone()
        y = self.labels[idx]
        x = self.affine(x)
        if random.random() < 0.7:
            sigma = random.uniform(0.05, 0.35)
            x = torch.clamp(x + torch.randn_like(x) * sigma, 0.0, 1.0)
        if random.random() < 0.5:
            size = random.randint(5, 8)
            top = random.randint(3, 28 - size - 3)
            left = random.randint(3, 28 - size - 3)
            x[:, top : top + size, left : left + size] = 0.0
        return normalize_tensor(x), y


# ---------------------------------------------------------------------------
# Quantization-friendly Models (0-overhead QuantStub/DeQuantStub in FP32)
# ---------------------------------------------------------------------------
class TeacherSimpleCNN(nn.Module):
    """Exact same architecture & 421,642 params as Stage 2 '+FullAug' model, PTQ-ready."""

    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(128, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.fc2(self.relu3(self.fc1(x)))
        return self.dequant(x)

    def fuse_for_quant(self) -> None:
        tq.fuse_modules(
            self,
            [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]],
            inplace=True,
        )


class CompactGAPCNN(nn.Module):
    """Exact same architecture & 75,370 params as Stage 2 Compact-GAP-CNN, PTQ-ready."""

    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(96)
        self.relu3 = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(96, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.gap(self.relu3(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = self.fc(self.drop(x))
        return self.dequant(x)

    def fuse_for_quant(self) -> None:
        tq.fuse_modules(
            self,
            [["conv1", "bn1", "relu1"], ["conv2", "bn2", "relu2"], ["conv3", "bn3", "relu3"]],
            inplace=True,
        )


class MicroDSConvCNN(nn.Module):
    """Ultra-lightweight Depthwise-Separable CNN (~11K params, ~38x smaller than Teacher)."""

    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()
        # Stem
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)

        # Depthwise-Separable Block 2
        self.dw2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False)
        self.bn_dw2 = nn.BatchNorm2d(32)
        self.relu_dw2 = nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(32, 64, kernel_size=1, bias=False)
        self.bn_pw2 = nn.BatchNorm2d(64)
        self.relu_pw2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)

        # Depthwise-Separable Block 3
        self.dw3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False)
        self.bn_dw3 = nn.BatchNorm2d(64)
        self.relu_dw3 = nn.ReLU(inplace=True)
        self.pw3 = nn.Conv2d(64, 96, kernel_size=1, bias=False)
        self.bn_pw3 = nn.BatchNorm2d(96)
        self.relu_pw3 = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(96, 10)
        self.dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.relu_dw2(self.bn_dw2(self.dw2(x)))
        x = self.pool2(self.relu_pw2(self.bn_pw2(self.pw2(x))))
        x = self.relu_dw3(self.bn_dw3(self.dw3(x)))
        x = self.gap(self.relu_pw3(self.bn_pw3(self.pw3(x))))
        x = torch.flatten(x, 1)
        x = self.fc(self.drop(x))
        return self.dequant(x)

    def fuse_for_quant(self) -> None:
        tq.fuse_modules(
            self,
            [
                ["conv1", "bn1", "relu1"],
                ["dw2", "bn_dw2", "relu_dw2"],
                ["pw2", "bn_pw2", "relu_pw2"],
                ["dw3", "bn_dw3", "relu_dw3"],
                ["pw3", "bn_pw3", "relu_pw3"],
            ],
            inplace=True,
        )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def measure_state_dict_kb(model: nn.Module) -> float:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=True) as tmp:
        torch.save(model.state_dict(), tmp.name)
        return round(os.path.getsize(tmp.name) / 1024.0, 2)


# ---------------------------------------------------------------------------
# Evaluation, Training (Standard & KD), Quantization, and Latency Profiling
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(model: nn.Module, suites: dict, test_labels: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    res = {}
    for name, raw_imgs in suites.items():
        norm_imgs = normalize_tensor(raw_imgs)
        loader = DataLoader(TensorDataset(norm_imgs, test_labels), batch_size=512, shuffle=False)
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
        res[name] = round(100.0 * correct / total, 2)
    res["Perturbed_Avg"] = round(
        float(np.mean([res["RotShift"], res["Noise"], res["Occlusion"], res["Combined"]])), 2
    )
    return res


def train_student_or_teacher(
    tag: str,
    model: nn.Module,
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    device: torch.device,
    teacher: nn.Module | None = None,
    alpha: float = 0.0,
    temperature: float = 4.0,
    epochs: int = EPOCHS,
):
    set_seed(SEED)
    model = model.to(device)
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    ds = FullAugTrainDataset(train_imgs, train_labels)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ce_loss_fn = nn.CrossEntropyLoss()
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")

    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            s_logits = model(xb)

            if teacher is not None and alpha > 0.0:
                with torch.no_grad():
                    t_logits = teacher(xb)
                loss_ce = ce_loss_fn(s_logits, yb)
                loss_kd = kl_loss_fn(
                    F.log_softmax(s_logits / temperature, dim=1),
                    F.softmax(t_logits / temperature, dim=1),
                ) * (temperature * temperature)
                loss = (1.0 - alpha) * loss_ce + alpha * loss_kd
            else:
                loss = ce_loss_fn(s_logits, yb)

            loss.backward()
            optimizer.step()

    elapsed = round(time.time() - t0, 2)
    print(f"[{tag:26s}] params={count_params(model):>7,d} | time={elapsed:5.1f}s", flush=True)
    return model, elapsed


def quantize_static_int8(model_fp32: nn.Module, calib_raw_imgs: torch.Tensor) -> nn.Module:
    qmodel = copy.deepcopy(model_fp32).cpu().eval()
    qmodel.fuse_for_quant()
    torch.backends.quantized.engine = "x86"
    qmodel.qconfig = tq.get_default_qconfig("x86")
    tq.prepare(qmodel, inplace=True)
    calib_norm = normalize_tensor(calib_raw_imgs)
    with torch.no_grad():
        for i in range(0, len(calib_norm), 64):
            qmodel(calib_norm[i : i + 64])
    tq.convert(qmodel, inplace=True)
    return qmodel


@torch.no_grad()
def benchmark_cpu_latency(model: nn.Module, num_threads: int = 1, warmup: int = 150, iters: int = 1000) -> dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    m = model.cpu().eval()
    x = torch.randn(1, 1, 28, 28)

    for _ in range(warmup):
        _ = m(x)

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        _ = m(x)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    torch.set_num_threads(prev_threads)
    mean_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    fps = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "fps": round(fps, 1),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 5 running on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    set_seed(SEED)
    full_train = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transforms.ToTensor())
    raw_test = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transforms.ToTensor())

    all_train_imgs = full_train.data.unsqueeze(1).float() / 255.0
    all_train_labels = full_train.targets.long()
    perm = torch.randperm(len(all_train_labels), generator=torch.Generator().manual_seed(SEED))
    train_imgs, train_labels = all_train_imgs[perm[:54000]], all_train_labels[perm[:54000]]
    val_imgs, val_labels = all_train_imgs[perm[54000:]], all_train_labels[perm[54000:]]

    test_imgs = raw_test.data.unsqueeze(1).float() / 255.0
    test_labels = raw_test.targets.long()
    val_suites = build_test_suites(val_imgs)
    suites = build_test_suites(test_imgs)

    # Calibration set for INT8 PTQ: 512 validation images (strictly held-out from test set)
    calib_imgs = torch.cat([val_imgs[:256], val_suites["Combined"][256:512]], dim=0)

    # ------------------------------------------------------------------
    # 1. Train Teacher (SimpleCNN + FullAug)
    # ------------------------------------------------------------------
    teacher, t_time = train_student_or_teacher(
        "Teacher-FullAug", TeacherSimpleCNN(), train_imgs, train_labels, device
    )
    teacher_acc = evaluate_model(teacher, suites, test_labels, device)
    print(f"    -> Teacher: Clean={teacher_acc['Clean']}% | Combined={teacher_acc['Combined']}% | AvgPert={teacher_acc['Perturbed_Avg']}%", flush=True)

    # ------------------------------------------------------------------
    # 2. Controlled KD Ablation on Compact-GAP-CNN (75.4K params)
    # ------------------------------------------------------------------
    print("\n--- KD Ablation on Compact-GAP-CNN (75,370 params) ---", flush=True)
    kd_grid = [
        ("Compact-NoKD", 0.0, 4.0),
        ("Compact-KD (T=1, a=0.5)", 0.5, 1.0),
        ("Compact-KD (T=2, a=0.5)", 0.5, 2.0),
        ("Compact-KD (T=4, a=0.5)", 0.5, 4.0),
        ("Compact-KD (T=8, a=0.5)", 0.5, 8.0),
        ("Compact-KD (T=4, a=0.3)", 0.3, 4.0),
        ("Compact-KD (T=4, a=0.7)", 0.7, 4.0),
        ("Compact-KD (T=4, a=0.9)", 0.9, 4.0),
    ]

    kd_ablation_rows = []
    compact_models = {}
    best_compact_key = None
    best_compact_score = -1.0

    for label, alpha, temp in kd_grid:
        student, stime = train_student_or_teacher(
            label,
            CompactGAPCNN(),
            train_imgs,
            train_labels,
            device,
            teacher=teacher if alpha > 0 else None,
            alpha=alpha,
            temperature=temp,
        )
        val_acc_suites = evaluate_model(student, val_suites, val_labels, device)
        acc = evaluate_model(student, suites, test_labels, device)
        row = {
            "id": label,
            "alpha": alpha,
            "temperature": temp,
            "params": count_params(student),
            "train_time_sec": stime,
            "val_Combined": val_acc_suites["Combined"],
            **acc,
        }
        kd_ablation_rows.append(row)
        print(
            f"    -> ValComb={val_acc_suites['Combined']}% | Clean={acc['Clean']}% | RotShift={acc['RotShift']}% | Noise={acc['Noise']}% | "
            f"Occl={acc['Occlusion']}% | Combined={acc['Combined']}% | AvgPert={acc['Perturbed_Avg']}%",
            flush=True,
        )
        if alpha == 0.0:
            compact_models["Compact-NoKD"] = student
        elif val_acc_suites["Combined"] > best_compact_score:
            best_compact_score = val_acc_suites["Combined"]
            best_compact_key = label
            best_alpha = alpha
            best_temp = temp
            compact_models["Compact-KD-Best"] = student

    print(f"\nBest Compact-GAP KD config: {best_compact_key} (Combined={best_compact_score}%)", flush=True)

    # ------------------------------------------------------------------
    # 3. Ultra-Lightweight Student: Micro-DSConv-CNN (~11K params, ~38x smaller)
    # ------------------------------------------------------------------
    print("\n--- Ultra-Lightweight Micro-DSConv-CNN (NoKD vs +KD) ---", flush=True)
    micro_nokd, micro_nokd_t = train_student_or_teacher(
        "Micro-DSConv-NoKD", MicroDSConvCNN(), train_imgs, train_labels, device
    )
    micro_nokd_acc = evaluate_model(micro_nokd, suites, test_labels, device)
    print(f"    -> Micro NoKD: Clean={micro_nokd_acc['Clean']}% | Combined={micro_nokd_acc['Combined']}% | AvgPert={micro_nokd_acc['Perturbed_Avg']}%", flush=True)

    micro_kd, micro_kd_t = train_student_or_teacher(
        f"Micro-DSConv-KD (T={int(best_temp)}, a={best_alpha})",
        MicroDSConvCNN(),
        train_imgs,
        train_labels,
        device,
        teacher=teacher,
        alpha=best_alpha,
        temperature=best_temp,
    )
    micro_kd_acc = evaluate_model(micro_kd, suites, test_labels, device)
    print(f"    -> Micro +KD : Clean={micro_kd_acc['Clean']}% | Combined={micro_kd_acc['Combined']}% | AvgPert={micro_kd_acc['Perturbed_Avg']}%", flush=True)

    # ------------------------------------------------------------------
    # 4. Static INT8 Quantization (PTQ) & Edge CPU Single-Frame Latency Profiling
    # ------------------------------------------------------------------
    print("\n--- Static INT8 Quantization & Edge CPU Latency Profiling ---", flush=True)
    deploy_candidates = [
        ("Teacher-FullAug", teacher, teacher_acc),
        ("Compact-GAP-NoKD", compact_models["Compact-NoKD"], next(r for r in kd_ablation_rows if r["id"] == "Compact-NoKD")),
        ("Compact-GAP-KD", compact_models["Compact-KD-Best"], next(r for r in kd_ablation_rows if r["id"] == best_compact_key)),
        ("Micro-DSConv-NoKD", micro_nokd, micro_nokd_acc),
        ("Micro-DSConv-KD", micro_kd, micro_kd_acc),
    ]

    deployment_rows = []
    cpu_dev = torch.device("cpu")

    for name, fp32_model, fp32_metrics in deploy_candidates:
        params = count_params(fp32_model)
        fp32_kb = measure_state_dict_kb(fp32_model)
        fp32_lat_1t = benchmark_cpu_latency(fp32_model, num_threads=1)
        fp32_lat_4t = benchmark_cpu_latency(fp32_model, num_threads=4)

        deployment_rows.append({
            "model": name,
            "precision": "FP32",
            "params": params,
            "size_kb": fp32_kb,
            "Clean": fp32_metrics["Clean"],
            "RotShift": fp32_metrics["RotShift"],
            "Noise": fp32_metrics["Noise"],
            "Occlusion": fp32_metrics["Occlusion"],
            "Combined": fp32_metrics["Combined"],
            "Perturbed_Avg": fp32_metrics["Perturbed_Avg"],
            "cpu_1t_ms": fp32_lat_1t["mean_ms"],
            "cpu_1t_p95_ms": fp32_lat_1t["p95_ms"],
            "cpu_1t_fps": fp32_lat_1t["fps"],
            "cpu_4t_ms": fp32_lat_4t["mean_ms"],
            "cpu_4t_fps": fp32_lat_4t["fps"],
        })
        print(
            f"[FP32] {name:18s} | {fp32_kb:7.1f} KB | Combined={fp32_metrics['Combined']:5.2f}% | "
            f"1T CPU={fp32_lat_1t['mean_ms']:.3f}ms ({fp32_lat_1t['fps']:.0f} FPS)",
            flush=True,
        )

        # Static INT8 PTQ
        int8_model = quantize_static_int8(fp32_model, calib_imgs)
        int8_kb = measure_state_dict_kb(int8_model)
        int8_metrics = evaluate_model(int8_model, suites, test_labels, cpu_dev)
        int8_lat_1t = benchmark_cpu_latency(int8_model, num_threads=1)
        int8_lat_4t = benchmark_cpu_latency(int8_model, num_threads=4)

        deployment_rows.append({
            "model": name,
            "precision": "INT8",
            "params": params,
            "size_kb": int8_kb,
            "Clean": int8_metrics["Clean"],
            "RotShift": int8_metrics["RotShift"],
            "Noise": int8_metrics["Noise"],
            "Occlusion": int8_metrics["Occlusion"],
            "Combined": int8_metrics["Combined"],
            "Perturbed_Avg": int8_metrics["Perturbed_Avg"],
            "cpu_1t_ms": int8_lat_1t["mean_ms"],
            "cpu_1t_p95_ms": int8_lat_1t["p95_ms"],
            "cpu_1t_fps": int8_lat_1t["fps"],
            "cpu_4t_ms": int8_lat_4t["mean_ms"],
            "cpu_4t_fps": int8_lat_4t["fps"],
        })
        print(
            f"[INT8] {name:18s} | {int8_kb:7.1f} KB | Combined={int8_metrics['Combined']:5.2f}% | "
            f"1T CPU={int8_lat_1t['mean_ms']:.3f}ms ({int8_lat_1t['fps']:.0f} FPS)",
            flush=True,
        )

    stage5_summary = {
        "meta": {
            "device_train": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "quant_backend": "x86 (Static PTQ with Conv+BN+ReLU fusion)",
            "calib_samples": len(calib_imgs),
            "latency_bench": "Batch=1 single-frame CPU (warmup=150, iters=1000)",
            "best_compact_kd": {
                "id": best_compact_key,
                "temperature": best_temp,
                "alpha": best_alpha,
                "combined_acc": best_compact_score,
            },
        },
        "teacher": {
            "id": "Teacher-FullAug",
            "params": count_params(teacher),
            "train_time_sec": t_time,
            **teacher_acc,
        },
        "kd_ablation": kd_ablation_rows,
        "micro_comparison": [
            {"id": "Micro-DSConv-NoKD", "params": count_params(micro_nokd), "train_time_sec": micro_nokd_t, **micro_nokd_acc},
            {
                "id": f"Micro-DSConv-KD (T={int(best_temp)}, a={best_alpha})",
                "params": count_params(micro_kd),
                "train_time_sec": micro_kd_t,
                **micro_kd_acc,
            },
        ],
        "deployment": deployment_rows,
    }

    with open(out_dir / "stage5_summary.json", "w", encoding="utf-8") as f:
        json.dump(stage5_summary, f, indent=2, ensure_ascii=False)
    print("\nStage 5 saved to:", out_dir / "stage5_summary.json", flush=True)


if __name__ == "__main__":
    main()
