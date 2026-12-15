#!/usr/bin/env python3
"""
Stage 5C Diagnostic Follow-up: When Does Knowledge Distillation Fail vs. Succeed?

Tests two concrete hypotheses explaining why 12-epoch fixed-LR KD slightly underperformed No-KD:
  Hypothesis A (Patient & Consistent KD, Beyer et al. CVPR 2022):
    Strong Cosine-annealed Teacher (25 epochs, Clean+FullAug) -> Student with Cosine LR & dropout=0.0 (25 epochs)
    comparing Compact-GAP & Micro-DSConv (No-KD vs KD T=4, a=0.5).
  Hypothesis B (Low-Data Robotic Labeling Regime: 5% = 2,700 training samples):
    When labeled training data is scarce, does transferring dark knowledge from the robust Teacher
    yield substantial robustness gains for both Compact-GAP and Micro-DSConv?
"""

import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from run_stage5_kd_quant import (
    BATCH_SIZE,
    LR,
    SEED,
    CompactGAPCNN,
    FullAugTrainDataset,
    MicroDSConvCNN,
    TeacherSimpleCNN,
    build_test_suites,
    evaluate_model,
    set_seed,
)

warnings.filterwarnings("ignore")


def make_student(arch: str, drop_p: float) -> nn.Module:
    if arch == "Compact-GAP":
        m = CompactGAPCNN()
        m.drop = nn.Dropout(drop_p)
        return m
    elif arch == "Micro-DSConv":
        m = MicroDSConvCNN()
        m.drop = nn.Dropout(drop_p)
        return m
    raise ValueError(arch)


def train_cosine(
    tag: str,
    model: nn.Module,
    train_imgs: torch.Tensor,
    train_labels: torch.Tensor,
    device: torch.device,
    epochs: int,
    teacher: nn.Module | None = None,
    alpha: float = 0.0,
    temperature: float = 4.0,
    lr: float = LR,
):
    set_seed(SEED)
    model = model.to(device)
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    ds = FullAugTrainDataset(train_imgs, train_labels)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_fn = nn.CrossEntropyLoss()
    kl_fn = nn.KLDivLoss(reduction="batchmean")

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
                loss_ce = ce_fn(s_logits, yb)
                loss_kd = kl_fn(
                    F.log_softmax(s_logits / temperature, dim=1),
                    F.softmax(t_logits / temperature, dim=1),
                ) * (temperature * temperature)
                loss = (1.0 - alpha) * loss_ce + alpha * loss_kd
            else:
                loss = ce_fn(s_logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    elapsed = round(time.time() - t0, 2)
    print(f"[{tag:34s}] time={elapsed:5.1f}s", flush=True)
    return model, elapsed


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / "results"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(SEED)
    full_train = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transforms.ToTensor())
    raw_test = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transforms.ToTensor())

    all_train_imgs = full_train.data.unsqueeze(1).float() / 255.0
    all_train_labels = full_train.targets.long()
    perm = torch.randperm(len(all_train_labels), generator=torch.Generator().manual_seed(SEED))
    train_imgs, train_labels = all_train_imgs[perm[:54000]], all_train_labels[perm[:54000]]

    # 5% low-data subset (2,700 samples)
    low_imgs, low_labels = train_imgs[:2700], train_labels[:2700]

    test_imgs = raw_test.data.unsqueeze(1).float() / 255.0
    test_labels = raw_test.targets.long()
    suites = build_test_suites(test_imgs)

    # 1. Train stronger Patient Teacher (25 epochs + CosineAnnealingLR)
    print("--- Training Patient Teacher (25 Epochs, Cosine LR) ---", flush=True)
    teacher, t_sec = train_cosine("Patient-Teacher (25ep)", TeacherSimpleCNN(), train_imgs, train_labels, device, epochs=25)
    teacher_acc = evaluate_model(teacher, suites, test_labels, device)
    print(f"    -> Patient Teacher: Clean={teacher_acc['Clean']}% | Combined={teacher_acc['Combined']}% | AvgPert={teacher_acc['Perturbed_Avg']}%", flush=True)

    # 2. Hypothesis A: Patient KD (25 epochs, Cosine LR, Dropout=0.0) on full 54k data
    print("\n--- Hypothesis A: Patient 25-Epoch Cosine KD (Full 54k, drop=0.0) ---", flush=True)
    patient_rows = []
    for arch in ["Compact-GAP", "Micro-DSConv"]:
        m_nokd, sec1 = train_cosine(f"{arch} NoKD (25ep)", make_student(arch, 0.0), train_imgs, train_labels, device, epochs=25, lr=1.5e-3)
        acc1 = evaluate_model(m_nokd, suites, test_labels, device)
        print(f"    -> {arch} NoKD: Clean={acc1['Clean']}% | Combined={acc1['Combined']}% | AvgPert={acc1['Perturbed_Avg']}%", flush=True)
        patient_rows.append({"arch": arch, "method": "No-KD (25ep)", "time_sec": sec1, **acc1})

        m_kd, sec2 = train_cosine(
            f"{arch} +KD (25ep, T=4, a=0.5)", make_student(arch, 0.0), train_imgs, train_labels, device,
            epochs=25, teacher=teacher, alpha=0.5, temperature=4.0, lr=1.5e-3
        )
        acc2 = evaluate_model(m_kd, suites, test_labels, device)
        print(f"    -> {arch} +KD : Clean={acc2['Clean']}% | Combined={acc2['Combined']}% | AvgPert={acc2['Perturbed_Avg']}%", flush=True)
        patient_rows.append({"arch": arch, "method": "+KD (25ep)", "time_sec": sec2, **acc2})

    # 3. Hypothesis B: Low-Data Robotic Regime (5% = 2,700 samples, 30 epochs)
    print("\n--- Hypothesis B: Low-Data 5% (2,700 samples, 30ep) NoKD vs +KD ---", flush=True)
    lowdata_rows = []
    for arch in ["Compact-GAP", "Micro-DSConv"]:
        m_nokd, sec1 = train_cosine(f"{arch} LowData-5% NoKD", make_student(arch, 0.0), low_imgs, low_labels, device, epochs=30, lr=2e-3)
        acc1 = evaluate_model(m_nokd, suites, test_labels, device)
        print(f"    -> {arch} 5% NoKD: Clean={acc1['Clean']}% | Combined={acc1['Combined']}% | AvgPert={acc1['Perturbed_Avg']}%", flush=True)
        lowdata_rows.append({"arch": arch, "method": "No-KD (5% data)", "time_sec": sec1, **acc1})

        m_kd, sec2 = train_cosine(
            f"{arch} LowData-5% +KD", make_student(arch, 0.0), low_imgs, low_labels, device,
            epochs=30, teacher=teacher, alpha=0.7, temperature=4.0, lr=2e-3
        )
        acc2 = evaluate_model(m_kd, suites, test_labels, device)
        print(f"    -> {arch} 5% +KD : Clean={acc2['Clean']}% | Combined={acc2['Combined']}% | AvgPert={acc2['Perturbed_Avg']}%", flush=True)
        lowdata_rows.append({"arch": arch, "method": "+KD (5% data)", "time_sec": sec2, **acc2})

    out = {
        "patient_teacher": {"id": "Patient-Teacher (25ep)", "params": 421642, "time_sec": t_sec, **teacher_acc},
        "patient_25ep": patient_rows,
        "lowdata_5pct": lowdata_rows,
    }
    with open(out_dir / "stage5_kd_diag.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved diagnostic results to:", out_dir / "stage5_kd_diag.json", flush=True)


if __name__ == "__main__":
    main()
