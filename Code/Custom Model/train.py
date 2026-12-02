# train.py
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split

from model import VTOLTCNClassifier
from parallel_analysis import SpeedupTracker
from vtol_dataset import VTOLDataset


class FocalLoss(nn.Module):
    """
    Focal Loss for class-imbalanced multi-class problems.
    gamma=2.0 down-weights easy (well-classified) examples so
    the model focuses on hard VTOL transition windows.
    """
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets,
                             weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def _make_loaders(dataset, batch_size: int,
                  num_workers: int, pin_memory: bool):
    """Split dataset 70/15/15 and return (train, val, test) DataLoaders."""
    n_val   = max(1, int(0.15 * len(dataset)))
    n_test  = max(1, int(0.15 * len(dataset)))
    n_train = len(dataset) - n_val - n_test

    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    # Weighted sampler: compensates for class-size differences
    train_labels  = [dataset.y[i].item() for i in train_set.indices]
    class_counts  = np.bincount(train_labels, minlength=3)
    sample_weights = [1.0 / class_counts[lbl] for lbl in train_labels]
    sampler = WeightedRandomSampler(sample_weights,
                                    num_samples=len(sample_weights),
                                    replacement=True)

    shared = dict(num_workers=num_workers, pin_memory=pin_memory,
                  persistent_workers=(num_workers > 0))

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              sampler=sampler, prefetch_factor=2
                              if num_workers > 0 else None, **shared)
    val_loader   = DataLoader(val_set,   batch_size=batch_size * 2,
                              shuffle=False, **shared)
    test_loader  = DataLoader(test_set,  batch_size=batch_size * 2,
                              shuffle=False, **shared)

    return train_loader, val_loader, test_loader


def train(data_root: str,
          epochs:      int   = 50,
          batch_size:  int   = 64,
          seq_len:     int   = 200,
          stride:      int   = 25,
          lr:          float = 3e-4,
          num_workers: int   = 4,
          output_dir:  str   = "outputs") -> tuple:
    """
    Full training pipeline.
    Returns (trained_model, SpeedupTracker).
    """
    os.makedirs(output_dir, exist_ok=True)
    checkpoint = os.path.join(output_dir, "best_vtol_tcn.pt")

    # ── Device setup ─────────────────────────────────────────────────────
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda   = device.type == "cuda"
    pin_memory = use_cuda          # pin_memory is only useful with CUDA
    print(f"\n[train] Device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────
    dataset    = VTOLDataset(data_root, seq_len=seq_len, stride=stride)
    n_features = dataset.n_features
    dataset.summary()
    print(f"[train] Dataset: {len(dataset)} windows × {n_features} features")

    train_loader, val_loader, test_loader = _make_loaders(
        dataset, batch_size, num_workers, pin_memory
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = VTOLTCNClassifier(
        n_features=n_features, n_classes=3,
        kernel_size=7, n_channels=[64, 128, 128, 256, 256], dropout=0.25
    ).to(device)

    if use_cuda and torch.cuda.device_count() > 1:
        print(f"[train] {torch.cuda.device_count()} GPUs → DataParallel")
        model = nn.DataParallel(model)

    # ── Loss / optimiser / scheduler ─────────────────────────────────────
    criterion = FocalLoss(gamma=2.0,
                          weight=dataset.class_weights().to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr * 10,
        steps_per_epoch=len(train_loader),
        epochs=epochs, pct_start=0.3
    )

    # GradScaler and autocast: device-aware, no-op on CPU
    scaler    = torch.amp.GradScaler(device, enabled=use_cuda)  # ← fixed
    amp_ctx   = lambda: torch.amp.autocast(               # ← fixed
        device_type=device.type, enabled=use_cuda
    )

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_acc   = 0.0
    patience_count = 0
    PATIENCE       = 10
    tracker        = SpeedupTracker()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        tracker.start_epoch()

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with amp_ctx():
                logits = model(X_batch)
                loss   = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            correct    += (logits.argmax(1) == y_batch).sum().item()
            total      += len(y_batch)

        tracker.end_epoch()

        # ── Validation ────────────────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b = X_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                with amp_ctx():
                    out = model(X_b)
                val_correct += (out.argmax(1) == y_b).sum().item()
                val_total   += len(y_b)

        train_acc = correct / total
        val_acc   = val_correct / val_total
        ep_time   = tracker.epoch_times[-1]

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Loss: {total_loss / len(train_loader):.4f} | "
              f"Train: {train_acc:.4f} | "
              f"Val: {val_acc:.4f} | "
              f"Time: {ep_time:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            torch.save(model.state_dict(), checkpoint)
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"[train] Early stopping at epoch {epoch}")
                break

    # ── Test evaluation ───────────────────────────────────────────────────
    model.load_state_dict(torch.load(checkpoint, map_location=device,
                                     weights_only=True))   # ← avoids pickle warning
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device, non_blocking=True)
            with amp_ctx():
                out = model(X_b)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(y_b.numpy())

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(classification_report(all_labels, all_preds,
                                 target_names=["Normal",
                                               "GPS Spoofing",
                                               "Ping DoS"]))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    return model, tracker