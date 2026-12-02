# base_train.py
"""
Training script for the base paper global model.

Saves ALL outputs so compare.py can load them without re-running:
  outputs/base_model/
    ├── epoch_history.csv        ← epoch-by-epoch loss/acc (train + val)
    ├── test_metrics.csv         ← final precision/recall/F1/accuracy
    ├── confusion_matrix.csv     ← 3×3 confusion matrix
    ├── predictions.csv          ← y_true, y_pred, probs per test sample
    ├── roc_data.npz             ← FPR/TPR arrays for ROC curve
    └── best_base_model.pt       ← best checkpoint
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

CLASS_NAMES = ["Normal", "GPS Spoofing", "Ping DoS"]


# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets,
                             weight=self.weight, reduction="none")
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


# ── Training loop ─────────────────────────────────────────────────────────────

def train_base_model(model:         nn.Module,
                     train_loader:  DataLoader,
                     val_loader:    DataLoader,
                     vtol_loader:   DataLoader,
                     class_weights: torch.Tensor,
                     device:        torch.device,
                     epochs:        int   = 50,
                     lr:            float = 3e-4,
                     patience:      int   = 10,
                     output_dir:    str   = "outputs/base_model") -> str:
    """
    Train the base paper model. Returns path to output_dir.

    Three loaders:
      train_loader  — ALL UAV types (global training distribution)
      val_loader    — ALL UAV types (global validation)
      vtol_loader   — VTOL-only    (VTOL-specific test evaluation)
    """
    os.makedirs(output_dir, exist_ok=True)
    ckpt = os.path.join(output_dir, "best_base_model.pt")

    model     = model.to(device)
    use_amp   = device.type == "cuda"
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[base_train] Parameters : {n_params:,}")
    print(f"[base_train] Device     : {device}")
    print(f"[base_train] AMP        : {use_amp}")
    print(f"[base_train] Train batches: {len(train_loader)}")

    criterion = FocalLoss(gamma=2.0, weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr * 10,
        steps_per_epoch=len(train_loader),
        epochs=epochs, pct_start=0.3
    )
    scaler    = torch.amp.GradScaler(device.type, enabled=use_amp)

    # History buffers
    history = {
        "epoch":      [], "train_loss": [], "val_loss":  [],
        "train_acc":  [], "val_acc":    [], "epoch_time": [], "lr": []
    }

    best_val  = 0.0
    pat_count = 0
    stopped_early = False

    for ep in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        t0 = time.perf_counter()
        tl, cor, tot = 0.0, 0, 0

        for Xb, yb in train_loader:
            Xb = Xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                out  = model(Xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            tl  += loss.item()
            cor += (out.argmax(1) == yb).sum().item()
            tot += len(yb)

        ep_time   = time.perf_counter() - t0
        tr_loss   = tl / len(train_loader)
        tr_acc    = cor / tot

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    out  = model(Xb)
                    loss = criterion(out, yb)
                vl += loss.item()
                vc += (out.argmax(1) == yb).sum().item()
                vt += len(yb)

        va_loss = vl / len(val_loader)
        va_acc  = vc / vt
        cur_lr  = scheduler.get_last_lr()[0]

        # Log
        history["epoch"].append(ep)
        history["train_loss"].append(round(tr_loss, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["val_acc"].append(round(va_acc, 6))
        history["epoch_time"].append(round(ep_time, 3))
        history["lr"].append(round(cur_lr, 8))

        print(f"  Ep {ep:3d}/{epochs} | "
              f"Loss {tr_loss:.4f}/{va_loss:.4f} | "
              f"Acc {tr_acc:.4f}/{va_acc:.4f} | "
              f"{ep_time:.1f}s | LR {cur_lr:.2e}")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), ckpt)
            pat_count = 0
        else:
            pat_count += 1
            if pat_count >= patience:
                print(f"  [early stop @ epoch {ep}]")
                stopped_early = True
                break

    # Save epoch history CSV
    hist_path = os.path.join(output_dir, "epoch_history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"\n  Epoch history → {hist_path}")

    # ── Final evaluation on VTOL-only test set ─────────────────────────────
    print("\n[base_train] Evaluating on VTOL-only test set...")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    preds, probs_all, trues = [], [], []
    with torch.no_grad():
        for Xb, yb in vtol_loader:
            Xb = Xb.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                out = model(Xb)
            prob = torch.softmax(out, dim=-1)
            preds.extend(out.argmax(1).cpu().numpy())
            probs_all.extend(prob.cpu().numpy())
            trues.extend(yb.numpy())

    y_true = np.array(trues)
    y_pred = np.array(preds)
    y_prob = np.array(probs_all)

    # Classification report
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )

    print("\n" + "="*55)
    print("BASE MODEL — VTOL-ONLY TEST RESULTS")
    print("="*55)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    # Save test_metrics.csv
    metrics_rows = []
    for cls in CLASS_NAMES:
        metrics_rows.append({
            "class":     cls,
            "precision": round(report[cls]["precision"],  4),
            "recall":    round(report[cls]["recall"],     4),
            "f1":        round(report[cls]["f1-score"],   4),
            "support":   int(report[cls]["support"]),
        })
    metrics_rows.append({
        "class":     "macro avg",
        "precision": round(report["macro avg"]["precision"],   4),
        "recall":    round(report["macro avg"]["recall"],      4),
        "f1":        round(report["macro avg"]["f1-score"],    4),
        "support":   int(report["macro avg"]["support"]),
    })
    metrics_rows.append({
        "class":     "accuracy",
        "precision": round(report["accuracy"], 4),
        "recall":    round(report["accuracy"], 4),
        "f1":        round(report["accuracy"], 4),
        "support":   len(y_true),
    })

    metrics_path = os.path.join(output_dir, "test_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
    print(f"\n  Test metrics → {metrics_path}")

    # Save confusion matrix CSV
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    cm_path = os.path.join(output_dir, "confusion_matrix.csv")
    cm_df.to_csv(cm_path)
    print(f"  Confusion matrix → {cm_path}")

    # Save predictions CSV
    pred_rows = []
    for i in range(len(y_true)):
        pred_rows.append({
            "y_true":  int(y_true[i]),
            "y_pred":  int(y_pred[i]),
            "prob_Normal":      round(float(y_prob[i, 0]), 5),
            "prob_GPS_Spoofing": round(float(y_prob[i, 1]), 5),
            "prob_Ping_DoS":    round(float(y_prob[i, 2]), 5),
        })
    pred_path = os.path.join(output_dir, "predictions.csv")
    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)
    print(f"  Predictions → {pred_path}")

    # Save ROC data
    roc_data = {}
    try:
        for i, cls in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_prob[:, i])
            roc_data[f"fpr_{cls}"] = fpr
            roc_data[f"tpr_{cls}"] = tpr
        roc_path = os.path.join(output_dir, "roc_data.npz")
        np.savez(roc_path, **roc_data)
        print(f"  ROC data → {roc_path}")
    except Exception as e:
        print(f"  [ROC] skipped: {e}")

    # Meta info
    meta = {
        "model_name":    ["1D-CNN Global Model (Base Paper)"],
        "n_params":      [n_params],
        "best_val_acc":  [round(best_val, 6)],
        "final_accuracy": [round(report["accuracy"], 6)],
        "macro_f1":      [round(report["macro avg"]["f1-score"], 6)],
        "stopped_early": [stopped_early],
        "total_epochs":  [len(history["epoch"])],
        "avg_epoch_time": [round(np.mean(history["epoch_time"]), 3)],
        "checkpoint":    [ckpt],
    }
    meta_path = os.path.join(output_dir, "meta.csv")
    pd.DataFrame(meta).to_csv(meta_path, index=False)
    print(f"  Meta → {meta_path}")

    print(f"\n[base_train] All outputs saved → {output_dir}/")
    return output_dir
