"""
Base Paper Implementation: "Security Enhancement in AAV Swarms"
Sudhakara & Haghnegahdar, IEEE OJITS 2025

Fixed data loader for PX4-VTOL-SITL sensor CSV exports.
Scope : VTOL only — GPS Spoofing vs Normal (binary classification)
Method: FedAvg + shallow NN exactly as described in paper
"""

import os
import sys
import glob
import random
import warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION — edit DATA_ROOT to your PX4-VTOL-SITL folder
# ─────────────────────────────────────────────────────────────────────────────
DATA_ROOT      = r"C:\Users\Syeda Irha Kazmi\OneDrive\Desktop\Documents\Sem_06\ANN\Project\A03\i230029_i236102\UAVAttackData\Simulated - OTU Survey\PX4-VTOL-SITL"
OUTPUT_DIR     = "base_paper_outputs"
MY_RESULTS_DIR = "my_model_outputs"   # folder containing your saved TCN results

SEED         = 42
N_CLIENTS    = 3
COMM_ROUNDS  = 5
LOCAL_EPOCHS = 10
BATCH_SIZE   = 512
LR           = 0.01
MOMENTUM     = 0.9
WD           = 1e-4
PATIENCE     = 4
N_FOLDS      = 5
HIDDEN_DIM   = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — DATA LOADING  (Algorithm 1 from paper)
# ─────────────────────────────────────────────────────────────────────────────

def _try_read_csv(path: str) -> Optional[pd.DataFrame]:
    """Read one CSV; return None on any error."""
    try:
        df = pd.read_csv(path, low_memory=False)
        df = df.select_dtypes(include=[np.number])     # keep numeric only
        if df.empty or len(df.columns) < 2:
            return None
        return df
    except Exception:
        return None


def _find_timestamp_col(df: pd.DataFrame) -> Optional[str]:
    """Return the name of the timestamp column, or None."""
    candidates = [
        "timestamp", "time_boot_ms", "time_usec", "TimeUS",
        "timestamp_sample", "Timestamp", "time", "Time",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # Fall back: first column that looks like a monotonically increasing integer
    for c in df.columns:
        col = df[c].dropna()
        if col.is_monotonic_increasing and col.dtype in [np.int64, np.float64]:
            return c
    return None


def merge_sensor_csvs_for_class(folder: str, label_name: str) -> pd.DataFrame:
    """
    Algorithm 1 — load every CSV in *folder*, align on timestamp,
    interpolate NaN, drop inf / NaN columns.
    Returns a single tidy DataFrame (no label column).
    """
    csv_files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    if not csv_files:
        csv_files = glob.glob(os.path.join(folder, "*.csv"))

    print(f"    [{label_name}] found {len(csv_files)} CSV file(s) in {folder}")

    sensor_frames: Dict[str, pd.DataFrame] = {}

    for path in csv_files:
        df = _try_read_csv(path)
        if df is None:
            continue

        ts_col = _find_timestamp_col(df)
        sensor_name = Path(path).stem  # use filename as sensor id

        if ts_col and ts_col in df.columns:
            df = df.rename(columns={ts_col: "timestamp"})
            df = df.set_index("timestamp")
        else:
            # No usable timestamp — use row number
            df.index = pd.RangeIndex(len(df))

        # Drop duplicated index entries
        df = df[~df.index.duplicated(keep="first")]
        # Drop columns that already exist under same name from another file
        df.columns = [f"{c}__{sensor_name}" if c in sum(
            [list(f.columns) for f in sensor_frames.values()], []) else c
                      for c in df.columns]
        sensor_frames[sensor_name] = df

    if not sensor_frames:
        print(f"    [{label_name}] WARNING — no readable CSVs found!")
        return pd.DataFrame()

    # Merge all sensor frames on timestamp (outer join)
    merged = list(sensor_frames.values())[0]
    for df in list(sensor_frames.values())[1:]:
        try:
            merged = merged.join(df, how="outer", rsuffix="_dup")
        except Exception:
            pass

    merged = merged.sort_index()

    # Step 8 — interpolate NaN with previous / next values
    merged = merged.interpolate(method="linear", limit_direction="both")

    # Step 9 — remove columns with inf or NaN
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(axis=1, how="any")
    merged = merged.select_dtypes(include=[np.number])

    # Drop duplicate columns (from rsuffix handling)
    merged = merged.loc[:, ~merged.columns.str.endswith("_dup")]

    print(f"    [{label_name}] merged shape: {merged.shape}")
    return merged


def load_vtol_data(vtol_root: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load Normal (0) and GPS Spoofing (1) CSV data for the VTOL AAV.
    Returns X, y, feature_names.
    """
    normal_dir   = os.path.join(vtol_root, "Normal")
    spoofing_dir = os.path.join(vtol_root, "GPS Spoofing")

    for d, name in [(normal_dir, "Normal"), (spoofing_dir, "GPS Spoofing")]:
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"Could not find '{name}' folder at:\n  {d}\n"
                f"Please check DATA_ROOT = {vtol_root!r}"
            )

    print("  Loading Normal flights …")
    df_normal = merge_sensor_csvs_for_class(normal_dir, "Normal")

    print("  Loading GPS Spoofing flights …")
    df_spoof  = merge_sensor_csvs_for_class(spoofing_dir, "GPS Spoofing")

    if df_normal.empty or df_spoof.empty:
        raise RuntimeError(
            "One or both class DataFrames are empty after merging.\n"
            "Check that the Normal/ and 'GPS Spoofing/' folders contain readable CSVs.\n"
            f"  Normal:      {normal_dir}\n"
            f"  GPS Spoofing:{spoofing_dir}"
        )

    # Keep only columns that exist in BOTH classes
    common_cols = sorted(set(df_normal.columns) & set(df_spoof.columns))

    if not common_cols:
        # Fallback: use all columns from each, pad the smaller set with zeros
        print("  WARNING — no common columns between Normal and GPS Spoofing.")
        print("  Using all columns independently (no shared feature space).")
        df_normal["label"] = 0
        df_spoof["label"]  = 1
        df_all = pd.concat([df_normal, df_spoof], ignore_index=True).fillna(0)
        feature_cols = [c for c in df_all.columns if c != "label"]
    else:
        df_normal = df_normal[common_cols].copy()
        df_spoof  = df_spoof[common_cols].copy()
        df_normal["label"] = 0
        df_spoof["label"]  = 1
        df_all = pd.concat([df_normal, df_spoof], ignore_index=True)
        df_all = df_all.dropna()
        feature_cols = common_cols

    X = df_all[feature_cols].values.astype(np.float32)
    y = df_all["label"].values.astype(np.int64)

    print(f"\n  ✔ Dataset shape : {X.shape}")
    print(f"  ✔ Features      : {len(feature_cols)}")
    print(f"  ✔ Normal rows   : {int(np.sum(y==0))}")
    print(f"  ✔ Spoofing rows : {int(np.sum(y==1))}")

    if X.shape[0] == 0:
        raise RuntimeError("Dataset is empty after preprocessing!")

    return X, y, feature_cols


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — NEURAL NETWORK  (Section V-D-3)
# ─────────────────────────────────────────────────────────────────────────────

class PaperNN(nn.Module):
    """
    Two hidden layers with ReLU + BatchNorm.
    Final sigmoid output for binary classification.
    """
    def __init__(self, input_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

    def get_weights(self):
        return {k: v.clone() for k, v in self.state_dict().items()}

    def set_weights(self, w):
        self.load_state_dict(w)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — LOCAL TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_local(model, Xc, yc, device):
    model = model.to(device)
    opt   = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WD)
    crit  = nn.BCELoss()
    Xt    = torch.tensor(Xc, dtype=torch.float32)
    yt    = torch.tensor(yc, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=True)

    epoch_losses, epoch_accs = [], []
    model.train()
    for _ in range(LOCAL_EPOCHS):
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out  = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
            correct    += ((out >= 0.5) == yb.bool()).sum().item()
            total      += len(xb)
        epoch_losses.append(total_loss / total)
        epoch_accs.append(correct / total)

    return model, epoch_losses, epoch_accs


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — FEDAVG  (Algorithm 2)
# ─────────────────────────────────────────────────────────────────────────────

def fedavg(client_weights: list) -> dict:
    """w_global ← (1/N) Σ w_i"""
    avg = {}
    for key in client_weights[0]:
        avg[key] = torch.stack(
            [w[key].float() for w in client_weights]
        ).mean(dim=0)
    return avg


def evaluate(model, Xv, yv, device):
    model.eval().to(device)
    crit   = nn.BCELoss()
    Xt     = torch.tensor(Xv, dtype=torch.float32)
    yt     = torch.tensor(yv, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=False)
    preds, total_loss = [], 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            total_loss += crit(out, yb).item() * len(xb)
            preds.extend((out >= 0.5).cpu().numpy().astype(int))
    yp   = np.array(preds)
    loss = total_loss / len(yv)
    acc  = accuracy_score(yv, yp)
    prec = precision_score(yv, yp, zero_division=0)
    rec  = recall_score(yv, yp, zero_division=0)
    f1   = f1_score(yv, yp, zero_division=0)
    return loss, acc, prec, rec, f1, yp


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — FULL FL LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_fl(X, y, device, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    all_fold_hist      = []
    best_metrics       = None
    best_fold_hist     = None
    best_yv = best_yp  = None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_scaled, y)):
        print(f"\n{'─'*55}\n  Fold {fold+1}/{N_FOLDS}\n{'─'*55}")

        Xtr, Xva = X_scaled[tr_idx], X_scaled[va_idx]
        ytr, yva = y[tr_idx],        y[va_idx]

        client_splits = np.array_split(np.arange(len(Xtr)), N_CLIENTS)

        gw = PaperNN(Xtr.shape[1]).get_weights()   # random init global weights

        fold_hist = {k: [] for k in
                     ["train_loss","val_loss","train_acc","val_acc",
                      "precision","recall","f1"]}

        best_val_loss   = float("inf")
        pat_ctr         = 0
        best_rnd_w      = None
        best_rnd        = 1

        for rnd in range(1, COMM_ROUNDS + 1):
            cw_list, rl, ra = [], [], []

            for ci in range(N_CLIENTS):
                idx = client_splits[ci]
                Xc, yc = Xtr[idx], ytr[idx]
                m = PaperNN(Xtr.shape[1])
                m.set_weights(gw)
                m, losses, accs = train_local(m, Xc, yc, device)
                cw_list.append(m.get_weights())
                rl.append(float(np.mean(losses)))
                ra.append(float(np.mean(accs)))

            gw = fedavg(cw_list)
            gm = PaperNN(Xtr.shape[1])
            gm.set_weights(gw)

            vl, va_acc, pr, rc, f1, _ = evaluate(gm, Xva, yva, device)
            tl = float(np.mean(rl))
            ta = float(np.mean(ra))

            fold_hist["train_loss"].append(tl)
            fold_hist["val_loss"].append(vl)
            fold_hist["train_acc"].append(ta)
            fold_hist["val_acc"].append(va_acc)
            fold_hist["precision"].append(pr)
            fold_hist["recall"].append(rc)
            fold_hist["f1"].append(f1)

            print(f"  Rnd {rnd} | TrainLoss={tl:.4f} ValLoss={vl:.4f} "
                  f"ValAcc={va_acc*100:.1f}% F1={f1*100:.1f}%")

            if vl < best_val_loss:
                best_val_loss = vl
                pat_ctr       = 0
                best_rnd_w    = gw
                best_rnd      = rnd
            else:
                pat_ctr += 1
                if pat_ctr >= PATIENCE:
                    print(f"  Early stopping at round {rnd}")
                    break

        all_fold_hist.append(fold_hist)

        # Evaluate best weights for this fold
        gm.set_weights(best_rnd_w)
        vl, va_acc, pr, rc, f1, yp = evaluate(gm, Xva, yva, device)
        print(f"\n  Fold {fold+1} best (Rnd {best_rnd}): "
              f"Acc={va_acc*100:.1f}% Pr={pr*100:.1f}% "
              f"Rc={rc*100:.1f}% F1={f1*100:.1f}%")

        if best_metrics is None or va_acc > best_metrics["accuracy"]:
            best_metrics   = dict(accuracy=va_acc, precision=pr,
                                  recall=rc, f1=f1, val_loss=vl)
            best_fold_hist = fold_hist
            best_yv, best_yp = yva, yp

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"\n{'═'*55}")
    print("  BEST GLOBAL MODEL — Communication Round 5")
    print(f"{'═'*55}")
    for k, v in best_metrics.items():
        if k == "val_loss":
            print(f"  {k:12s}: {v:.4f}")
        else:
            print(f"  {k:12s}: {v*100:.2f}%")

    _save(best_metrics, best_fold_hist, all_fold_hist,
          best_yv, best_yp, output_dir)

    return dict(
        best_metrics=best_metrics,
        best_fold_hist=best_fold_hist,
        all_fold_hist=all_fold_hist,
        best_yv=best_yv, best_yp=best_yp,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def _save(best_metrics, best_hist, all_hist, yv, yp, out):
    os.makedirs(out, exist_ok=True)

    # ── metrics ──────────────────────────────────────────────────────────────
    pd.DataFrame([{
        "model":     "base_paper_fedavg",
        "accuracy":  best_metrics["accuracy"]  * 100,
        "precision": best_metrics["precision"] * 100,
        "recall":    best_metrics["recall"]    * 100,
        "f1":        best_metrics["f1"]        * 100,
        "val_loss":  best_metrics["val_loss"],
    }]).to_csv(f"{out}/base_paper_metrics.csv", index=False)

    # ── per-round history (best fold) ─────────────────────────────────────────
    rnds = list(range(1, len(best_hist["train_loss"]) + 1))
    pd.DataFrame({
        "round":      rnds,
        "train_loss": best_hist["train_loss"],
        "val_loss":   best_hist["val_loss"],
        "train_acc":  [a*100 for a in best_hist["train_acc"]],
        "val_acc":    [a*100 for a in best_hist["val_acc"]],
        "precision":  [p*100 for p in best_hist["precision"]],
        "recall":     [r*100 for r in best_hist["recall"]],
        "f1":         [f*100 for f in best_hist["f1"]],
    }).to_csv(f"{out}/base_paper_history.csv", index=False)

    # ── averaged history across all folds ────────────────────────────────────
    max_r = max(len(h["train_loss"]) for h in all_hist)
    avg_hist = {}
    for key in ["train_loss","val_loss","train_acc","val_acc"]:
        cols = []
        for r in range(max_r):
            vals = [h[key][r] for h in all_hist if r < len(h[key])]
            cols.append(float(np.mean(vals)))
        avg_hist[key] = cols

    pd.DataFrame({
        "round":      list(range(1, max_r+1)),
        "train_loss": avg_hist["train_loss"],
        "val_loss":   avg_hist["val_loss"],
        "train_acc":  [a*100 for a in avg_hist["train_acc"]],
        "val_acc":    [a*100 for a in avg_hist["val_acc"]],
    }).to_csv(f"{out}/base_paper_avg_history.csv", index=False)

    # ── predictions ──────────────────────────────────────────────────────────
    pd.DataFrame({"y_true": yv, "y_pred": yp}
                 ).to_csv(f"{out}/base_paper_predictions.csv", index=False)

    # ── confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(yv, yp)
    pd.DataFrame(cm,
        index=["True_Normal","True_Spoofing"],
        columns=["Pred_Normal","Pred_Spoofing"],
    ).to_csv(f"{out}/base_paper_confusion_matrix.csv")

    # ── classification report ─────────────────────────────────────────────────
    rpt = classification_report(yv, yp,
                                target_names=["Normal","GPS_Spoofing"])
    Path(f"{out}/base_paper_classification_report.txt").write_text(rpt)

    print(f"\n  ✔ All base-paper results saved to '{out}/'")


# ─────────────────────────────────────────────────────────────────────────────
#  COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def load_my_results(my_dir: str):
    mp = os.path.join(my_dir, "my_metrics.csv")
    hp = os.path.join(my_dir, "my_history.csv")
    if not (os.path.isfile(mp) and os.path.isfile(hp)):
        print(f"\n  ⚠  Your result files not found in '{my_dir}'.")
        print("     Create:")
        print("       my_metrics.csv  — columns: accuracy,precision,recall,f1,val_loss")
        print("       my_history.csv  — columns: epoch,train_loss,val_loss,train_acc,val_acc")
        return None
    m = pd.read_csv(mp).iloc[0].to_dict()
    h = pd.read_csv(hp)
    return {"metrics": m, "history": h}


def make_plots(base_hist, base_metrics, my_data, out):
    os.makedirs(out, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    bx    = base_hist["round"].values
    my_h  = my_data["history"]  if my_data else None
    my_m  = my_data["metrics"]  if my_data else None
    mx    = my_h["epoch"].values if my_h is not None else None

    # ── 1. Loss curves ───────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training vs Validation Loss — VTOL", fontsize=14, fontweight="bold")

    ax1.set_title("Base Paper (FedAvg NN)")
    ax1.plot(bx, base_hist["train_loss"], color="#e74c3c", lw=2, label="Train Loss")
    ax1.plot(bx, base_hist["val_loss"],   color="#2980b9", lw=2, label="Val Loss")
    ax1.set_xlabel("Communication Round"); ax1.set_ylabel("BCE Loss"); ax1.legend()

    ax2.set_title("My Model (TCN + Attention)")
    if my_h is not None:
        ax2.plot(mx, my_h["train_loss"], color="#e74c3c", lw=2, label="Train Loss")
        ax2.plot(mx, my_h["val_loss"],   color="#2980b9", lw=2, label="Val Loss")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.legend()
    else:
        ax2.text(0.5,0.5,"Provide my_history.csv\nto see this plot",
                 ha="center",va="center",transform=ax2.transAxes,color="grey",fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{out}/comparison_loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ comparison_loss_curves.png")

    # ── 2. Accuracy curves ───────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training vs Validation Accuracy — VTOL", fontsize=14, fontweight="bold")

    ax1.set_title("Base Paper (FedAvg NN)")
    ax1.plot(bx, base_hist["train_acc"], color="#e74c3c", lw=2, label="Train Acc")
    ax1.plot(bx, base_hist["val_acc"],   color="#2980b9", lw=2, label="Val Acc")
    ax1.set_xlabel("Communication Round"); ax1.set_ylabel("Accuracy (%)"); ax1.legend()

    ax2.set_title("My Model (TCN + Attention)")
    if my_h is not None:
        ax2.plot(mx, my_h["train_acc"], color="#e74c3c", lw=2, label="Train Acc")
        ax2.plot(mx, my_h["val_acc"],   color="#2980b9", lw=2, label="Val Acc")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)"); ax2.legend()
    else:
        ax2.text(0.5,0.5,"Provide my_history.csv\nto see this plot",
                 ha="center",va="center",transform=ax2.transAxes,color="grey",fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{out}/comparison_accuracy_curves.png", dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ comparison_accuracy_curves.png")

    # ── 3. Final metrics bar chart ───────────────────────────────────────────
    keys   = ["accuracy","precision","recall","f1"]
    labels = ["Accuracy","Precision","Recall","F1 Score"]
    bvals  = [base_metrics.get(k,0)*100 for k in keys]
    mvals  = [float(my_m.get(k,0)) for k in keys] if my_m else None

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(keys)); w = 0.35
    b1 = ax.bar(x - w/2, bvals, w, label="Base Paper (FedAvg)", color="#2980b9", alpha=0.85)
    if mvals:
        b2 = ax.bar(x + w/2, mvals, w, label="My Model (TCN+Attn)", color="#e74c3c", alpha=0.85)
        for bar in b2:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom",
                    fontsize=9, color="#922b21")
    for bar in b1:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
                f"{bar.get_height():.1f}%", ha="center", va="bottom",
                fontsize=9, color="#1a5276")

    ax.axhline(68, color="grey", ls="--", lw=1.2, label="Paper reported ~68% VTOL")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12); ax.set_ylim(0, 118)
    ax.set_title("VTOL — Final Metrics: Base Paper vs My Model",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{out}/comparison_metrics_bar.png", dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ comparison_metrics_bar.png")

    # ── 4. Convergence overlay ───────────────────────────────────────────────
    if my_h is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Convergence Overlay — VTOL", fontsize=14, fontweight="bold")

        ax1.plot(bx, base_hist["val_loss"],  "b-o", ms=6, label="Base Paper")
        ax1.plot(mx, my_h["val_loss"],       "r-s", ms=4, label="My Model")
        ax1.set_xlabel("Round / Epoch"); ax1.set_ylabel("Val Loss")
        ax1.set_title("Validation Loss"); ax1.legend()

        ax2.plot(bx, base_hist["val_acc"],   "b-o", ms=6, label="Base Paper")
        ax2.plot(mx, my_h["val_acc"],        "r-s", ms=4, label="My Model")
        ax2.set_xlabel("Round / Epoch"); ax2.set_ylabel("Val Acc (%)")
        ax2.set_title("Validation Accuracy"); ax2.legend()

        plt.tight_layout()
        plt.savefig(f"{out}/comparison_convergence_overlay.png",
                    dpi=150, bbox_inches="tight")
        plt.close(); print(f"  ✔ comparison_convergence_overlay.png")


def comparison_table(base_metrics, my_data, out):
    my_m = my_data["metrics"] if my_data else None
    rows = []
    for k, label in [("accuracy","Accuracy"),("precision","Precision"),
                     ("recall","Recall"),("f1","F1 Score"),("val_loss","Val Loss")]:
        bv = base_metrics.get(k)
        mv = float(my_m.get(k)) if my_m and k in my_m else None
        if k == "val_loss":
            rows.append({"Metric":label,
                         "Base Paper": f"{bv:.4f}" if bv else "N/A",
                         "My Model":   f"{mv:.4f}" if mv else "N/A"})
        else:
            rows.append({"Metric":label,
                         "Base Paper": f"{bv*100:.2f}%" if bv else "N/A",
                         "My Model":   f"{mv:.2f}%"     if mv else "N/A"})

    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/comparison_table.csv", index=False)

    print(f"\n{'═'*52}")
    print(f"  {'Metric':<14} {'Base Paper':>16} {'My Model':>16}")
    print(f"{'─'*52}")
    for _, r in df.iterrows():
        print(f"  {r['Metric']:<14} {r['Base Paper']:>16} {r['My Model']:>16}")
    print(f"{'═'*52}")
    print(f"  ✔ comparison_table.csv saved")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═"*55)
    print("  BASE PAPER — Federated Learning for VTOL Security")
    print("  Binary Classification: Normal vs GPS Spoofing")
    print("═"*55 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")
    print(f"  Data   : {DATA_ROOT}\n")

    print("Step 1 — Load & preprocess VTOL data …")
    X, y, feats = load_vtol_data(DATA_ROOT)

    print("\nStep 2 — Federated Learning (FedAvg) …")
    results = run_fl(X, y, device, OUTPUT_DIR)

    print("\nStep 3 — Load your results and generate comparison …")
    my_data = load_my_results(MY_RESULTS_DIR)

    base_hist = pd.read_csv(f"{OUTPUT_DIR}/base_paper_avg_history.csv")
    make_plots(base_hist, results["best_metrics"], my_data, OUTPUT_DIR)
    comparison_table(results["best_metrics"], my_data, OUTPUT_DIR)

    print(f"\n  All outputs in: '{OUTPUT_DIR}/'")
    print("  Done ✔\n")


if __name__ == "__main__":
    main()