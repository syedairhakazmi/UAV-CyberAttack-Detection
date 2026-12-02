# base_data_loader.py
"""
Data loader for the BASE PAPER global model.

KEY DIFFERENCE from custom model:
  - Custom model: trained on PX4-VTOL-SITL only  → 100% VTOL accuracy
  - Base paper:   trained on ALL UAV types mixed   → ~68% VTOL accuracy
    (federated global model generalizes across UAV types,
     losing VTOL-specific discriminative features)

UAV folders used (all under DATA_ROOT parent):
  PX4-VTOL-SITL/   PX4-PLANE-SITL/   PX4-QUAD-SITL/
  PX4-TAIL-SITL/   PX4-H480-SITL/

Attack classes (same across all UAV types):
  Normal → 0   |   GPS Spoofing → 1   |   Ping DoS → 2
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLASS_MAP   = {"Normal": 0, "GPS Spoofing": 1, "Ping DoS": 2}
CLASS_NAMES = ["Normal", "GPS Spoofing", "Ping DoS"]
RANDOM_SEED = 42

# All UAV platform folders — base paper trains on ALL of these
ALL_UAV_FOLDERS = [
    "PX4-VTOL-SITL",
    "PX4-PLANE-SITL",
    "PX4-QUAD-SITL",
    "PX4-TAIL-SITL",
    "PX4-H480-SITL",
]

# VTOL-only folder — used for VTOL-specific test evaluation
VTOL_FOLDER = "PX4-VTOL-SITL"

SELECTED_SENSORS = [
    "sensor_combined", "ekf2_innovations", "ekf_gps_drift",
    "position_controller", "rate_ctrl_status", "estimator_status",
    "vehicle_air", "actuator_outputs", "ekf2_timestamps",
]


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _load_csv(path: Path):
    try:
        df = pd.read_csv(path, index_col=0).select_dtypes(include=[np.number])
        return df if not df.empty else None
    except Exception:
        return None


def _merge_folder(folder: Path) -> pd.DataFrame:
    files    = list(folder.glob("*.csv"))
    filtered = [f for f in files if any(s in f.stem for s in SELECTED_SENSORS)]
    if not filtered:
        filtered = files
    with ThreadPoolExecutor(max_workers=4) as ex:
        dfs = [d for d in ex.map(_load_csv, filtered) if d is not None]
    if not dfs:
        return pd.DataFrame()
    merged = dfs[0]
    for i, d in enumerate(dfs[1:]):
        merged = merged.join(d, how="outer", rsuffix=f"__s{i}")
    merged = (merged.sort_index()
                    .interpolate(method="linear", limit_direction="both")
                    .fillna(0.0)
                    .replace([np.inf, -np.inf], 0.0))
    return merged.loc[:, merged.var() > 1e-8]


def _make_windows(data: np.ndarray, label: int,
                  seq_len: int, stride: int):
    windows = []
    for s in range(0, len(data) - seq_len + 1, stride):
        windows.append((data[s:s + seq_len], label))
    return windows


# ── Dataset: ALL UAV types mixed ──────────────────────────────────────────────

class GlobalUAVDataset(Dataset):
    """
    Loads data from ALL UAV platform folders and mixes them.
    This replicates the federated global model's training distribution.

    Args:
        sitl_root:  parent folder containing PX4-VTOL-SITL/, PX4-PLANE-SITL/, etc.
        uav_folders: list of UAV subfolders to include
        seq_len, stride: sliding window parameters
    """
    def __init__(self, sitl_root: str,
                 uav_folders: list = None,
                 seq_len: int = 200,
                 stride:  int = 25,
                 scaler:  StandardScaler = None):
        root = Path(sitl_root)
        if uav_folders is None:
            uav_folders = ALL_UAV_FOLDERS

        all_cols_set = set()
        # Pass 1: discover global column union across ALL platforms + classes
        frames = {}   # (uav, cls) → DataFrame
        for uav in uav_folders:
            uav_path = root / uav
            if not uav_path.exists():
                print(f"  [skip] {uav} not found at {uav_path}")
                continue
            for cls in CLASS_MAP:
                cls_path = uav_path / cls
                if not cls_path.exists():
                    continue
                df = _merge_folder(cls_path)
                if df.empty:
                    continue
                frames[(uav, cls)] = df
                all_cols_set.update(df.columns)
                print(f"  {uav:<20} {cls:<15} rows={len(df):>6}  cols={df.shape[1]}")

        if not frames:
            raise RuntimeError(
                f"No data loaded. Check sitl_root='{sitl_root}'\n"
                f"Expected subfolders: {uav_folders}"
            )

        all_cols = sorted(all_cols_set)
        print(f"\n  Global feature set (all UAVs): {len(all_cols)} columns")

        # Pass 2: align + window
        windows, labels, sources = [], [], []
        for (uav, cls), df in frames.items():
            data = df.reindex(columns=all_cols, fill_value=0.0).values.astype(np.float32)
            wins = _make_windows(data, CLASS_MAP[cls], seq_len, stride)
            windows.extend([w[0] for w in wins])
            labels.extend([w[1] for w in wins])
            sources.extend([uav] * len(wins))

        if not windows:
            raise RuntimeError("Zero windows created.")

        X = np.stack(windows)   # (N, T, F)
        y = np.array(labels)
        N, T, F = X.shape
        print(f"\n  Total stacked (all UAVs): {N} windows × {T} × {F}")

        # Normalize
        X_flat = X.reshape(-1, F)
        if scaler is None:
            scaler = StandardScaler()
            X_flat = scaler.fit_transform(X_flat).astype(np.float32)
        else:
            X_flat = scaler.transform(X_flat).astype(np.float32)
        X = X_flat.reshape(N, T, F)

        self.scaler      = scaler
        self.X           = torch.from_numpy(X)                         # (N, T, F) for 1D-CNN
        self.X_conv      = torch.from_numpy(X.transpose(0, 2, 1))     # (N, F, T)
        self.y           = torch.from_numpy(y).long()
        self.sources     = sources
        self.n_features  = F
        self.seq_len     = T
        self.feature_names = all_cols

    def __len__(self):         return len(self.y)
    def __getitem__(self, i):  return self.X_conv[i], self.y[i]

    def class_weights(self) -> torch.Tensor:
        counts = torch.bincount(self.y, minlength=3).float()
        w = 1.0 / (counts + 1e-8)
        return w / w.sum()

    def vtol_indices(self):
        """Return indices of windows from VTOL platform only."""
        return [i for i, s in enumerate(self.sources) if s == VTOL_FOLDER]


# ── VTOL-only test dataset ────────────────────────────────────────────────────

class VTOLTestDataset(Dataset):
    """
    Loads VTOL-only data with a pre-fitted scaler from the global model.
    Used to evaluate the base paper model on VTOL specifically → ~68%.
    """
    def __init__(self, vtol_root: str,
                 scaler: StandardScaler,
                 all_cols: list,
                 seq_len: int = 200,
                 stride:  int = 25):
        root = Path(vtol_root)
        windows, labels = [], []

        for cls in CLASS_MAP:
            cls_path = root / cls
            if not cls_path.exists():
                continue
            df = _merge_folder(cls_path)
            if df.empty:
                continue
            data = df.reindex(columns=all_cols, fill_value=0.0).values.astype(np.float32)
            wins = _make_windows(data, CLASS_MAP[cls], seq_len, stride)
            windows.extend([w[0] for w in wins])
            labels.extend([w[1] for w in wins])
            print(f"  [VTOL test] {cls:<15} → {len(wins)} windows")

        X = np.stack(windows)
        y = np.array(labels)
        N, T, F = X.shape

        X_flat = scaler.transform(X.reshape(-1, F)).astype(np.float32)
        X = X_flat.reshape(N, T, F).transpose(0, 2, 1)   # (N, F, T)

        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).long()
        self.n_features = F

    def __len__(self):         return len(self.y)
    def __getitem__(self, i):  return self.X[i], self.y[i]


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_base_dataloaders(sitl_root:   str,
                         vtol_root:   str,
                         batch_size:  int = 256,
                         num_workers: int = 2,
                         seq_len:     int = 200,
                         stride:      int = 25):
    """
    Returns:
        train_loader, val_loader  — from ALL UAV types mixed
        vtol_test_loader          — VTOL-only (matches custom model's test domain)
        dataset                   — GlobalUAVDataset (for metadata)
    """
    print("\n[data] Loading ALL UAV types for global model...")
    ds = GlobalUAVDataset(sitl_root, seq_len=seq_len, stride=stride)

    # 70/15/15 split — same fractions as custom model
    n_val  = max(1, int(0.15 * len(ds)))
    n_test = max(1, int(0.15 * len(ds)))
    n_tr   = len(ds) - n_val - n_test

    gen = torch.Generator().manual_seed(RANDOM_SEED)
    tr, va, te = random_split(ds, [n_tr, n_val, n_test], generator=gen)
    print(f"\n  Split → train:{n_tr}  val:{n_val}  test:{n_test}")

    tr_labels = [ds.y[i].item() for i in tr.indices]
    cc = np.bincount(tr_labels, minlength=3)
    sw = [1.0 / cc[l] for l in tr_labels]
    sampler = WeightedRandomSampler(
        sw, len(sw), replacement=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    pin = torch.cuda.is_available()
    pf  = {"prefetch_factor": 2} if num_workers > 0 else {}

    train_loader = DataLoader(
        tr, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0, **pf
    )
    val_loader = DataLoader(
        va, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0, **pf
    )

    # VTOL-only test set (same scaler as global model)
    print("\n[data] Loading VTOL-only test set...")
    vtol_test_ds = VTOLTestDataset(
        vtol_root=vtol_root,
        scaler=ds.scaler,
        all_cols=ds.feature_names,
        seq_len=seq_len,
        stride=stride,
    )
    vtol_test_loader = DataLoader(
        vtol_test_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0, **pf
    )

    return train_loader, val_loader, vtol_test_loader, ds
