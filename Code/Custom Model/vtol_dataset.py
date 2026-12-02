# vtol_dataset.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor

CLASS_MAP = {"Normal": 0, "GPS Spoofing": 1, "Ping DoS": 2}

SELECTED_SENSORS = [
    "sensor_combined",
    "ekf2_innovations",
    "ekf_gps_drift",
    "position_controller",
    "rate_ctrl_status",
    "estimator_status",
    "vehicle_air",
    "actuator_outputs",     # added: DoS disrupts actuator commands
    "ekf2_timestamps",      # added: timing anomalies under DoS
]


# ── Low-level helpers ────────────────────────────────────────────────────────

def _load_single_csv(csv_path: Path) -> pd.DataFrame | None:
    """Load one CSV, keep numeric columns only. Returns None on failure."""
    try:
        df = pd.read_csv(csv_path, index_col=0)
        df = df.select_dtypes(include=[np.number])
        if df.empty:
            return None
        return df
    except Exception:
        return None


def _merge_folder_to_dataframe(folder_path: Path) -> pd.DataFrame:
    """
    Load all matching sensor CSVs in a folder, merge on timestamp index.
    Returns a single DataFrame with all sensor columns.
    Does NOT window — windowing happens after global alignment.
    """
    csv_files = list(folder_path.glob("*.csv"))
    filtered = [
        f for f in csv_files
        if any(s in f.stem for s in SELECTED_SENSORS)
    ]

    if not filtered:
        # Fallback: load ALL csvs if none match sensor names
        filtered = csv_files

    with ThreadPoolExecutor(max_workers=8) as executor:
        dfs = list(executor.map(_load_single_csv, filtered))

    valid = [df for df in dfs if df is not None]
    if not valid:
        return pd.DataFrame()

    # Merge all sensor DataFrames on timestamp index (outer join)
    merged = valid[0]
    for i, df in enumerate(valid[1:]):
        merged = merged.join(df, how="outer", rsuffix=f"__s{i}")

    merged = merged.sort_index()
    merged = merged.interpolate(method="linear", limit_direction="both")
    merged = merged.fillna(0.0)
    merged = merged.replace([np.inf, -np.inf], 0.0)

    # Remove near-constant columns (variance < threshold)
    variance = merged.var()
    merged = merged.loc[:, variance > 1e-8]

    return merged


def _make_windows(data: np.ndarray, label: int,
                  seq_len: int, stride: int) -> list[tuple]:
    """Slice a 2-D array (timesteps, features) into (window, label) pairs."""
    windows = []
    for start in range(0, len(data) - seq_len + 1, stride):
        windows.append((data[start: start + seq_len], label))
    return windows


# ── Dataset class ────────────────────────────────────────────────────────────

class VTOLDataset(Dataset):
    """
    Two-pass loader that guarantees every window has identical shape.

    Pass 1 — discovery:
        Load each class folder into a merged DataFrame.
        Collect the UNION of all column names across all classes.

    Pass 2 — alignment + windowing:
        Reindex every DataFrame to the global column set (missing → 0).
        Apply sliding window segmentation.
        Stack all windows: shape is now (N, seq_len, n_features) — uniform.

    This eliminates the ValueError from mismatched sensor availability
    across GPS Spoofing / Normal / Ping DoS flight logs.
    """

    def __init__(self, root_dir: str, seq_len: int = 200,
                 stride: int = 25, fit_scaler: bool = True):
        root = Path(root_dir)

        # ── Pass 1: load merged DataFrames, discover all columns ─────────
        class_frames: dict[str, pd.DataFrame] = {}

        for class_name in CLASS_MAP:
            class_dir = root / class_name
            if not class_dir.exists():
                print(f"  [dataset] WARNING: folder not found → {class_dir}")
                continue
            df = _merge_folder_to_dataframe(class_dir)
            if df.empty:
                print(f"  [dataset] WARNING: no usable CSVs in {class_dir}")
                continue
            class_frames[class_name] = df
            print(f"  [dataset] {class_name:<15} "
                  f"rows={len(df):>6}  cols={df.shape[1]:>4}")

        if not class_frames:
            raise RuntimeError(
                "No data loaded from any class folder. "
                "Check DATA_ROOT path and folder names."
            )

        # Global column union — every class will be aligned to this
        all_columns = sorted(
            set().union(*[set(df.columns) for df in class_frames.values()])
        )
        print(f"\n  [dataset] Global feature set: {len(all_columns)} columns")

        # ── Pass 2: align, window, collect ───────────────────────────────
        all_windows: list[tuple] = []

        for class_name, df in class_frames.items():
            label = CLASS_MAP[class_name]

            # Reindex to global columns; missing columns filled with 0
            df_aligned = df.reindex(columns=all_columns, fill_value=0.0)
            data = df_aligned.values.astype(np.float32)

            windows = _make_windows(data, label, seq_len, stride)
            all_windows.extend(windows)
            print(f"  [dataset] {class_name:<15} → {len(windows):>5} windows "
                  f"(shape per window: {seq_len} × {len(all_columns)})")

        if not all_windows:
            raise RuntimeError(
                f"Zero windows created. "
                f"seq_len={seq_len} may be longer than your shortest flight log. "
                f"Try reducing seq_len."
            )

        # ── Stack: now guaranteed uniform shape (N, seq_len, n_features) ─
        X = np.stack([w[0] for w in all_windows])   # (N, T, F)
        y = np.array([w[1] for w in all_windows])   # (N,)

        N, T, F = X.shape
        print(f"\n  [dataset] Stacked array: {N} windows × {T} timesteps "
              f"× {F} features")

        # ── Normalize: fit StandardScaler on flattened train-equivalent ──
        X_flat = X.reshape(-1, F)
        self.scaler = StandardScaler()
        if fit_scaler:
            X_flat = self.scaler.fit_transform(X_flat).astype(np.float32)
        X = X_flat.reshape(N, T, F)

        # Conv1d expects (batch, channels, length) → transpose to (N, F, T)
        self.X = torch.from_numpy(X.transpose(0, 2, 1))
        self.y = torch.from_numpy(y).long()
        self.n_features = F
        self.feature_names = all_columns

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple:
        return self.X[idx], self.y[idx]

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for FocalLoss / WeightedRandomSampler."""
        counts = torch.bincount(self.y, minlength=3).float()
        weights = 1.0 / (counts + 1e-8)
        return weights / weights.sum()

    def summary(self):
        """Print class distribution."""
        print("\n  [dataset] Class distribution:")
        for name, idx in CLASS_MAP.items():
            n = (self.y == idx).sum().item()
            print(f"    {name:<15}: {n:>5} windows "
                  f"({n / len(self) * 100:.1f}%)")