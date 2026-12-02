# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm   # ← updated import


class CausalConv1d(nn.Module):
    """
    Causal convolution: ensures no future timestep leakage.
    Left-pads by (kernel_size - 1) * dilation to maintain sequence length.
    weight_norm replaced with parametrizations.weight_norm (PyTorch >= 2.0).
    """
    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(                          # ← no deprecation now
            nn.Conv1d(in_ch, out_ch, kernel_size,
                      dilation=dilation, padding=self.padding)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out[:, :, :-self.padding] if self.padding > 0 else out


class TCNBlock(nn.Module):
    """
    Residual TCN block:
      CausalConv → BN → ReLU → Dropout →
      CausalConv → BN → ReLU → Dropout → + residual
    Dilation doubles per block: receptive field grows exponentially.
    """
    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.conv1    = CausalConv1d(in_ch,  out_ch, kernel_size, dilation)
        self.conv2    = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.bn1      = nn.BatchNorm1d(out_ch)
        self.bn2      = nn.BatchNorm1d(out_ch)
        self.relu     = nn.ReLU()
        self.dropout  = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        out = self.dropout(self.relu(self.bn1(self.conv1(x))))
        out = self.dropout(self.relu(self.bn2(self.conv2(out))))
        return self.relu(out + res)


class TemporalAttention(nn.Module):
    """
    Lightweight dot-product self-attention over the time axis.
    Lets the model focus on VTOL state-transition moments.
    Complexity: O(T²·C/4) — acceptable for seq_len=200.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv1d(channels, channels // 4, 1)
        self.key   = nn.Conv1d(channels, channels // 4, 1)
        self.value = nn.Conv1d(channels, channels,      1)
        self.scale = (channels // 4) ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q = self.query(x)                                      # (B, C/4, T)
        K = self.key(x)
        V = self.value(x)
        attn = torch.bmm(Q.transpose(1, 2), K) * self.scale   # (B, T, T)
        attn = F.softmax(attn, dim=-1)
        out  = torch.bmm(attn, V.transpose(1, 2)).transpose(1, 2)  # (B, C, T)
        return out + x


class VTOLTCNClassifier(nn.Module):
    """
    Architecture summary:

      Input (B, F, T)
        └─ Input projection: Conv1d(F → 64)
            └─ TCN Block 1: dilation=1,  64  → 64
            └─ TCN Block 2: dilation=2,  64  → 128
            └─ TCN Block 3: dilation=4,  128 → 128
            └─ TCN Block 4: dilation=8,  128 → 256
            └─ TCN Block 5: dilation=16, 256 → 256
                └─ Temporal Attention
                    └─ GlobalAvgPool ┐
                       GlobalMaxPool ┘ → concat (512-d)
                          └─ FC: 512 → 256 → 128 → n_classes

    Receptive field (k=7, 5 blocks): 2*(7-1)*(1+2+4+8+16) = 372 timesteps
    Covers seq_len=200 with margin — full window context is captured.
    """
    def __init__(self, n_features: int, n_classes: int = 3,
                 kernel_size: int = 7,
                 n_channels: list | None = None,
                 dropout: float = 0.25):
        super().__init__()

        if n_channels is None:
            n_channels = [64, 128, 128, 256, 256]

        self.input_proj = nn.Sequential(
            nn.Conv1d(n_features, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        layers, in_ch = [], 64
        for i, out_ch in enumerate(n_channels):
            layers.append(TCNBlock(in_ch, out_ch, kernel_size,
                                   dilation=2 ** i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)

        self.attention = TemporalAttention(n_channels[-1])

        fc_in = n_channels[-1] * 2   # global avg + global max concatenated
        self.classifier = nn.Sequential(
            nn.Linear(fc_in, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x   = self.input_proj(x)
        x   = self.tcn(x)
        x   = self.attention(x)
        avg = x.mean(dim=-1)
        mx  = x.max(dim=-1).values
        x   = torch.cat([avg, mx], dim=-1)
        return self.classifier(x)

    def receptive_field(self) -> int:
        return 2 * 6 * (2 ** len(list(self.tcn.children())) - 1)