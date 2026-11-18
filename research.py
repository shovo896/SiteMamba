# %% [markdown]
# # SiteMamba: Quality-Aware Multi-Site Mamba-3
#
# This notebook implements a reproducible, subject-independent heart-rate regression pipeline for
# the Multi-site PPG dataset. It uses the official `mamba_ssm.Mamba3` block, explicit motion-aware
# site weights, missing-site augmentation, uncertainty prediction, participant-level evaluation,
# dynamic quality analysis, and matched ablations.
#
# **Execution modes**
#
# - `pilot` (default): a bounded GPU verification run. Its metrics are engineering evidence only.
# - `publication`: all 20 participants, uncapped windows, and outer LOSO evaluation. These are the
#   results suitable for a manuscript after all folds and random seeds complete.
#
# The dataset is CC BY-NC 4.0 and is not validated for clinical decision support.

# %%
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
os.environ.setdefault("CC", "/usr/bin/gcc")
os.environ.setdefault("CXX", "/usr/bin/g++")
if "/usr/local/cuda-12.8/bin" not in os.environ.get("PATH", ""):
    os.environ["PATH"] = "/usr/local/cuda-12.8/bin:" + os.environ.get("PATH", "")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from mamba_ssm import Mamba2, Mamba3
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset

sns.set_theme(style="whitegrid", context="notebook")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class Config:
    mode: str = os.getenv("SITEMAMBA_RUN_MODE", "pilot")
    seed: int = 42
    dataset_root: Path = Path("/home/ec2-user/data/Multisite-PPG/ppg_windowed_data")
    cache_root: Path = Path("/home/ec2-user/SiteMamba/cache")
    output_root: Path = Path("/home/ec2-user/SiteMamba/outputs")
    sites: tuple[str, ...] = ("Earring", "Ring", "Watch", "Necklace")
    channels: tuple[str, ...] = ("ppg_green", "accel_x", "accel_y", "accel_z")
    source_fs: int = 100
    model_fs: int = 25
    sequence_length: int = 53
    d_site: int = 48
    d_model: int = 128
    d_state: int = 64
    n_layers: int = 2
    batch_size: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-3
    epochs: int = 5
    ablation_epochs: int = 3
    site_dropout: float = 0.25
    tolerance_ms: float = 500.0
    max_gap_ms: float = 1500.0
    train_step: int = 8
    eval_step: int = 4
    max_windows_per_subject: int | None = 4096
    max_train_sequences_per_subject: int | None = 256
    max_eval_sequences_per_subject: int | None = 192
    num_workers: int = 0

    @property
    def is_publication(self) -> bool:
        return self.mode.lower() == "publication"


cfg = Config()
if cfg.is_publication:
    cfg = replace(
        cfg,
        epochs=15,
        ablation_epochs=15,
        max_windows_per_subject=None,
        max_train_sequences_per_subject=None,
        max_eval_sequences_per_subject=None,
        train_step=4,
        eval_step=1,
    )

seed_everything(cfg.seed)
cfg.cache_root.mkdir(parents=True, exist_ok=True)
cfg.output_root.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert DEVICE.type == "cuda", "This notebook is intended to run on a CUDA GPU."
print(json.dumps({**asdict(cfg), "dataset_root": str(cfg.dataset_root), "cache_root": str(cfg.cache_root),
                  "output_root": str(cfg.output_root)}, default=str, indent=2))
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "gpu:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## 1. Download only the journal-relevant windowed subset
#
# The full release also contains raw recordings. SiteMamba uses the authors' ECG-aligned 8-second
# windows, so this downloads only `ppg_windowed_data/*` (20 participants, four sites, about 5.38 GB).

# %%
if len(list(cfg.dataset_root.glob("P*/*.npz"))) < 80:
    snapshot_download(
        repo_id="snowballlab/Multisite-PPG",
        repo_type="dataset",
        local_dir=str(cfg.dataset_root.parent),
        allow_patterns="ppg_windowed_data/*",
    )

participants = sorted(
    [p.name for p in cfg.dataset_root.glob("P*") if p.is_dir()],
    key=lambda x: int(x[1:]),
)
files = sorted(cfg.dataset_root.glob("P*/*.npz"))
assert len(participants) == 20 and len(files) == 80, (len(participants), len(files))
with np.load(files[0], allow_pickle=False) as example:
    schema = {k: (example[k].shape, str(example[k].dtype)) for k in example.files}
print("participants:", participants)
print("files:", len(files))
display(pd.DataFrame(schema, index=["shape", "dtype"]).T)

# %% [markdown]
# ## 2. Tolerance-based alignment and memory-mapped cache
#
# The four devices are not timestamp-identical. We reproduce the released baseline's rule: choose
# the site with the fewest windows and accept the nearest window from every site within 500 ms.
# `searchsorted` gives the same nearest-neighbour decision without the baseline script's quadratic
# scan. Each signal is downsampled to 25 Hz and standardized **within its own input window**, which
# uses no held-out participant statistics. Raw accelerometer variability is retained as the motion
# score used by the quality gate.

# %%
def site_file(pid: str, site: str) -> Path:
    return cfg.dataset_root / pid / f"alignment_windows_{pid}_{site}.npz"


def nearest_indices(reference: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices and absolute timestamp errors for nearest target values."""
    pos = np.searchsorted(target, reference)
    right = np.clip(pos, 0, len(target) - 1)
    left = np.clip(pos - 1, 0, len(target) - 1)
    use_right = np.abs(target[right] - reference) < np.abs(target[left] - reference)
    idx = np.where(use_right, right, left)
    return idx, np.abs(target[idx] - reference)


def longest_contiguous_slice(t0: np.ndarray, limit: int | None) -> slice:
    if limit is None or len(t0) <= limit:
        return slice(0, len(t0))
    cuts = np.r_[0, np.flatnonzero(np.diff(t0) > cfg.max_gap_ms) + 1, len(t0)]
    spans = [(int(cuts[i]), int(cuts[i + 1])) for i in range(len(cuts) - 1)]
    start, end = max(spans, key=lambda ab: ab[1] - ab[0])
    if end - start <= limit:
        return slice(start, end)
    midpoint = (start + end) // 2
    start = max(start, midpoint - limit // 2)
    return slice(start, start + limit)


def normalize_window(a: np.ndarray) -> np.ndarray:
    mean = np.nanmean(a, axis=1, keepdims=True)
    std = np.nanstd(a, axis=1, keepdims=True)
    return np.nan_to_num((a - mean) / np.maximum(std, 1e-6), nan=0.0, posinf=0.0, neginf=0.0)


def cache_dir(pid: str) -> Path:
    tag = "full" if cfg.max_windows_per_subject is None else f"pilot_{cfg.max_windows_per_subject}"
    return cfg.cache_root / tag / pid


def prepare_subject(pid: str, force: bool = False) -> dict:
    out = cache_dir(pid)
    meta_path = out / "meta.json"
    expected = [out / n for n in ("x.npy", "hr.npy", "motion.npy", "t0.npy")]
    if not force and meta_path.exists() and all(p.exists() for p in expected):
        return json.loads(meta_path.read_text())

    out.mkdir(parents=True, exist_ok=True)
    timestamps: dict[str, np.ndarray] = {}
    for site in cfg.sites:
        with np.load(site_file(pid, site), allow_pickle=False) as z:
            timestamps[site] = z["t0_ms"].astype(np.float64)

    base_site = min(cfg.sites, key=lambda s: len(timestamps[s]))
    reference = timestamps[base_site]
    matched: dict[str, np.ndarray] = {}
    valid = np.ones(len(reference), dtype=bool)
    for site in cfg.sites:
        idx, error = nearest_indices(reference, timestamps[site])
        matched[site] = idx
        valid &= error <= cfg.tolerance_ms
    for site in cfg.sites:
        matched[site] = matched[site][valid]
    aligned_t0 = reference[valid]

    keep = longest_contiguous_slice(aligned_t0, cfg.max_windows_per_subject)
    aligned_t0 = aligned_t0[keep]
    for site in cfg.sites:
        matched[site] = matched[site][keep]

    with np.load(site_file(pid, base_site), allow_pickle=False) as z:
        hr = z["hr_gt"][matched[base_site]].astype(np.float32)
    finite = np.isfinite(hr) & (hr >= 30.0) & (hr <= 240.0)
    hr, aligned_t0 = hr[finite], aligned_t0[finite]
    for site in cfg.sites:
        matched[site] = matched[site][finite]

    n = len(hr)
    length = int(round(8 * cfg.model_fs))
    x = np.lib.format.open_memmap(
        out / "x.npy", mode="w+", dtype=np.float16,
        shape=(n, len(cfg.sites), len(cfg.channels), length),
    )
    motion = np.zeros((n, len(cfg.sites)), dtype=np.float32)

    factor = cfg.source_fs // cfg.model_fs
    for site_i, site in enumerate(cfg.sites):
        idx = matched[site]
        motion_power = np.zeros(n, dtype=np.float32)
        with np.load(site_file(pid, site), allow_pickle=False) as z:
            for channel_i, channel in enumerate(cfg.channels):
                raw = z[channel][idx, ::factor].astype(np.float32)
                if raw.shape[1] != length:
                    raise ValueError(f"Unexpected length for {pid}/{site}/{channel}: {raw.shape}")
                if channel.startswith("accel_"):
                    centered = raw - np.nanmean(raw, axis=1, keepdims=True)
                    motion_power += np.nanmean(centered * centered, axis=1)
                x[:, site_i, channel_i, :] = normalize_window(raw).astype(np.float16)
                del raw
                gc.collect()
        motion[:, site_i] = np.sqrt(np.maximum(motion_power, 0.0))

    x.flush()
    np.save(out / "hr.npy", hr)
    np.save(out / "motion.npy", motion)
    np.save(out / "t0.npy", aligned_t0.astype(np.float64))
    meta = {
        "participant": pid,
        "base_site": base_site,
        "n_windows": n,
        "aligned_before_cap": int(valid.sum()),
        "sites": list(cfg.sites),
        "channels": list(cfg.channels),
        "model_fs": cfg.model_fs,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    del x
    gc.collect()
    return meta


pilot_subjects = ["P1", "P2", "P7", "P8"]
subjects_to_prepare = participants if cfg.is_publication else pilot_subjects
cache_summary = pd.DataFrame([prepare_subject(pid) for pid in subjects_to_prepare])
display(cache_summary)

# %% [markdown]
# ## 3. Causal 60-second sequence dataset
#
# A sample contains 53 consecutive, overlapping 8-second windows (approximately 60 seconds of
# effective context). Sequences never cross a recording gap. Pilot caps affect only engineering
# verification; publication mode removes them.

# %%
class MultiSiteSequenceDataset(Dataset):
    def __init__(
        self,
        subjects: Iterable[str],
        sequence_length: int,
        step: int,
        max_sequences_per_subject: int | None,
    ) -> None:
        self.subjects = list(subjects)
        self.sequence_length = sequence_length
        self.arrays: dict[str, dict[str, np.ndarray]] = {}
        self.index: list[tuple[str, int]] = []
        for pid in self.subjects:
            root = cache_dir(pid)
            arrays = {
                "x": np.load(root / "x.npy", mmap_mode="r"),
                "hr": np.load(root / "hr.npy", mmap_mode="r"),
                "motion": np.load(root / "motion.npy", mmap_mode="r"),
                "t0": np.load(root / "t0.npy", mmap_mode="r"),
            }
            self.arrays[pid] = arrays
            t0 = arrays["t0"]
            cuts = np.r_[0, np.flatnonzero(np.diff(t0) > cfg.max_gap_ms) + 1, len(t0)]
            starts: list[int] = []
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                starts.extend(range(int(lo), int(hi) - sequence_length + 1, step))
            if max_sequences_per_subject is not None and len(starts) > max_sequences_per_subject:
                take = np.linspace(0, len(starts) - 1, max_sequences_per_subject).round().astype(int)
                starts = [starts[i] for i in np.unique(take)]
            self.index.extend((pid, start) for start in starts)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict:
        pid, start = self.index[item]
        stop = start + self.sequence_length
        a = self.arrays[pid]
        return {
            "x": torch.from_numpy(np.asarray(a["x"][start:stop], dtype=np.float32)),
            "hr": torch.from_numpy(np.asarray(a["hr"][start:stop], dtype=np.float32)),
            "motion": torch.from_numpy(np.asarray(a["motion"][start:stop], dtype=np.float32)),
            "subject": pid,
            "t0": torch.from_numpy(np.asarray(a["t0"][start:stop], dtype=np.float64)),
        }


def make_loaders(train_subjects: list[str], val_subject: str, test_subject: str):
    train_ds = MultiSiteSequenceDataset(
        train_subjects, cfg.sequence_length, cfg.train_step, cfg.max_train_sequences_per_subject
    )
    val_ds = MultiSiteSequenceDataset(
        [val_subject], cfg.sequence_length, cfg.eval_step, cfg.max_eval_sequences_per_subject
    )
    test_ds = MultiSiteSequenceDataset(
        [test_subject], cfg.sequence_length, cfg.eval_step, cfg.max_eval_sequences_per_subject
    )
    kwargs = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, **kwargs),
        DataLoader(val_ds, shuffle=False, **kwargs),
        DataLoader(test_ds, shuffle=False, **kwargs),
    )


if cfg.is_publication:
    test_subject, val_subject = "P1", "P2"
    train_subjects = [p for p in participants if p not in {test_subject, val_subject}]
else:
    train_subjects, val_subject, test_subject = ["P1", "P2"], "P8", "P7"

train_loader, val_loader, test_loader = make_loaders(train_subjects, val_subject, test_subject)
print("train/val/test subjects:", train_subjects, val_subject, test_subject)
print("train/val/test sequences:", len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
assert len(train_loader.dataset) and len(val_loader.dataset) and len(test_loader.dataset)


def training_hr_statistics(subjects: Iterable[str]) -> tuple[float, float]:
    values = [np.asarray(np.load(cache_dir(pid) / "hr.npy", mmap_mode="r"), dtype=np.float32) for pid in subjects]
    joined = np.concatenate(values)
    return float(np.mean(joined)), float(max(np.std(joined), 1.0))


train_hr_mean, train_hr_std = training_hr_statistics(train_subjects)
print("training-only HR mean/std:", train_hr_mean, train_hr_std)

# %% [markdown]
# ## 4. Quality-aware MIMO Mamba-3
#
# Each site passes through the same local Conv1D encoder. The quality gate combines learned pulse
# morphology, measured motion power, PPG variability, and spectral concentration. A masked softmax
# gives dynamic relative weights. The weighted site representations remain distinct and are
# concatenated before the official Mamba-3 block with `is_mimo=True`.

# %%
class LocalSignalEncoder(nn.Module):
    def __init__(self, in_channels: int, d_site: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 48, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv1d(48, d_site, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, d_site),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SiteMamba(nn.Module):
    def __init__(
        self,
        use_gate: bool = True,
        use_accel: bool = True,
        is_mimo: bool = True,
        site_dropout: float = 0.25,
        target_mean: float = 75.0,
        target_std: float = 20.0,
    ) -> None:
        super().__init__()
        self.use_gate = use_gate
        self.use_accel = use_accel
        self.is_mimo = is_mimo
        self.site_dropout = site_dropout
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_std", torch.tensor(float(max(target_std, 1.0))))
        self.local_encoder = LocalSignalEncoder(len(cfg.channels), cfg.d_site)
        self.site_embedding = nn.Parameter(torch.randn(len(cfg.sites), cfg.d_site) * 0.02)
        self.quality_head = nn.Sequential(
            nn.Linear(cfg.d_site + 3, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.input_projection = nn.Linear(len(cfg.sites) * cfg.d_site, cfg.d_model)
        self.norms = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(cfg.n_layers)])
        # A10G has a lower shared-memory ceiling than datacenter H100 GPUs. A tile of 8 keeps the
        # genuine MIMO backward kernel below that ceiling. The causal length is padded internally.
        chunk_size = 8 if is_mimo else 64
        self.chunk_size = chunk_size
        self.blocks = nn.ModuleList([
            Mamba3(
                d_model=cfg.d_model,
                d_state=cfg.d_state,
                headdim=32,
                is_mimo=is_mimo,
                mimo_rank=4,
                chunk_size=chunk_size,
                is_outproj_norm=False,
            )
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.hr_head = nn.Sequential(nn.Linear(cfg.d_model, 64), nn.SiLU(), nn.Linear(64, 1))
        self.logvar_head = nn.Sequential(nn.Linear(cfg.d_model, 32), nn.SiLU(), nn.Linear(32, 1))

    def _spectral_concentration(self, ppg: torch.Tensor) -> torch.Tensor:
        power = torch.fft.rfft(ppg.float(), dim=-1).abs().square()
        freqs = torch.fft.rfftfreq(ppg.shape[-1], d=1.0 / cfg.model_fs).to(ppg.device)
        band = (freqs >= 0.7) & (freqs <= 3.5)
        band_power = power[..., band]
        return band_power.amax(dim=-1) / band_power.sum(dim=-1).clamp_min(1e-6)

    def forward(
        self,
        x: torch.Tensor,
        motion: torch.Tensor,
        availability_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, length, sites, channels, samples = x.shape
        if not self.use_accel:
            x = x.clone()
            x[..., 1:, :] = 0.0
            motion = torch.zeros_like(motion)
        if availability_mask is None:
            availability_mask = torch.ones((batch, length, sites), dtype=torch.bool, device=x.device)
        else:
            availability_mask = availability_mask.bool()

        if self.training and self.site_dropout > 0:
            keep = torch.rand((batch, sites), device=x.device) >= self.site_dropout
            all_missing = ~keep.any(dim=1)
            keep[all_missing, 0] = True
            availability_mask = availability_mask & keep[:, None, :]

        flat = x.reshape(batch * length * sites, channels, samples)
        z = self.local_encoder(flat).reshape(batch, length, sites, cfg.d_site)
        z = z + self.site_embedding[None, None, :, :]

        ppg = x[..., 0, :]
        ppg_std = ppg.float().std(dim=-1)
        spectral = self._spectral_concentration(ppg)
        quality_features = torch.cat(
            [z, torch.log1p(motion).unsqueeze(-1), ppg_std.unsqueeze(-1), spectral.unsqueeze(-1)],
            dim=-1,
        )
        quality_logits = self.quality_head(quality_features).squeeze(-1)
        quality_logits = quality_logits.masked_fill(~availability_mask, torch.finfo(quality_logits.dtype).min)
        if self.use_gate:
            weights = torch.softmax(quality_logits, dim=-1)
        else:
            weights = availability_mask.float()
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)

        grouped = (z * weights.unsqueeze(-1)).reshape(batch, length, sites * cfg.d_site)
        h = self.input_projection(grouped)
        pad_length = (-length) % self.chunk_size
        if pad_length:
            h = F.pad(h, (0, 0, 0, pad_length))
        for norm, block in zip(self.norms, self.blocks):
            h = h + block(norm(h))
        h = h[:, :length]
        h = self.final_norm(h)
        # Training-participant statistics make optimization well-conditioned without test leakage.
        hr = self.target_mean + self.target_std * self.hr_head(h).squeeze(-1)
        logvar = self.logvar_head(h).squeeze(-1).clamp(-6.0, 6.0)
        return {"hr": hr, "logvar": logvar, "weights": weights, "quality_logits": quality_logits}


class BaselineSequenceModel(nn.Module):
    """Matched multi-site baselines with the same local encoder, data split, and HR head."""
    def __init__(self, backbone: str, target_mean: float, target_std: float) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.local_encoder = LocalSignalEncoder(len(cfg.channels), cfg.d_site)
        self.site_embedding = nn.Parameter(torch.randn(len(cfg.sites), cfg.d_site) * 0.02)
        self.input_projection = nn.Linear(len(cfg.sites) * cfg.d_site, cfg.d_model)
        if self.backbone_name == "cnn":
            self.backbone = nn.Sequential(
                nn.Conv1d(cfg.d_model, cfg.d_model, 5, padding=2), nn.GELU(),
                nn.Conv1d(cfg.d_model, cfg.d_model, 5, padding=2), nn.GELU(),
            )
        elif self.backbone_name == "lstm":
            self.backbone = nn.LSTM(cfg.d_model, cfg.d_model // 2, num_layers=2,
                                    batch_first=True, bidirectional=True)
        elif self.backbone_name == "transformer":
            layer = nn.TransformerEncoderLayer(cfg.d_model, nhead=4, dim_feedforward=4 * cfg.d_model,
                                               dropout=0.1, batch_first=True, norm_first=True)
            self.backbone = nn.TransformerEncoder(layer, num_layers=2)
        elif self.backbone_name == "mamba2":
            self.backbone = nn.ModuleList([
                Mamba2(d_model=cfg.d_model, d_state=cfg.d_state, d_conv=4, expand=2)
                for _ in range(cfg.n_layers)
            ])
        else:
            raise ValueError(f"Unknown baseline backbone: {backbone}")
        self.norm = nn.LayerNorm(cfg.d_model)
        self.hr_head = nn.Sequential(nn.Linear(cfg.d_model, 64), nn.SiLU(), nn.Linear(64, 1))
        self.logvar_head = nn.Sequential(nn.Linear(cfg.d_model, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_std", torch.tensor(float(max(target_std, 1.0))))

    def forward(self, x: torch.Tensor, motion: torch.Tensor, availability_mask=None) -> dict[str, torch.Tensor]:
        batch, length, sites, channels, samples = x.shape
        flat = x.reshape(batch * length * sites, channels, samples)
        z = self.local_encoder(flat).reshape(batch, length, sites, cfg.d_site)
        z = z + self.site_embedding[None, None, :, :]
        if availability_mask is None:
            availability_mask = torch.ones((batch, length, sites), dtype=torch.bool, device=x.device)
        weights = availability_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h = self.input_projection((z * weights.unsqueeze(-1)).reshape(batch, length, sites * cfg.d_site))
        if self.backbone_name == "cnn":
            h = self.backbone(h.transpose(1, 2)).transpose(1, 2)
        elif self.backbone_name == "lstm":
            h, _ = self.backbone(h)
        elif self.backbone_name == "transformer":
            h = self.backbone(h)
        else:
            for block in self.backbone:
                h = h + block(h)
        h = self.norm(h)
        hr = self.target_mean + self.target_std * self.hr_head(h).squeeze(-1)
        logvar = self.logvar_head(h).squeeze(-1).clamp(-6.0, 6.0)
        quality = torch.log(weights.clamp_min(1e-8))
        return {"hr": hr, "logvar": logvar, "weights": weights, "quality_logits": quality}


batch = next(iter(train_loader))
sanity_model = SiteMamba(target_mean=train_hr_mean, target_std=train_hr_std).to(DEVICE)
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    sanity_out = sanity_model(batch["x"].to(DEVICE), batch["motion"].to(DEVICE))
print({k: tuple(v.shape) for k, v in sanity_out.items()})
print("parameters:", sum(p.numel() for p in sanity_model.parameters()))
del sanity_model, sanity_out, batch
torch.cuda.empty_cache()

# %% [markdown]
# ## 5. Training, uncertainty, and participant-level metrics

# %%
def objective(output: dict[str, torch.Tensor], target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    error = output["hr"] - target
    hr_loss = F.huber_loss(output["hr"], target, delta=5.0)
    nll = 0.5 * (torch.exp(-output["logvar"]) * error.square() + output["logvar"]).mean()
    temporal = F.smooth_l1_loss(
        output["hr"][:, 1:] - output["hr"][:, :-1],
        target[:, 1:] - target[:, :-1],
    )
    total = hr_loss + 0.05 * nll + 0.10 * temporal
    return total, {"hr": float(hr_loss.detach()), "nll": float(nll.detach()), "temporal": float(temporal.detach())}


def regression_metrics(frame: pd.DataFrame) -> dict[str, float]:
    y, pred = frame["hr_true"].to_numpy(), frame["hr_pred"].to_numpy()
    correlation = pearsonr(y, pred).statistic if np.std(y) > 0 and np.std(pred) > 0 else np.nan
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": math.sqrt(mean_squared_error(y, pred)),
        "Pearson_r": correlation,
        "bias": float(np.mean(pred - y)),
        "N": len(frame),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    removed_site: int | None = None,
    corrupt_site: int | None = None,
) -> pd.DataFrame:
    model.eval()
    frames = []
    for batch in loader:
        x = batch["x"].to(DEVICE, non_blocking=True)
        motion = batch["motion"].to(DEVICE, non_blocking=True)
        mask = torch.ones(x.shape[:3], device=DEVICE, dtype=torch.bool)
        if removed_site is not None:
            mask[..., removed_site] = False
        if corrupt_site is not None:
            x = x.clone()
            x[..., corrupt_site, 0, :] += 2.5 * torch.randn_like(x[..., corrupt_site, 0, :])
            motion = motion.clone()
            motion[..., corrupt_site] += motion.std().clamp_min(1e-3) * 3.0
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, motion, mask)
        last = -1
        data = {
            "subject": list(batch["subject"]),
            "t0_ms": batch["t0"][:, last].numpy(),
            "hr_true": batch["hr"][:, last].numpy(),
            "hr_pred": out["hr"][:, last].float().cpu().numpy(),
            "uncertainty": torch.exp(0.5 * out["logvar"][:, last]).float().cpu().numpy(),
            "motion_mean": motion[:, last].mean(dim=-1).float().cpu().numpy(),
        }
        weights = out["weights"][:, last].float().cpu().numpy()
        motion_last = motion[:, last].float().cpu().numpy()
        for site_i, site in enumerate(cfg.sites):
            data[f"weight_{site}"] = weights[:, site_i]
            data[f"motion_{site}"] = motion_last[:, site_i]
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def fit_model(
    name: str,
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    epochs: int,
    seed: int | None = None,
) -> tuple[nn.Module, pd.DataFrame]:
    seed_everything(cfg.seed if seed is None else seed)
    model = model.to(DEVICE)
    if epochs <= 0:
        return model, pd.DataFrame()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history = []
    best_mae = float("inf")
    best_path = cfg.output_root / f"{name}_best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        running = []
        started = time.time()
        for batch in train_dl:
            x = batch["x"].to(DEVICE, non_blocking=True)
            hr = batch["hr"].to(DEVICE, non_blocking=True)
            motion = batch["motion"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x, motion)
                loss, parts = objective(out, hr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running.append(float(loss.detach()))
        val_frame = evaluate_model(model, val_dl)
        val_metrics = regression_metrics(val_frame)
        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": float(np.mean(running)),
            "val_MAE": val_metrics["MAE"],
            "seconds": time.time() - started,
        }
        history.append(row)
        print(row)
        if row["val_MAE"] < best_mae:
            best_mae = row["val_MAE"]
            torch.save(model.state_dict(), best_path)
    state_dict = torch.load(best_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    return model, pd.DataFrame(history)

# %% [markdown]
# ## 6. Verified pilot training on AWS GPU
#
# The pilot uses complete participant separation (`P1,P2` train; `P8` validation; `P7` test).
# It validates execution but is not a publishable estimate. Publication mode uses the LOSO runner
# defined later.

# %%
full_model, full_history = fit_model(
    "full_mimo_gate_accel",
    SiteMamba(use_gate=True, use_accel=True, is_mimo=True, site_dropout=cfg.site_dropout,
              target_mean=train_hr_mean, target_std=train_hr_std),
    train_loader,
    val_loader,
    0 if cfg.is_publication else cfg.epochs,
)
full_test = evaluate_model(full_model, test_loader)
full_metrics = regression_metrics(full_test)
print("held-out pilot metrics:", full_metrics)
full_history.to_csv(cfg.output_root / "full_training_history.csv", index=False)
full_test.to_csv(cfg.output_root / "pilot_test_predictions.csv", index=False)

# %% [markdown]
# ## 7. Dynamic quality and motion analysis

# %%
dynamic_rows = []
for site in cfg.sites:
    rho = spearmanr(full_test[f"weight_{site}"], full_test[f"motion_{site}"], nan_policy="omit").statistic
    dynamic_rows.append({"site": site, "weight_motion_spearman": rho,
                         "mean_weight": full_test[f"weight_{site}"].mean()})
dynamic_table = pd.DataFrame(dynamic_rows)
display(dynamic_table)
dynamic_table.to_csv(cfg.output_root / "dynamic_weight_motion.csv", index=False)

analysis = full_test.copy()
analysis["absolute_error"] = (analysis.hr_pred - analysis.hr_true).abs()
analysis["motion_bin"] = pd.qcut(analysis.motion_mean, q=4, labels=["Q1-low", "Q2", "Q3", "Q4-high"], duplicates="drop")
motion_table = analysis.groupby("motion_bin", observed=True).agg(
    MAE=("absolute_error", "mean"), count=("absolute_error", "size")
).reset_index()
display(motion_table)
motion_table.to_csv(cfg.output_root / "motion_bin_metrics.csv", index=False)

plot_n = min(160, len(analysis))
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for site in cfg.sites:
    axes[0].plot(analysis.index[:plot_n], analysis[f"weight_{site}"].iloc[:plot_n], label=site)
    axes[1].plot(analysis.index[:plot_n], analysis[f"motion_{site}"].iloc[:plot_n], label=site, alpha=0.8)
axes[0].set_ylabel("Dynamic site weight")
axes[1].set_ylabel("Motion RMS")
axes[1].set_xlabel("Held-out causal sequence")
axes[0].legend(ncol=4)
fig.suptitle("SiteMamba dynamic weighting versus motion (held-out participant)")
fig.tight_layout()
fig.savefig(cfg.output_root / "dynamic_weights_motion.png", dpi=180, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Missing-site and deliberate-corruption robustness

# %%
robustness_rows = [{"condition": "all_sites", **full_metrics}]
for site_i, site in enumerate(cfg.sites):
    frame = evaluate_model(full_model, test_loader, removed_site=site_i)
    robustness_rows.append({"condition": f"remove_{site}", **regression_metrics(frame)})

corrupted = evaluate_model(full_model, test_loader, corrupt_site=0)
robustness_rows.append({"condition": "corrupt_Earring", **regression_metrics(corrupted)})
robustness = pd.DataFrame(robustness_rows)
display(robustness)
robustness.to_csv(cfg.output_root / "missing_site_robustness.csv", index=False)

weight_shift = pd.DataFrame({
    "site": cfg.sites,
    "clean_mean_weight": [full_test[f"weight_{s}"].mean() for s in cfg.sites],
    "earring_corrupt_mean_weight": [corrupted[f"weight_{s}"].mean() for s in cfg.sites],
})
display(weight_shift)
weight_shift.to_csv(cfg.output_root / "corruption_weight_shift.csv", index=False)

# %% [markdown]
# ## 9. Matched ablation study
#
# Each variant is trained from scratch with the same participants, sampling, optimizer, seed, and
# epoch budget. The pilot ranking is diagnostic only; publication mode must repeat across LOSO
# participants and seeds.

# %%
ablation_specs = {
    "no_quality_gate": dict(use_gate=False, use_accel=True, is_mimo=True, site_dropout=cfg.site_dropout),
    "no_accelerometer": dict(use_gate=True, use_accel=False, is_mimo=True, site_dropout=cfg.site_dropout),
    "siso_mamba3": dict(use_gate=True, use_accel=True, is_mimo=False, site_dropout=cfg.site_dropout),
    "no_site_dropout": dict(use_gate=True, use_accel=True, is_mimo=True, site_dropout=0.0),
}

ablation_rows = [{"model": "full_mimo_gate_accel", **full_metrics}]
for name, kwargs in ablation_specs.items():
    print("\nABLATION:", name, kwargs)
    model, history = fit_model(
        name,
        SiteMamba(**kwargs, target_mean=train_hr_mean, target_std=train_hr_std),
        train_loader,
        val_loader,
        0 if cfg.is_publication else cfg.ablation_epochs,
    )
    frame = evaluate_model(model, test_loader)
    ablation_rows.append({"model": name, **regression_metrics(frame)})
    history.to_csv(cfg.output_root / f"{name}_history.csv", index=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()

ablation_results = pd.DataFrame(ablation_rows).sort_values("MAE")
display(ablation_results)
ablation_results.to_csv(cfg.output_root / "ablation_results.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=ablation_results, x="MAE", y="model", ax=ax, color="#3977b7")
ax.set_title("Matched SiteMamba ablations (pilot; not manuscript results)")
fig.tight_layout()
fig.savefig(cfg.output_root / "ablation_mae.png", dpi=180, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Publication LOSO runner
#
# Set `SITEMAMBA_RUN_MODE=publication` before executing the notebook. This function holds out one
# participant for testing and a different complete participant for validation. No adjacent windows
# leak across participants. Run all folds with fixed hyperparameters, then repeat with additional
# seeds for confidence intervals.

# %%
def run_publication_loso(
    variants: dict[str, dict] | None = None,
    test_participants: list[str] | None = None,
    seeds: tuple[int, ...] = (11, 22, 33),
) -> pd.DataFrame:
    if not cfg.is_publication:
        raise RuntimeError("Set SITEMAMBA_RUN_MODE=publication before running the full LOSO study.")
    variants = variants or {
        "cnn": {"kind": "baseline", "backbone": "cnn"},
        "lstm": {"kind": "baseline", "backbone": "lstm"},
        "transformer": {"kind": "baseline", "backbone": "transformer"},
        "mamba2": {"kind": "baseline", "backbone": "mamba2"},
        "sitemamba_mamba3": {"kind": "proposed", "use_gate": True, "use_accel": True,
                              "is_mimo": True, "site_dropout": cfg.site_dropout},
    }
    test_participants = test_participants or participants
    checkpoint_path = cfg.output_root / "loso_results_checkpoint.csv"
    if checkpoint_path.exists():
        checkpoint_df = pd.read_csv(checkpoint_path)
        rows = checkpoint_df.to_dict("records")
    else:
        rows = []
    completed = {
        (str(row["test_subject"]), str(row["model"]), int(row["seed"]))
        for row in rows
    }
    for fold_i, test_pid in enumerate(test_participants):
        val_pid = participants[(participants.index(test_pid) + 1) % len(participants)]
        train_pids = [p for p in participants if p not in {test_pid, val_pid}]
        fold_train, fold_val, fold_test = make_loaders(train_pids, val_pid, test_pid)
        fold_hr_mean, fold_hr_std = training_hr_statistics(train_pids)
        for name, kwargs in variants.items():
            model_seeds = seeds if kwargs.get("kind") == "proposed" else (seeds[0],)
            for seed in model_seeds:
                if (str(test_pid), name, int(seed)) in completed:
                    print(f"[resume] skipping completed {test_pid} {name} seed={seed}")
                    continue
                seed_everything(seed)
                fold_name = f"loso_{test_pid}_{name}_seed{seed}"
                if kwargs.get("kind") == "baseline":
                    model = BaselineSequenceModel(kwargs["backbone"], fold_hr_mean, fold_hr_std)
                else:
                    model = SiteMamba(
                        use_gate=kwargs["use_gate"], use_accel=kwargs["use_accel"],
                        is_mimo=kwargs["is_mimo"], site_dropout=kwargs["site_dropout"],
                        target_mean=fold_hr_mean, target_std=fold_hr_std,
                    )
                model, history = fit_model(fold_name, model, fold_train, fold_val, cfg.epochs, seed=seed)
                predictions = evaluate_model(model, fold_test)
                predictions.to_csv(cfg.output_root / f"{fold_name}_predictions.csv", index=False)
                rows.append({
                    "fold": fold_i, "seed": seed, "test_subject": test_pid, "val_subject": val_pid,
                    "model": name, **regression_metrics(predictions),
                })
                completed.add((str(test_pid), name, int(seed)))
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
                del model
                gc.collect()
                torch.cuda.empty_cache()
    result = pd.DataFrame(rows)
    result.to_csv(cfg.output_root / "loso_results_complete.csv", index=False)
    summarize_publication_results(result)
    return result


def summarize_publication_results(result: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Participant-level 95% bootstrap CI and paired tests against SiteMamba."""
    rng = np.random.default_rng(2026)
    summary_rows = []
    for model, group in result.groupby("model"):
        values = group.groupby("test_subject", as_index=False)["MAE"].mean()["MAE"].to_numpy()
        boots = np.array([np.mean(rng.choice(values, len(values), replace=True)) for _ in range(5000)])
        summary_rows.append({"model": model, "participant_mean_MAE": values.mean(),
                             "participant_sd_MAE": values.std(ddof=1), "CI95_low": np.quantile(boots, .025),
                             "CI95_high": np.quantile(boots, .975), "participants": len(values)})
    summary = pd.DataFrame(summary_rows).sort_values("participant_mean_MAE")
    proposed = result[result.model == "sitemamba_mamba3"].groupby("test_subject").MAE.mean()
    test_rows = []
    from scipy.stats import ttest_rel, wilcoxon
    for model in sorted(set(result.model) - {"sitemamba_mamba3"}):
        baseline = result[result.model == model].groupby("test_subject").MAE.mean()
        common = proposed.index.intersection(baseline.index)
        delta = (baseline.loc[common] - proposed.loc[common]).to_numpy()
        test_rows.append({"comparison": f"{model} - sitemamba_mamba3", "n": len(delta),
                          "mean_MAE_difference": delta.mean(), "paired_t_p": ttest_rel(baseline.loc[common], proposed.loc[common]).pvalue,
                          "wilcoxon_p": wilcoxon(delta).pvalue if np.any(delta) else np.nan})
    tests = pd.DataFrame(test_rows)
    summary.to_csv(cfg.output_root / "final_model_summary_CI95.csv", index=False)
    tests.to_csv(cfg.output_root / "paired_participant_tests.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(summary["participant_mean_MAE"], summary["model"],
                xerr=[summary["participant_mean_MAE"] - summary["CI95_low"],
                      summary["CI95_high"] - summary["participant_mean_MAE"]], fmt="o")
    ax.set_xlabel("Participant-level MAE (BPM), 95% bootstrap CI")
    fig.tight_layout()
    fig.savefig(cfg.output_root / "final_model_comparison_CI95.png", dpi=180, bbox_inches="tight")
    return summary, tests


if cfg.is_publication:
    publication_results = run_publication_loso()
    print("Publication LOSO complete:")
    display(publication_results.groupby("model")["MAE"].agg(["mean", "std", "count"]).sort_values("mean"))
else:
    print("Pilot run complete. Outputs:")
for path in sorted(cfg.output_root.glob("*")):
    print(path.name, path.stat().st_size)

