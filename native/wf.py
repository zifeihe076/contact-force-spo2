import os
import math
import json
import time
import random
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scipy.signal import butter, filtfilt, find_peaks, resample

# =========================================================
# 0. Config
# =========================================================
@dataclass
class Config:
    npz_path: str = r"D:\实验数据\WF-PPG (3rd)\PINN_all\all_segments.npz"
    save_root: str = r"./WFPPG_ablation_results"

    # 切换实验名称
    experiment_name: str = "pinn_phys_no_wave"

    fs: int = 100
    bp_low: float = 0.5
    bp_high: float = 5.0
    bp_order: int = 3
    seg_len: int = 512

    batch_size: int = 64
    num_workers: int = 0
    max_epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 2026

    hidden_dim: int = 64
    dropout: float = 0.2

    spo2_min: float = 85.0
    spo2_max: float = 100.0
    delta_spo2_max: float = 3.0

    # LOSO 内部验证
    n_val_subjects: int = 2
    early_stop_patience: int = 8
    early_stop_min_delta: float = 1e-4

    # 晚上安静一点
    sleep_per_batch: float = 0.0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 1. Experiment presets
# =========================================================
def apply_experiment_preset(cfg: Config):
    presets = {
        "phys_mlp_no_force": {
            "use_wave_branch": False,
            "use_phys_feat_branch": True,
            "use_pressure_branch": False,
            "use_phys_head": False,
            "use_residual_head": False,
            "lambda_phys": 0.0,
        },

        "phys_force_mlp": {
            "use_wave_branch": False,
            "use_phys_feat_branch": True,
            "use_pressure_branch": True,
            "use_phys_head": False,
            "use_residual_head": False,
            "lambda_phys": 0.0,
        },

        "wave_only": {
            "use_wave_branch": True,
            "use_phys_feat_branch": False,
            "use_pressure_branch": False,
            "use_phys_head": False,
            "use_residual_head": False,
            "lambda_phys": 0.0,
        },

        "deep_baseline": {
            "use_wave_branch": True,
            "use_phys_feat_branch": True,
            "use_pressure_branch": True,
            "use_phys_head": False,
            "use_residual_head": False,
            "lambda_phys": 0.0,
        },

        "pinn_phys_no_wave": {
            "use_wave_branch": False,
            "use_phys_feat_branch": True,
            "use_pressure_branch": True,
            "use_phys_head": True,
            "use_residual_head": True,
            "lambda_phys": 0.05,
        },
    }

    if cfg.experiment_name not in presets:
        raise ValueError(f"Unknown experiment_name: {cfg.experiment_name}")

    preset = presets[cfg.experiment_name]
    for k, v in preset.items():
        setattr(cfg, k, v)

    return cfg


# =========================================================
# 2. Reproducibility
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# 3. Signal utils
# =========================================================
def zscore_1d(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    mu = np.mean(x)
    std = np.std(x)
    if std < 1e-8:
        std = 1.0
    return (x - mu) / std


def butter_bandpass_filter(x, fs=100, low=0.5, high=5.0, order=3):
    x = np.asarray(x, dtype=np.float32).squeeze()
    nyq = 0.5 * fs
    low = max(low / nyq, 1e-6)
    high = min(high / nyq, 0.999)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x)

def safe_resample(x, out_len):
    x = np.asarray(x, dtype=np.float32).reshape(-1)

    if len(x) == out_len:
        return x.astype(np.float32)

    if len(x) < 4:
        return np.pad(x, (0, max(0, out_len - len(x))), mode="edge")[:out_len].astype(np.float32)

    return resample(x, out_len).astype(np.float32)


def build_fixed_length_wave_pair(ir, red, out_len=512):
    ir_rs = safe_resample(ir, out_len)
    red_rs = safe_resample(red, out_len)

    ir_z = zscore_1d(ir_rs)
    red_z = zscore_1d(red_rs)

    return np.stack([ir_z, red_z], axis=0).astype(np.float32)


def compute_single_beat_ac_dc(raw_beat, fs=100, low=0.5, high=5.0, order=3):
    raw_beat = np.asarray(raw_beat, dtype=np.float32).squeeze()

    if len(raw_beat) < 5:
        dc = float(np.mean(raw_beat)) if len(raw_beat) > 0 else 0.0
        ac = 0.0
        return ac, dc

    dc = float(np.mean(raw_beat))
    beat_bp = butter_bandpass_filter(raw_beat, fs, low, high, order)

    min_dist = max(1, int(0.25 * fs))
    peaks, _ = find_peaks(beat_bp, distance=min_dist)
    valleys, _ = find_peaks(-beat_bp, distance=min_dist)

    if len(peaks) > 0 and len(valleys) > 0:
        peak_mean = float(np.mean(beat_bp[peaks]))
        valley_mean = float(np.mean(beat_bp[valleys]))
        ac = peak_mean - valley_mean
    else:
        ac = float(np.max(beat_bp) - np.min(beat_bp))

    if not np.isfinite(ac):
        ac = 0.0
    if not np.isfinite(dc):
        dc = 0.0

    return ac, dc


def compute_phys_features_from_beats(
    ir_seg, red_seg, beat_starts, beat_ends, fs=100, low=0.5, high=5.0, order=3
):
    """
    输出:
    [AC_ir, DC_ir, AC_red, DC_red, R_raw]
    """
    ir_seg = np.asarray(ir_seg, dtype=np.float32).squeeze()
    red_seg = np.asarray(red_seg, dtype=np.float32).squeeze()
    beat_starts = np.asarray(beat_starts, dtype=np.int64)
    beat_ends = np.asarray(beat_ends, dtype=np.int64)

    if len(beat_starts) == 0 or len(beat_ends) == 0:
        return np.zeros(5, dtype=np.float32)

    seg_abs_start = beat_starts[0]
    rel_starts = beat_starts - seg_abs_start
    rel_ends = beat_ends - seg_abs_start

    ac_ir_list, dc_ir_list = [], []
    ac_red_list, dc_red_list = [], []

    for s, e in zip(rel_starts, rel_ends):
        s = max(0, int(s))
        e = min(int(e), len(ir_seg) - 1)
        if e <= s:
            continue

        ir_beat = ir_seg[s:e + 1]
        red_beat = red_seg[s:e + 1]

        ac_ir, dc_ir = compute_single_beat_ac_dc(ir_beat, fs, low, high, order)
        ac_red, dc_red = compute_single_beat_ac_dc(red_beat, fs, low, high, order)

        ac_ir_list.append(ac_ir)
        dc_ir_list.append(dc_ir)
        ac_red_list.append(ac_red)
        dc_red_list.append(dc_red)

    if len(ac_ir_list) == 0:
        return np.zeros(5, dtype=np.float32)

    AC_ir = float(np.mean(ac_ir_list))
    DC_ir = float(np.mean(dc_ir_list))
    AC_red = float(np.mean(ac_red_list))
    DC_red = float(np.mean(dc_red_list))

    eps = 1e-8
    ratio_ir = AC_ir / (abs(DC_ir) + eps)
    ratio_red = AC_red / (abs(DC_red) + eps)
    R_raw = ratio_red / (ratio_ir + eps)

    return np.array([AC_ir, DC_ir, AC_red, DC_red, R_raw], dtype=np.float32)


# =========================================================
# 4. Metrics / utils
# =========================================================
def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    bias = float(np.mean(y_pred - y_true))
    true_std = float(np.std(y_true, ddof=0))
    pred_std = float(np.std(y_pred, ddof=0))

    if true_std < 1e-12 or pred_std < 1e-12:
        pearson_r = np.nan
    else:
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "TrueStd": true_std,
        "PredStd": pred_std,
        "PearsonR": pearson_r
    }


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.should_stop = False

    def step(self, metric):
        if self.best is None:
            self.best = metric
            self.counter = 0
            return

        if metric < self.best - self.min_delta:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


def split_train_val_by_subject(trainval_idx, groups, n_val_subjects=2, seed=2026):
    trainval_subjects = np.array(sorted(list(set(groups[trainval_idx].tolist()))))
    rng = np.random.RandomState(seed)

    n_val_subjects = min(n_val_subjects, len(trainval_subjects) - 1)
    if n_val_subjects < 1:
        raise ValueError("Not enough subjects left to create validation split.")

    val_subjects = rng.choice(trainval_subjects, size=n_val_subjects, replace=False)
    val_mask = np.isin(groups[trainval_idx], val_subjects)

    val_idx = trainval_idx[val_mask]
    train_idx = trainval_idx[~val_mask]

    return train_idx, val_idx, val_subjects


# =========================================================
# 5. Build samples from WF-PPG npz
# =========================================================
def build_samples_from_npz(cfg: Config):
    data = np.load(cfg.npz_path, allow_pickle=True)

    ir_segments = data["ir_segments"]
    red_segments = data["red_segments"]
    contact_force_mean = data["contact_force_mean"].astype(np.float32)
    spo2_mean = data["SpO2_mean"].astype(np.float32)
    beat_start_segments = data["beat_start_segments"]
    beat_end_segments = data["beat_end_segments"]
    sub_ids = data["Sub"].astype(np.int64)

    samples = []
    n = len(ir_segments)

    for i in range(n):
        ir = np.asarray(ir_segments[i], dtype=np.float32).reshape(-1)
        red = np.asarray(red_segments[i], dtype=np.float32).reshape(-1)

        if len(ir) < 8 or len(red) < 8:
            continue

        phys_feat = compute_phys_features_from_beats(
            ir, red,
            beat_start_segments[i], beat_end_segments[i],
            fs=cfg.fs, low=cfg.bp_low, high=cfg.bp_high, order=cfg.bp_order
        )

        seg_wave = build_fixed_length_wave_pair(ir, red, out_len=cfg.seg_len)

        sample = {
            "seg_wave": seg_wave,                                   # [2, L]
            "phys_raw": phys_feat.astype(np.float32),               # [5]
            "contact_force_raw": np.array([contact_force_mean[i]], dtype=np.float32),
            "spo2": np.array([spo2_mean[i]], dtype=np.float32),
            "subject_id": int(sub_ids[i])
        }
        samples.append(sample)

    return samples


# =========================================================
# 6. Dataset
# =========================================================
class WFPPGDataset(Dataset):
    def __init__(self, samples, indices, phys_mean, phys_std, force_mean, force_std):
        self.samples = samples
        self.indices = indices
        self.phys_mean = phys_mean.astype(np.float32)
        self.phys_std = phys_std.astype(np.float32)
        self.force_mean = force_mean.astype(np.float32)
        self.force_std = force_std.astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.samples[self.indices[i]]

        phys_raw = s["phys_raw"]
        force_raw = s["contact_force_raw"]

        phys = (phys_raw - self.phys_mean) / self.phys_std
        force = (force_raw - self.force_mean) / self.force_std

        item = {
            "seg_wave": torch.tensor(s["seg_wave"], dtype=torch.float32),
            "phys": torch.tensor(phys, dtype=torch.float32),
            "phys_raw": torch.tensor(phys_raw, dtype=torch.float32),
            "contact_force": torch.tensor(force, dtype=torch.float32),
            "contact_force_raw": torch.tensor(force_raw, dtype=torch.float32),
            "spo2": torch.tensor(s["spo2"], dtype=torch.float32).squeeze(0),
            "subject_id": torch.tensor(s["subject_id"], dtype=torch.long),
        }
        return item


# =========================================================
# 7. Model
# =========================================================
class ConvEncoder(nn.Module):
    def __init__(self, in_ch=1, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        z = self.net(x)
        return z.squeeze(-1)


class WFPPGAblationNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim

        if cfg.use_wave_branch:
            self.ir_encoder = ConvEncoder(1, h)
            self.red_encoder = ConvEncoder(1, h)

        if cfg.use_phys_feat_branch:
            self.phys_mlp = nn.Sequential(
                nn.Linear(5, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
                nn.ReLU()
            )

        if cfg.use_pressure_branch:
            self.force_mlp = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
                nn.ReLU()
            )

        # physics head
        if cfg.use_phys_head:
            phys_in_dim = 2 if cfg.use_pressure_branch else 1
            self.r_correction_mlp = nn.Sequential(
                nn.Linear(phys_in_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
                nn.ReLU(),
                nn.Linear(16, 1)
            )
            self.alpha_raw = nn.Parameter(torch.tensor(0.0))
            self.beta = nn.Parameter(torch.tensor(0.0))

        fusion_dim = 0
        if cfg.use_wave_branch:
            fusion_dim += h * 2
        if cfg.use_phys_feat_branch:
            fusion_dim += 16
        if cfg.use_pressure_branch:
            fusion_dim += 16

        if cfg.use_residual_head:
            if fusion_dim == 0:
                raise ValueError("Residual head requires at least one input branch.")
            self.residual_fusion = nn.Sequential(
                nn.Linear(fusion_dim, 128),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 64),
                nn.ReLU()
            )
            self.delta_head = nn.Linear(64, 1)

        if (not cfg.use_phys_head) or (not cfg.use_residual_head):
            if fusion_dim > 0:
                self.direct_head = nn.Sequential(
                    nn.Linear(fusion_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(64, 1)
                )
            else:
                self.direct_head = None

    def clamp_spo2(self, y):
        return torch.clamp(y, min=self.cfg.spo2_min, max=self.cfg.spo2_max)

    def bounded_spo2(self, x):
        return self.cfg.spo2_min + (self.cfg.spo2_max - self.cfg.spo2_min) * torch.sigmoid(x)

    def forward(self, seg_wave, phys, contact_force, phys_raw, contact_force_raw):
        z_list = []

        if self.cfg.use_wave_branch:
            ir_seg = seg_wave[:, 0:1, :]
            red_seg = seg_wave[:, 1:2, :]
            z_ir = self.ir_encoder(ir_seg)
            z_red = self.red_encoder(red_seg)
            z_list.extend([z_ir, z_red])

        if self.cfg.use_phys_feat_branch:
            z_phys = self.phys_mlp(phys)
            z_list.append(z_phys)

        if self.cfg.use_pressure_branch:
            z_force = self.force_mlp(contact_force)
            z_list.append(z_force)

        z = torch.cat(z_list, dim=1) if len(z_list) > 0 else None
        outputs = {}

        if self.cfg.use_phys_head:
            r_raw = phys_raw[:, 4:5]
            if self.cfg.use_pressure_branch:
                p_raw = contact_force_raw
                phys_in = torch.cat([r_raw, p_raw], dim=1)
            else:
                phys_in = r_raw

            delta_r = self.r_correction_mlp(phys_in)
            r_corr = r_raw + delta_r

            alpha = F.softplus(self.alpha_raw) + 1e-6
            spo2_phys = self.cfg.spo2_min + (self.cfg.spo2_max - self.cfg.spo2_min) * \
                        torch.sigmoid(-(alpha * r_corr.squeeze(1) + self.beta))

            outputs["spo2_phys"] = spo2_phys
            outputs["r_raw"] = r_raw.squeeze(1)
            outputs["r_corr"] = r_corr.squeeze(1)

        if self.cfg.use_phys_head and self.cfg.use_residual_head:
            h = self.residual_fusion(z)
            delta = self.cfg.delta_spo2_max * torch.tanh(self.delta_head(h).squeeze(1))
            y = self.clamp_spo2(outputs["spo2_phys"] + delta)
            outputs["delta"] = delta
            outputs["y"] = y
        elif self.cfg.use_phys_head and (not self.cfg.use_residual_head):
            outputs["y"] = outputs["spo2_phys"]
        else:
            if self.direct_head is None:
                raise ValueError("Direct baseline requires at least one branch.")
            y_direct = self.bounded_spo2(self.direct_head(z).squeeze(1))
            outputs["y"] = y_direct

        return outputs


# =========================================================
# 8. Loss
# =========================================================
def compute_loss(outputs, y_true, cfg: Config):
    y = outputs["y"]
    loss_main = F.smooth_l1_loss(y, y_true)

    if ("spo2_phys" in outputs) and (cfg.lambda_phys > 0):
        loss_phys = F.smooth_l1_loss(outputs["spo2_phys"], y_true)
    else:
        loss_phys = torch.tensor(0.0, device=y.device)

    loss = loss_main + cfg.lambda_phys * loss_phys

    loss_dict = {
        "loss": loss.item(),
        "loss_main": loss_main.item(),
        "loss_phys": loss_phys.item(),
    }
    return loss, loss_dict


# =========================================================
# 9. Train / Eval
# =========================================================
def train_one_epoch(model, loader, optimizer, cfg: Config):
    model.train()
    running = {"loss": 0.0, "loss_main": 0.0, "loss_phys": 0.0}
    n = 0

    for batch in loader:
        seg_wave = batch["seg_wave"].to(cfg.device, non_blocking=True)
        phys = batch["phys"].to(cfg.device, non_blocking=True)
        phys_raw = batch["phys_raw"].to(cfg.device, non_blocking=True)
        force = batch["contact_force"].to(cfg.device, non_blocking=True)
        force_raw = batch["contact_force_raw"].to(cfg.device, non_blocking=True)
        spo2 = batch["spo2"].to(cfg.device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(seg_wave, phys, force, phys_raw, force_raw)
        loss, loss_dict = compute_loss(outputs, spo2, cfg)
        loss.backward()
        optimizer.step()

        if cfg.device.startswith("cuda") and cfg.sleep_per_batch > 0:
            torch.cuda.synchronize()
            time.sleep(cfg.sleep_per_batch)

        bs = seg_wave.size(0)
        n += bs
        for k in running:
            running[k] += loss_dict[k] * bs

    for k in running:
        running[k] /= max(n, 1)
    return running


@torch.no_grad()
def evaluate(model, loader, cfg: Config):
    model.eval()
    running = {"loss": 0.0, "loss_main": 0.0, "loss_phys": 0.0}
    n = 0

    all_true = []
    all_pred = []
    all_sub = []

    for batch in loader:
        seg_wave = batch["seg_wave"].to(cfg.device, non_blocking=True)
        phys = batch["phys"].to(cfg.device, non_blocking=True)
        phys_raw = batch["phys_raw"].to(cfg.device, non_blocking=True)
        force = batch["contact_force"].to(cfg.device, non_blocking=True)
        force_raw = batch["contact_force_raw"].to(cfg.device, non_blocking=True)
        spo2 = batch["spo2"].to(cfg.device, non_blocking=True)

        outputs = model(seg_wave, phys, force, phys_raw, force_raw)
        loss, loss_dict = compute_loss(outputs, spo2, cfg)

        bs = seg_wave.size(0)
        n += bs
        for k in running:
            running[k] += loss_dict[k] * bs

        all_true.append(spo2.cpu().numpy())
        all_pred.append(outputs["y"].cpu().numpy())
        all_sub.append(batch["subject_id"].cpu().numpy())

    for k in running:
        running[k] /= max(n, 1)

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    all_sub = np.concatenate(all_sub)

    metrics = regression_metrics(all_true, all_pred)
    return running, metrics, all_true, all_pred, all_sub


# =========================================================
# 10. Main
# =========================================================
def main():
    cfg = Config()
    cfg = apply_experiment_preset(cfg)

    save_dir = os.path.join(cfg.save_root, cfg.experiment_name)
    os.makedirs(save_dir, exist_ok=True)

    set_seed(cfg.seed)

    print("Using device:", cfg.device)
    if torch.cuda.is_available():
        print("GPU name:", torch.cuda.get_device_name(0))

    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    samples = build_samples_from_npz(cfg)
    print(f"Total valid samples: {len(samples)}")

    groups = np.array([s["subject_id"] for s in samples], dtype=np.int64)
    unique_subjects = sorted(list(set(groups.tolist())))
    print("Subjects:", unique_subjects)

    fold_results = []
    fold_records = []

    for fold, test_subject in enumerate(unique_subjects, start=1):
        test_idx = np.where(groups == test_subject)[0]
        trainval_idx = np.where(groups != test_subject)[0]

        train_idx, val_idx, val_subjects = split_train_val_by_subject(
            trainval_idx,
            groups,
            n_val_subjects=cfg.n_val_subjects,
            seed=cfg.seed + int(test_subject)
        )

        split_name = f"loso_sub_{test_subject}"

        print(f"\n========== Fold {fold}: {split_name} ==========")
        print("Validation subjects:", sorted(val_subjects.tolist()))
        print("Test subjects:", [int(test_subject)])

        # normalization params only from train
        phys_train = np.stack([samples[i]["phys_raw"] for i in train_idx], axis=0)
        force_train = np.stack([samples[i]["contact_force_raw"] for i in train_idx], axis=0)

        phys_mean = phys_train.mean(axis=0)
        phys_std = phys_train.std(axis=0)
        phys_std[phys_std < 1e-8] = 1.0

        force_mean = force_train.mean(axis=0)
        force_std = force_train.std(axis=0)
        force_std[force_std < 1e-8] = 1.0

        train_ds = WFPPGDataset(samples, train_idx, phys_mean, phys_std, force_mean, force_std)
        val_ds = WFPPGDataset(samples, val_idx, phys_mean, phys_std, force_mean, force_std)
        test_ds = WFPPGDataset(samples, test_idx, phys_mean, phys_std, force_mean, force_std)

        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, drop_last=False,
            pin_memory=(cfg.device.startswith("cuda"))
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, drop_last=False,
            pin_memory=(cfg.device.startswith("cuda"))
        )
        test_loader = DataLoader(
            test_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, drop_last=False,
            pin_memory=(cfg.device.startswith("cuda"))
        )

        model = WFPPGAblationNet(cfg).to(cfg.device)
        print("Model device:", next(model.parameters()).device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )

        early_stopper = EarlyStopping(
            patience=cfg.early_stop_patience,
            min_delta=cfg.early_stop_min_delta
        )

        best_val_rmse = 1e9
        best_state = None

        for epoch in range(1, cfg.max_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, cfg)
            _, val_metrics, _, _, _ = evaluate(model, val_loader, cfg)

            old_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_metrics["RMSE"])
            new_lr = optimizer.param_groups[0]["lr"]

            if new_lr != old_lr:
                print(f"Learning rate reduced: {old_lr:.2e} -> {new_lr:.2e}")

            if val_metrics["RMSE"] < best_val_rmse:
                best_val_rmse = val_metrics["RMSE"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

            early_stopper.step(val_metrics["RMSE"])

            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"lr={new_lr:.2e} | "
                    f"train_loss={train_loss['loss']:.4f} | "
                    f"val_MAE={val_metrics['MAE']:.4f} | "
                    f"val_RMSE={val_metrics['RMSE']:.4f} | "
                    f"val_Bias={val_metrics['Bias']:.4f} | "
                    f"val_PearsonR={val_metrics['PearsonR']:.4f}"
                )

            if early_stopper.should_stop:
                print(f"Early stopping at epoch {epoch}")
                break

        model.load_state_dict(best_state)

        _, test_metrics, y_true, y_pred, sub_true = evaluate(model, test_loader, cfg)

        print(
            f"[Best Fold {fold}] "
            f"TEST_MAE={test_metrics['MAE']:.4f}, "
            f"TEST_RMSE={test_metrics['RMSE']:.4f}, "
            f"TEST_R2={test_metrics['R2']:.4f}, "
            f"TEST_Bias={test_metrics['Bias']:.4f}, "
            f"TEST_TrueStd={test_metrics['TrueStd']:.4f}, "
            f"TEST_PredStd={test_metrics['PredStd']:.4f}, "
            f"TEST_PearsonR={test_metrics['PearsonR']:.4f}"
        )

        # save checkpoint
        ckpt_path = os.path.join(save_dir, f"best_{split_name}.pth")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "phys_mean": phys_mean,
                "phys_std": phys_std,
                "force_mean": force_mean,
                "force_std": force_std,
                "config": asdict(cfg),
                "test_subjects": [int(test_subject)],
                "val_subjects": val_subjects.tolist()
            },
            ckpt_path
        )

        # save predictions
        pred_df = pd.DataFrame({
            "Subject": sub_true.astype(int),
            "y_true": y_true.reshape(-1),
            "y_pred": y_pred.reshape(-1)
        })
        pred_csv_path = os.path.join(save_dir, f"predictions_{split_name}.csv")
        pred_df.to_csv(pred_csv_path, index=False)

        fold_results.append(test_metrics)
        fold_records.append({
            "Fold": fold,
            "SplitName": split_name,
            "TestSubjects": str([int(test_subject)]),
            "MAE": test_metrics["MAE"],
            "RMSE": test_metrics["RMSE"],
            "R2": test_metrics["R2"],
            "Bias": test_metrics["Bias"],
            "TrueStd": test_metrics["TrueStd"],
            "PredStd": test_metrics["PredStd"],
            "PearsonR": test_metrics["PearsonR"]
        })

    # summary
    maes = [x["MAE"] for x in fold_results]
    rmses = [x["RMSE"] for x in fold_results]
    r2s = [x["R2"] for x in fold_results]
    biases = [x["Bias"] for x in fold_results]
    true_stds = [x["TrueStd"] for x in fold_results]
    pred_stds = [x["PredStd"] for x in fold_results]
    rs = [x["PearsonR"] for x in fold_results if not np.isnan(x["PearsonR"])]

    print(f"\n========== Summary ({cfg.experiment_name}) ==========")
    print(f"MAE      = {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"RMSE     = {np.mean(rmses):.4f} ± {np.std(rmses):.4f}")
    print(f"R2       = {np.mean(r2s):.4f} ± {np.std(r2s):.4f}")
    print(f"Bias     = {np.mean(biases):.4f} ± {np.std(biases):.4f}")
    print(f"TrueStd  = {np.mean(true_stds):.4f} ± {np.std(true_stds):.4f}")
    print(f"PredStd  = {np.mean(pred_stds):.4f} ± {np.std(pred_stds):.4f}")
    if len(rs) > 0:
        print(f"PearsonR = {np.mean(rs):.4f} ± {np.std(rs):.4f}")

    df_fold = pd.DataFrame(fold_records)
    csv_path = os.path.join(save_dir, "summary_metrics.csv")
    df_fold.to_csv(csv_path, index=False)
    print(f"Saved summary to: {csv_path}")


if __name__ == "__main__":
    main()