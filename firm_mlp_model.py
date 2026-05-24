from __future__ import annotations

from typing import Dict, Optional
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import nn
from torch.autograd import Function

from base_model import SequenceModel


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


def _grad_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, scale)


def _cross_section_zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.squeeze(-1) if x.dim() > 1 else x
    if x.numel() <= 1:
        return x - x.mean()
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(eps)


def _masked_zscore(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask = mask & torch.isfinite(x)
    x = torch.where(mask, torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
    mask_f = mask.to(dtype=x.dtype)
    count = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * mask_f).sum(dim=1, keepdim=True) / count
    var = ((x - mean).pow(2) * mask_f).sum(dim=1, keepdim=True) / count
    z = (x - mean) / torch.sqrt(var.clamp_min(eps))
    return torch.where(mask, z, torch.zeros_like(z))


def _masked_feature_zscore(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
    x = torch.where(mask.unsqueeze(-1), torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
    count = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * mask_f).sum(dim=1, keepdim=True) / count
    var = ((x - mean).pow(2) * mask_f).sum(dim=1, keepdim=True) / count
    z = (x - mean) / torch.sqrt(var.clamp_min(eps))
    return torch.where(mask.unsqueeze(-1), z, torch.zeros_like(z))


def _masked_robust_scale(
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
    clip: float = 5.0,
) -> torch.Tensor:
    squeeze_batch = False
    if x.dim() == 1:
        x = x.unsqueeze(0)
        mask = mask.unsqueeze(0)
        squeeze_batch = True

    finite = mask & torch.isfinite(x)
    x_clean = torch.where(finite, torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
    out = torch.zeros_like(x_clean)
    for day_idx in range(x_clean.shape[0]):
        valid_idx = torch.nonzero(finite[day_idx], as_tuple=False).squeeze(-1)
        if valid_idx.numel() <= 1:
            continue
        vals = x_clean[day_idx, valid_idx]
        with torch.no_grad():
            center = vals.detach().median()
            mad = (vals.detach() - center).abs().median()
            fallback = vals.detach().abs().median().clamp_min(1.0)
            scale = torch.where(mad > eps, 1.4826 * mad, fallback).clamp_min(eps)
        z = (vals - center) / scale
        if clip > 0.0:
            z = clip * torch.tanh(z / clip)
        out[day_idx, valid_idx] = z

    return out.squeeze(0) if squeeze_batch else out


def _masked_feature_robust_scale(
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
    clip: float = 5.0,
) -> torch.Tensor:
    finite = mask.unsqueeze(-1) & torch.isfinite(x)
    x_clean = torch.where(finite, torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
    out = torch.zeros_like(x_clean)
    for day_idx in range(x_clean.shape[0]):
        valid_idx = torch.nonzero(mask[day_idx], as_tuple=False).squeeze(-1)
        if valid_idx.numel() <= 1:
            continue
        vals = x_clean[day_idx, valid_idx]
        val_finite = torch.isfinite(vals)
        vals = torch.where(val_finite, vals, torch.zeros_like(vals))
        with torch.no_grad():
            center = vals.detach().median(dim=0).values
            mad = (vals.detach() - center).abs().median(dim=0).values
            fallback = vals.detach().abs().median(dim=0).values.clamp_min(1.0)
            scale = torch.where(mad > eps, 1.4826 * mad, fallback).clamp_min(eps)
        z = (vals - center) / scale
        if clip > 0.0:
            z = clip * torch.tanh(z / clip)
        out[day_idx, valid_idx] = torch.where(val_finite, z, torch.zeros_like(z))
    return out


def _masked_rank_normal(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    squeeze_batch = False
    if x.dim() == 1:
        x = x.unsqueeze(0)
        mask = mask.unsqueeze(0)
        squeeze_batch = True

    out = torch.zeros_like(x)
    for day_idx in range(x.shape[0]):
        valid_idx = torch.nonzero(mask[day_idx], as_tuple=False).squeeze(-1)
        n = valid_idx.numel()
        if n <= 1:
            continue
        vals = x[day_idx, valid_idx]
        order = torch.argsort(vals)
        ranks = torch.empty(n, device=x.device, dtype=x.dtype)
        ranks[order] = torch.arange(n, device=x.device, dtype=x.dtype) + 0.5
        q = (ranks / float(n)).clamp(1e-4, 1.0 - 1e-4)
        score = torch.erfinv(2.0 * q - 1.0) * 1.41421356237
        score = (score - score.mean()) / score.std(unbiased=False).clamp_min(eps)
        out[day_idx, valid_idx] = score

    return out.squeeze(0) if squeeze_batch else out


def _masked_feature_rank_normal(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"Expected [B,N,D], got {tuple(x.shape)}")
    out = torch.zeros_like(x)
    for feature_idx in range(x.shape[-1]):
        out[..., feature_idx] = _masked_rank_normal(x[..., feature_idx], mask, eps=eps)
    return out


def _score_cross_section_transform(x: torch.Tensor, mask: torch.Tensor, training: bool) -> torch.Tensor:
    if training:
        return _masked_robust_scale(x, mask)
    return _masked_rank_normal(x, mask)


def _masked_empirical_quantile_map(x: torch.Tensor, mask: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    if values.numel() < 8:
        return x

    squeeze_batch = False
    if x.dim() == 1:
        x = x.unsqueeze(0)
        mask = mask.unsqueeze(0)
        squeeze_batch = True

    out = torch.zeros_like(x)
    n_bins = values.numel()
    for day_idx in range(x.shape[0]):
        valid_idx = torch.nonzero(mask[day_idx], as_tuple=False).squeeze(-1)
        n = valid_idx.numel()
        if n <= 1:
            continue
        vals = x[day_idx, valid_idx]
        order = torch.argsort(vals)
        ranks = torch.empty(n, device=x.device, dtype=x.dtype)
        ranks[order] = torch.arange(n, device=x.device, dtype=x.dtype)
        pos = ranks * float(n_bins - 1) / float(max(1, n - 1))
        lo = pos.floor().long().clamp(0, n_bins - 1)
        hi = pos.ceil().long().clamp(0, n_bins - 1)
        frac = (pos - lo.to(pos.dtype)).clamp(0.0, 1.0)
        mapped = values[lo] * (1.0 - frac) + values[hi] * frac
        out[day_idx, valid_idx] = mapped

    return out.squeeze(0) if squeeze_batch else out


def _drop_extreme_mask(label: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(label)
    n = int(finite.sum().item())
    if n <= 4:
        return finite

    valid_idx = torch.nonzero(finite, as_tuple=False).squeeze(-1)
    valid_label = label[valid_idx]
    k = int(0.025 * n)
    if k <= 0:
        return finite

    order = torch.argsort(valid_label)
    keep = valid_idx[order[k : n - k]]
    mask = torch.zeros_like(label, dtype=torch.bool)
    mask[keep] = True
    return mask


class FastDailyLoader:
    """Yield contiguous daily panels without PyTorch DataLoader overhead."""

    def __init__(
        self,
        dataset,
        shuffle: bool = False,
        days_per_batch: int = 1,
        balanced_eras: bool = False,
        recency_half_life_days: float = 0.0,
        n_eras: int = 0,
        include_instrument_ids: bool = False,
        hash_buckets: int = 2048,
    ):
        self.data = dataset.data
        self.shuffle = bool(shuffle)
        self.days_per_batch = max(1, int(days_per_batch))
        self.balanced_eras = bool(balanced_eras)
        self.recency_half_life_days = float(recency_half_life_days)
        self.n_eras = max(0, int(n_eras))
        self.include_instrument_ids = bool(include_instrument_ids)
        self.hash_buckets = max(16, int(hash_buckets))
        counts = pd.Series(index=dataset.get_index()).groupby("datetime").size().values
        starts = np.roll(np.cumsum(counts), 1)
        starts[0] = 0
        self.starts = starts.astype(np.int64)
        self.counts = counts.astype(np.int64)
        self.instrument_ids = None
        if self.include_instrument_ids:
            index = dataset.get_index()
            inst_level = 0
            for level_id, name in enumerate(index.names):
                if name != "datetime":
                    inst_level = level_id
                    break
            values = index.get_level_values(inst_level).astype(str)
            ids = [zlib.crc32(value.encode("utf-8")) % self.hash_buckets for value in values]
            self.instrument_ids = np.asarray(ids, dtype=np.int64)
        if self.recency_half_life_days > 0.0:
            age = (len(self.counts) - 1) - np.arange(len(self.counts), dtype=np.float64)
            weights = np.exp(-np.log(2.0) * age / max(self.recency_half_life_days, 1.0))
            self.day_weights = (weights / np.mean(weights)).astype(np.float32)
        else:
            self.day_weights = None
        if self.n_eras > 1:
            self.era_labels = np.minimum(
                self.n_eras - 1,
                np.arange(len(self.counts), dtype=np.int64) * self.n_eras // max(1, len(self.counts)),
            ).astype(np.int64)
        else:
            self.era_labels = None

    def __iter__(self):
        order = np.arange(len(self.counts))
        if self.shuffle:
            np.random.shuffle(order)
        if self.days_per_batch <= 1:
            for i in order:
                start = int(self.starts[i])
                end = start + int(self.counts[i])
                if self.day_weights is None and self.era_labels is None:
                    day = torch.from_numpy(self.data[start:end]).unsqueeze(0)
                    if self.include_instrument_ids:
                        ids = torch.from_numpy(self.instrument_ids[start:end]).unsqueeze(0)
                        mask = torch.ones((1, end - start), dtype=torch.bool)
                        yield day, mask, None, None, ids
                    else:
                        yield day
                else:
                    day = torch.from_numpy(self.data[start:end]).unsqueeze(0)
                    mask = torch.ones((1, end - start), dtype=torch.bool)
                    weight = torch.tensor([self.day_weights[i]]) if self.day_weights is not None else None
                    era = torch.tensor([self.era_labels[i]]) if self.era_labels is not None else None
                    if self.include_instrument_ids:
                        ids = torch.from_numpy(self.instrument_ids[start:end]).unsqueeze(0)
                        yield day, mask, weight, era, ids
                    else:
                        yield day, mask, weight, era
            return

        if self.shuffle and self.balanced_eras:
            n_eras = min(4, len(self.counts))
            per_era = max(1, self.days_per_batch // n_eras)
            eras = [era.copy() for era in np.array_split(np.arange(len(self.counts)), n_eras)]
            for era in eras:
                np.random.shuffle(era)
            ptr = [0 for _ in eras]
            chunks = []
            while any(ptr[i] < len(eras[i]) for i in range(n_eras)):
                chunk_parts = []
                for i, era in enumerate(eras):
                    take = era[ptr[i] : ptr[i] + per_era]
                    ptr[i] += len(take)
                    chunk_parts.extend(take.tolist())
                if chunk_parts:
                    chunks.append(np.asarray(chunk_parts, dtype=np.int64))
        else:
            chunks = [order[i : i + self.days_per_batch] for i in range(0, len(order), self.days_per_batch)]

        for chunk in chunks:
            arrays = []
            max_n = 0
            for i in chunk:
                start = int(self.starts[i])
                end = start + int(self.counts[i])
                arr = self.data[start:end]
                arrays.append(arr)
                max_n = max(max_n, arr.shape[0])

            batch = torch.zeros((len(arrays), max_n, *arrays[0].shape[1:]), dtype=torch.from_numpy(arrays[0]).dtype)
            mask = torch.zeros((len(arrays), max_n), dtype=torch.bool)
            id_batch = torch.zeros((len(arrays), max_n), dtype=torch.long) if self.include_instrument_ids else None
            for day_idx, arr in enumerate(arrays):
                n = arr.shape[0]
                batch[day_idx, :n] = torch.from_numpy(arr)
                mask[day_idx, :n] = True
                if self.include_instrument_ids:
                    start = int(self.starts[chunk[day_idx]])
                    id_batch[day_idx, :n] = torch.from_numpy(self.instrument_ids[start : start + n])
            if self.day_weights is None and self.era_labels is None:
                if self.include_instrument_ids:
                    yield batch, mask, None, None, id_batch
                else:
                    yield batch, mask
            else:
                chunk = chunk.astype(np.int64)
                weights = torch.from_numpy(self.day_weights[chunk]) if self.day_weights is not None else None
                eras = torch.from_numpy(self.era_labels[chunk]) if self.era_labels is not None else None
                if self.include_instrument_ids:
                    yield batch, mask, weights, eras, id_batch
                else:
                    yield batch, mask, weights, eras

    def __len__(self):
        return len(self.counts)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class FreDNMicroMixer(nn.Module):
    """FreDN-style trend/seasonal disentanglement on low-dimensional stock states."""

    def __init__(self, d_feat: int, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Linear(d_feat, d_model)
        self.norm = RMSNorm(d_model)
        self.freq_len = 8 // 2 + 1
        decay = -torch.log1p(torch.arange(self.freq_len, dtype=torch.float32)).view(self.freq_len, 1)
        self.disentangler = nn.Parameter(decay.repeat(1, d_model))
        self.reim = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.out = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def forward(self, stock: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.in_proj(stock))
        freq = torch.fft.rfft(h, dim=-2)
        trend_w = torch.sigmoid(self.disentangler).view(1, 1, self.freq_len, -1)
        trend = torch.fft.irfft(freq * trend_w, n=stock.shape[-2], dim=-2)[..., -1, :]
        seasonal = freq * (1.0 - trend_w)
        seasonal_vec = self.reim(seasonal.real).mean(dim=-2) + self.reim(seasonal.imag).mean(dim=-2)
        return self.out(trend + seasonal_vec)


class TemporalFilterBank(nn.Module):
    """Shared low-rank filters over the 8-day window plus realized volatility."""

    def __init__(self, seq_len: int, num_filters: int = 3):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_filters = max(1, int(num_filters))

        init = torch.zeros(self.num_filters, self.seq_len)
        init[0].fill_(1.0 / self.seq_len)
        if self.num_filters > 1:
            init[1, -1] = 1.0
        if self.num_filters > 2:
            trend = torch.linspace(-1.0, 1.0, self.seq_len)
            init[2] = trend / trend.abs().sum().clamp_min(1e-6)
        if self.num_filters > 3:
            decay = torch.linspace(0.25, 1.0, self.seq_len)
            init[3] = decay / decay.sum().clamp_min(1e-6)
        self.filters = nn.Parameter(init)

    @property
    def out_multiplier(self) -> int:
        return self.num_filters + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        filtered = torch.einsum("...tf,kt->...kf", x, self.filters).flatten(-2)
        vol = x.std(dim=-2, unbiased=False)
        return torch.cat([filtered, vol], dim=-1)


class ShockTemporalFilterBank(TemporalFilterBank):
    """Mean + last-minus-mean shock + trend + realized volatility."""

    def __init__(self, seq_len: int):
        super().__init__(seq_len, num_filters=3)
        with torch.no_grad():
            self.filters.zero_()
            self.filters[0].fill_(1.0 / self.seq_len)
            self.filters[1].fill_(-1.0 / self.seq_len)
            self.filters[1, -1] += 1.0
            trend = torch.linspace(-1.0, 1.0, self.seq_len)
            self.filters[2].copy_(trend / trend.abs().sum().clamp_min(1e-6))


class FeatureAdaptiveTemporalMixer(nn.Module):
    """Shared filter bank plus feature-specific lag attention for stock factors."""

    def __init__(self, seq_len: int, d_feat: int, num_filters: int = 3):
        super().__init__()
        self.filter_bank = TemporalFilterBank(seq_len, num_filters=num_filters)
        self.d_feat = int(d_feat)
        self.seq_len = int(seq_len)
        init = torch.zeros(self.d_feat, self.seq_len)
        init[:, -1] = 0.5
        self.feature_lag_logits = nn.Parameter(init)

    @property
    def out_multiplier(self) -> int:
        return self.filter_bank.out_multiplier + 1

    @property
    def out_dim(self) -> int:
        return self.d_feat * self.out_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.filter_bank(x)
        lag_weight = torch.softmax(self.feature_lag_logits, dim=-1)
        adaptive = torch.einsum("...tf,ft->...f", x, lag_weight)
        return torch.cat([base, adaptive], dim=-1)


class ShiftInvariantTemporalStats(nn.Module):
    """Raw level + RevIN residual statistics for temporal-shift robustness."""

    def __init__(self, seq_len: int, d_feat: int, num_filters: int = 3, eps: float = 1e-6):
        super().__init__()
        self.filter_bank = TemporalFilterBank(seq_len, num_filters=num_filters)
        self.d_feat = int(d_feat)
        self.eps = float(eps)

    @property
    def out_dim(self) -> int:
        return self.d_feat * (2 * self.filter_bank.out_multiplier + 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-2, keepdim=True)
        std = x.std(dim=-2, unbiased=False, keepdim=True).clamp_min(self.eps)
        x_norm = (x - mean) / std
        raw_stats = self.filter_bank(x)
        norm_stats = self.filter_bank(x_norm)
        level_stats = torch.cat([mean.squeeze(-2), std.squeeze(-2)], dim=-1)
        return torch.cat([raw_stats, norm_stats, level_stats], dim=-1)


class SDEDiffusionGate(nn.Module):
    """Drift/diffusion signal-to-noise gate for noisy financial factors."""

    def __init__(self, d_feat: int, out_multiplier: int):
        super().__init__()
        self.d_feat = int(d_feat)
        self.out_multiplier = int(out_multiplier)
        self.base = nn.Parameter(torch.zeros(self.d_feat))
        self.stress_proj = nn.Linear(4, self.d_feat)
        self.scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.stress_proj.weight)
        nn.init.zeros_(self.stress_proj.bias)

    def forward(
        self,
        stats: torch.Tensor,
        stock: torch.Tensor,
        primary_index: torch.Tensor,
        spillover_index: torch.Tensor,
    ) -> torch.Tensor:
        diffusion = stock.std(dim=-2, unbiased=False).clamp_min(1e-4)
        drift = stock[..., -1, :] - stock[..., 0, :]
        snr = torch.log1p(drift.abs() / diffusion)

        shift = primary_index - spillover_index
        stress_feat = torch.stack(
            [
                primary_index.std(dim=(-2, -1), unbiased=False),
                spillover_index.std(dim=(-2, -1), unbiased=False),
                shift.abs().mean(dim=(-2, -1)),
                (primary_index[..., -1, :] - spillover_index[..., -1, :]).abs().mean(dim=-1),
            ],
            dim=-1,
        )
        stress_bias = self.stress_proj(stress_feat)
        gate = torch.sigmoid(snr + self.base.view(1, 1, -1) - stress_bias)
        gate = 1.0 + self.scale * (gate - gate.mean(dim=-1, keepdim=True))
        stat_gate = torch.cat([gate for _ in range(self.out_multiplier)], dim=-1)
        return stats * stat_gate


class RegimeConditionedForgetting(nn.Module):
    """Learn a regime-conditioned lag emphasis without dropping any training era."""

    def __init__(self, seq_len: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.base_logits = nn.Parameter(torch.zeros(self.seq_len))
        self.regime_mlp = nn.Sequential(
            nn.Linear(8, 16),
            nn.SiLU(),
            nn.Linear(16, self.seq_len),
        )
        self.mix = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.regime_mlp[-1].weight)
        nn.init.zeros_(self.regime_mlp[-1].bias)

    def forward(self, stock: torch.Tensor, primary_index: torch.Tensor, spillover_index: torch.Tensor) -> torch.Tensor:
        shift = primary_index - spillover_index
        regime_feat = torch.stack(
            [
                primary_index.mean(dim=(-2, -1)),
                primary_index.std(dim=(-2, -1), unbiased=False),
                spillover_index.mean(dim=(-2, -1)),
                spillover_index.std(dim=(-2, -1), unbiased=False),
                shift.mean(dim=(-2, -1)),
                shift.std(dim=(-2, -1), unbiased=False),
                shift.abs().mean(dim=(-2, -1)),
                (primary_index[..., -1, :] - spillover_index[..., -1, :]).mean(dim=-1),
            ],
            dim=-1,
        )
        weights = torch.softmax(self.base_logits + self.regime_mlp(regime_feat), dim=-1)
        lag_scale = weights.view(stock.shape[0], 1, self.seq_len, 1) * float(self.seq_len)
        return stock * (1.0 + self.mix * (lag_scale - 1.0))


class DualIndexFrequencyDenoiser(nn.Module):
    """Lightweight FreDN-style temporal denoising conditioned on index shift."""

    def __init__(self, seq_len: int):
        super().__init__()
        self.seq_len = int(seq_len)
        self.n_freq = self.seq_len // 2 + 1
        init = torch.linspace(0.6, -0.8, self.n_freq)
        init[0] = 1.0
        self.base_logits = nn.Parameter(init)
        self.shift_to_freq = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(),
            nn.Linear(16, self.n_freq),
        )
        self.mix_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.shift_to_freq[-1].weight)
        nn.init.zeros_(self.shift_to_freq[-1].bias)

    def forward(self, stock: torch.Tensor, primary_index: torch.Tensor, spillover_index: torch.Tensor) -> torch.Tensor:
        if torch.abs(self.mix_scale.detach()) < 1e-8:
            return stock
        shift = primary_index - spillover_index
        signed = shift.mean(dim=(-2, -1))
        magnitude = shift.abs().mean(dim=(-2, -1))
        shift_feat = torch.stack([signed, magnitude], dim=-1)
        gate = torch.sigmoid(self.base_logits + self.shift_to_freq(shift_feat)).view(stock.shape[0], 1, self.n_freq, 1)

        freq = torch.fft.rfft(stock, dim=-2)
        filtered = torch.fft.irfft(freq * gate, n=self.seq_len, dim=-2)
        return stock + self.mix_scale * (filtered - stock)


class DualIndexShiftEncoder(nn.Module):
    """Encode CSI300/CSI800 market states and their relative shift."""

    def __init__(self, index_stat_dim: int, d_model: int, stock_stat_dim: int, n_experts: int):
        super().__init__()
        self.index_stat_dim = int(index_stat_dim)
        self.base_dim = self.index_stat_dim * 2
        self.shift_dim = self.index_stat_dim * 2

        hidden = max(32, d_model)
        self.base_regime = nn.Sequential(
            nn.Linear(self.base_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        self.shift_regime = nn.Sequential(
            nn.Linear(self.shift_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        self.base_expert = nn.Sequential(
            nn.Linear(self.base_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_experts),
        )
        self.shift_expert = nn.Sequential(
            nn.Linear(self.shift_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_experts),
        )
        self.shift_gate = nn.Linear(self.shift_dim, d_model)
        self.shift_scale = nn.Parameter(torch.tensor(0.05))
        self.feature_bank = nn.Parameter(torch.zeros(n_experts, stock_stat_dim))
        self.feature_scale = nn.Parameter(torch.tensor(0.0))

        nn.init.zeros_(self.shift_regime[-1].weight)
        nn.init.zeros_(self.shift_regime[-1].bias)
        nn.init.zeros_(self.shift_expert[-1].weight)
        nn.init.zeros_(self.shift_expert[-1].bias)
        nn.init.zeros_(self.shift_gate.weight)
        nn.init.zeros_(self.shift_gate.bias)

    def forward(
        self,
        csi300_stats: torch.Tensor,
        csi800_stats: torch.Tensor,
        primary_stats: torch.Tensor,
        spillover_stats: torch.Tensor,
    ):
        base_stats = torch.cat([csi300_stats, csi800_stats], dim=-1)
        signed_shift = primary_stats - spillover_stats
        abs_shift = signed_shift.abs()
        shift_stats = torch.cat([signed_shift, abs_shift], dim=-1)

        expert_logits = self.base_expert(base_stats) + self.shift_scale * self.shift_expert(shift_stats)
        expert_weight = torch.softmax(expert_logits, dim=-1)
        regime = self.base_regime(base_stats) + self.shift_scale * self.shift_regime(shift_stats)
        feature_gate = 1.0 + self.feature_scale * torch.tanh(expert_weight @ self.feature_bank)
        shift_gate = torch.tanh(self.shift_gate(shift_stats))
        return regime, feature_gate, expert_weight, shift_gate


class LatentGroupNeutralizer(nn.Module):
    """Latent stock-group neutralization for large cross-sectional universes."""

    def __init__(self, d_model: int, n_groups: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.n_groups = int(n_groups)
        self.group_gate = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.n_groups),
        )
        self.group_scale = nn.Parameter(torch.tensor(0.0))
        self.mix_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.group_gate[-1].weight)
        nn.init.zeros_(self.group_gate[-1].bias)

    def forward(self, h: torch.Tensor, regime: torch.Tensor, valid: torch.Tensor):
        regime_b = regime.expand(-1, h.shape[1], -1)
        logits = self.group_gate(torch.cat([h, regime_b], dim=-1))
        weights = torch.softmax(logits, dim=-1)

        valid_f = valid.unsqueeze(-1).to(h.dtype)
        weights = weights * valid_f
        denom = weights.sum(dim=1).clamp_min(1e-6)
        group_common = torch.einsum("bng,bnd->bgd", weights, h) / denom.unsqueeze(-1)
        stock_common = torch.einsum("bng,bgd->bnd", weights, group_common)
        h = torch.where(valid.unsqueeze(-1), h - self.group_scale * stock_common, h)
        return h, weights, torch.sigmoid(self.mix_scale)


class LatentPeerMixer(nn.Module):
    """Low-rank cross-sectional peer context without graph construction."""

    def __init__(self, d_model: int, n_groups: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.n_groups = int(n_groups)
        self.assign = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.n_groups),
        )
        self.peer_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.scale_logit = nn.Parameter(torch.tensor(-3.0))

    def forward(self, h: torch.Tensor, regime: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_f = valid.unsqueeze(-1).to(h.dtype)
        regime_b = regime.expand(-1, h.shape[1], -1)
        logits = self.assign(torch.cat([h, regime_b], dim=-1))
        weights = torch.softmax(logits, dim=-1) * valid_f
        denom = weights.sum(dim=1).clamp_min(1e-6)
        group_ctx = torch.einsum("bng,bnd->bgd", weights, h) / denom.unsqueeze(-1)
        stock_ctx = torch.einsum("bng,bgd->bnd", weights, group_ctx)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_ctx = (h * valid_f).sum(dim=1, keepdim=True) / count
        peer = self.peer_proj(stock_ctx - global_ctx)
        scale = 0.35 * torch.sigmoid(self.scale_logit)
        return torch.where(valid.unsqueeze(-1), h + scale * peer, h)


class MixtureClusterAttentionHead(nn.Module):
    """MC-ANN inspired stock-level mixture attention for volatile panels."""

    def __init__(self, d_model: int, hidden_dim: int, n_clusters: int = 4, risk_dim: int = 4, dropout: float = 0.05):
        super().__init__()
        self.n_clusters = int(n_clusters)
        self.assign = nn.Sequential(
            nn.Linear(2 * d_model + risk_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.n_clusters),
        )
        self.forecasters = nn.Linear(d_model, self.n_clusters)
        self.norm = RMSNorm(d_model)
        self.scale = nn.Parameter(torch.tensor(0.12))
        self.prior_strength = nn.Parameter(torch.tensor(1.0))
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("centers", torch.zeros(self.n_clusters, risk_dim), persistent=True)
        self.register_buffer("centers_ready", torch.tensor(False), persistent=True)

    def set_centers(self, centers: torch.Tensor) -> None:
        if centers.shape != self.centers.shape:
            raise ValueError(f"Expected centers {tuple(self.centers.shape)}, got {tuple(centers.shape)}")
        centers = centers.detach().to(device=self.centers.device, dtype=self.centers.dtype)
        self.centers.copy_(centers)
        self.centers_ready.copy_(torch.tensor(True, device=self.centers_ready.device))

    def forward(
        self,
        h: torch.Tensor,
        regime: torch.Tensor,
        risk_feat: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        regime_b = regime.expand(-1, h.shape[1], -1)
        logits = self.assign(torch.cat([h, regime_b, risk_feat], dim=-1))
        if bool(self.centers_ready.item()):
            dist = (risk_feat.unsqueeze(-2) - self.centers.view(1, 1, self.n_clusters, -1)).pow(2).sum(dim=-1)
            temp = F.softplus(self.temperature).clamp_min(1e-3)
            logits = logits - self.prior_strength * dist / temp
        weights = torch.softmax(logits, dim=-1)
        expert_scores = self.forecasters(self.norm(h))
        score = (weights * expert_scores).sum(dim=-1)
        score = torch.where(valid, score, torch.zeros_like(score))
        return self.scale * score


class BipolarAlphaPrototypeHead(nn.Module):
    """Learn long/short alpha prototypes for extreme cross-sectional states."""

    def __init__(self, d_model: int, n_proto: int = 4):
        super().__init__()
        self.n_proto = int(n_proto)
        self.long_proto = nn.Parameter(torch.randn(self.n_proto, d_model) * 0.02)
        self.short_proto = nn.Parameter(torch.randn(self.n_proto, d_model) * 0.02)
        self.norm = RMSNorm(d_model)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.norm(h), dim=-1, eps=1e-6)
        long_p = F.normalize(self.long_proto, dim=-1, eps=1e-6)
        short_p = F.normalize(self.short_proto, dim=-1, eps=1e-6)
        temp = F.softplus(self.temperature).clamp_min(1e-3)
        long_score = torch.logsumexp(torch.einsum("bnd,kd->bnk", z, long_p) / temp, dim=-1)
        short_score = torch.logsumexp(torch.einsum("bnd,kd->bnk", z, short_p) / temp, dim=-1)
        score = self.scale * (long_score - short_score)
        return torch.where(valid, score, torch.zeros_like(score))


class TrainFittedAlphaMemoryHead(nn.Module):
    """Train-only long/short prototype memory over temporal-stat factors."""

    def __init__(self, stat_dim: int, n_proto: int = 6):
        super().__init__()
        self.n_proto = int(n_proto)
        self.stat_dim = int(stat_dim)
        self.scale = nn.Parameter(torch.tensor(0.15))
        self.temperature = nn.Parameter(torch.tensor(0.70))
        self.register_buffer("long_centers", torch.zeros(self.n_proto, self.stat_dim), persistent=True)
        self.register_buffer("short_centers", torch.zeros(self.n_proto, self.stat_dim), persistent=True)
        self.register_buffer("centers_ready", torch.tensor(False), persistent=True)

    def set_centers(self, long_centers: torch.Tensor, short_centers: torch.Tensor) -> None:
        if long_centers.shape != self.long_centers.shape:
            raise ValueError(f"Expected long centers {tuple(self.long_centers.shape)}, got {tuple(long_centers.shape)}")
        if short_centers.shape != self.short_centers.shape:
            raise ValueError(f"Expected short centers {tuple(self.short_centers.shape)}, got {tuple(short_centers.shape)}")
        self.long_centers.copy_(long_centers.detach().to(self.long_centers.device, self.long_centers.dtype))
        self.short_centers.copy_(short_centers.detach().to(self.short_centers.device, self.short_centers.dtype))
        self.centers_ready.copy_(torch.tensor(True, device=self.centers_ready.device))

    def forward(self, stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not bool(self.centers_ready.item()):
            return torch.zeros(stats.shape[:2], device=stats.device, dtype=stats.dtype)
        z = F.normalize(stats, dim=-1, eps=1e-6)
        long_centers = F.normalize(self.long_centers, dim=-1, eps=1e-6)
        short_centers = F.normalize(self.short_centers, dim=-1, eps=1e-6)
        temp = F.softplus(self.temperature).clamp_min(1e-3)
        long_score = torch.logsumexp(torch.einsum("bnd,kd->bnk", z, long_centers) / temp, dim=-1)
        short_score = torch.logsumexp(torch.einsum("bnd,kd->bnk", z, short_centers) / temp, dim=-1)
        score = self.scale * (long_score - short_score)
        return torch.where(valid, score, torch.zeros_like(score))


class ExtremeSalienceModulator(nn.Module):
    """Predict high-absolute-return candidates and reshape score amplitude.

    The direction head decides long/short. This branch only learns which stocks
    deserve larger score magnitude within the same trading day, addressing the
    common case where RankIC is stronger than Pearson IC.
    """

    def __init__(self, d_model: int, risk_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        width = max(16, hidden_dim // 2)
        self.head = nn.Sequential(
            RMSNorm(d_model + risk_dim),
            nn.Linear(d_model + risk_dim, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        self.scale_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, pred: torch.Tensor, h: torch.Tensor, risk_feat: torch.Tensor, valid: torch.Tensor):
        logits = self.head(torch.cat([h, risk_feat], dim=-1)).squeeze(-1)
        salience = torch.sigmoid(logits)
        valid_f = valid.to(pred.dtype)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        day_mean = (salience * valid_f).sum(dim=1, keepdim=True) / count
        centered = (salience - day_mean) * valid_f
        scale = 0.5 * torch.sigmoid(self.scale_logit)
        modulated = pred * (1.0 + scale * centered)
        return torch.where(valid, modulated, pred), logits


class ExtremeDirectionHead(nn.Module):
    """Specialized top/bottom direction residual for high-variance days."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        width = max(16, hidden_dim // 2)
        self.head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 3),
        )
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, valid: torch.Tensor):
        logits = self.head(h)
        score = self.scale * (logits[..., 2] - logits[..., 0])
        return torch.where(valid, score, torch.zeros_like(score)), logits


class DriftConditionedSignAdapter(nn.Module):
    """Align drift-prone factor signs with a dual-index regime adapter.

    Train-only era ICs identify temporal-stat features whose absolute signal is
    useful but whose sign is unstable. Stable features stay on the invariant
    path; unstable features are softly sign-aligned and can flip under market
    state through a low-rank regime basis.
    """

    def __init__(self, stat_dim: int, d_model: int, hidden_dim: int, n_basis: int = 4):
        super().__init__()
        self.stat_dim = int(stat_dim)
        self.n_basis = int(n_basis)
        self.regime_router = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.n_basis),
        )
        self.sign_basis = nn.Parameter(torch.randn(self.n_basis, self.stat_dim) * 0.02)
        self.regime_scale = nn.Parameter(torch.tensor(0.35))
        self.register_buffer("base_sign", torch.ones(self.stat_dim), persistent=True)
        self.register_buffer("drift_prior", torch.zeros(self.stat_dim), persistent=True)
        self.register_buffer("ready", torch.tensor(False), persistent=True)

    def set_priors(self, base_sign: torch.Tensor, drift_prior: torch.Tensor) -> None:
        if base_sign.numel() != self.stat_dim or drift_prior.numel() != self.stat_dim:
            raise ValueError(f"Expected stat_dim {self.stat_dim}")
        base_sign = base_sign.detach().to(self.base_sign.device, self.base_sign.dtype)
        drift_prior = drift_prior.detach().to(self.drift_prior.device, self.drift_prior.dtype)
        self.base_sign.copy_(torch.where(base_sign >= 0, torch.ones_like(base_sign), -torch.ones_like(base_sign)))
        self.drift_prior.copy_(drift_prior.clamp(0.0, 1.0))
        self.ready.copy_(torch.tensor(True, device=self.ready.device))

    def forward(self, stats: torch.Tensor, regime: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not bool(self.ready.item()):
            return stats
        weights = torch.softmax(self.regime_router(regime), dim=-1)
        delta = torch.einsum("bnk,kd->bnd", weights, self.sign_basis)
        base = self.base_sign.view(1, 1, -1)
        prior = self.drift_prior.view(1, 1, -1)
        adaptive_sign = torch.tanh(1.10 * base + self.regime_scale * delta)
        aligned = stats * adaptive_sign
        out = stats * (1.0 - prior) + aligned * prior
        return torch.where(valid.unsqueeze(-1), out, stats)


class TemporalPatternClusterHead(nn.Module):
    """MC-ANN-inspired soft attention over train-fitted temporal factor patterns."""

    def __init__(
        self,
        stat_dim: int,
        d_model: int,
        hidden_dim: int,
        n_clusters: int = 8,
        cluster_dim: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.stat_dim = int(stat_dim)
        self.n_clusters = int(n_clusters)
        self.cluster_dim = int(cluster_dim)
        projection = torch.randn(self.stat_dim, self.cluster_dim) / np.sqrt(float(self.stat_dim))
        self.register_buffer("projection", projection, persistent=True)
        self.register_buffer("centers", torch.zeros(self.n_clusters, self.cluster_dim), persistent=True)
        self.register_buffer("centers_ready", torch.tensor(False), persistent=True)
        self.cluster_embed = nn.Parameter(torch.randn(self.n_clusters, d_model) * 0.02)
        self.temperature = nn.Parameter(torch.tensor(0.70))
        self.scale = nn.Parameter(torch.tensor(0.08))
        self.scorer = nn.Sequential(
            RMSNorm(2 * d_model),
            nn.Linear(2 * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def set_centers(self, centers: torch.Tensor) -> None:
        if centers.shape != self.centers.shape:
            raise ValueError(f"Expected centers {tuple(self.centers.shape)}, got {tuple(centers.shape)}")
        self.centers.copy_(centers.detach().to(self.centers.device, self.centers.dtype))
        self.centers_ready.copy_(torch.tensor(True, device=self.centers_ready.device))

    def forward(self, stats: torch.Tensor, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not bool(self.centers_ready.item()):
            return torch.zeros(stats.shape[:2], device=stats.device, dtype=stats.dtype)
        z = torch.matmul(stats, self.projection)
        z = F.normalize(z, dim=-1, eps=1e-6)
        centers = F.normalize(self.centers, dim=-1, eps=1e-6)
        temp = F.softplus(self.temperature).clamp_min(1e-3)
        weights = torch.softmax(torch.einsum("bnd,kd->bnk", z, centers) / temp, dim=-1)
        context = torch.einsum("bnk,kd->bnd", weights, self.cluster_embed)
        score = self.scale * self.scorer(torch.cat([h, context], dim=-1)).squeeze(-1)
        return torch.where(valid, score, torch.zeros_like(score))


class TemporalLabelMemoryHead(nn.Module):
    """Train-fitted pattern-to-label memory over temporal factor states."""

    def __init__(self, stat_dim: int, n_clusters: int = 32, cluster_dim: int = 32):
        super().__init__()
        self.stat_dim = int(stat_dim)
        self.n_clusters = int(n_clusters)
        self.cluster_dim = int(cluster_dim)
        projection = torch.randn(self.stat_dim, self.cluster_dim) / np.sqrt(float(self.stat_dim))
        self.register_buffer("projection", projection, persistent=True)
        self.register_buffer("centers", torch.zeros(self.n_clusters, self.cluster_dim), persistent=True)
        self.register_buffer("values", torch.zeros(self.n_clusters), persistent=True)
        self.register_buffer("ready", torch.tensor(False), persistent=True)
        self.temperature = nn.Parameter(torch.tensor(0.70))
        self.scale = nn.Parameter(torch.tensor(0.12))

    def set_memory(self, centers: torch.Tensor, values: torch.Tensor) -> None:
        if centers.shape != self.centers.shape:
            raise ValueError(f"Expected centers {tuple(self.centers.shape)}, got {tuple(centers.shape)}")
        if values.numel() != self.n_clusters:
            raise ValueError(f"Expected {self.n_clusters} values, got {values.numel()}")
        self.centers.copy_(centers.detach().to(self.centers.device, self.centers.dtype))
        self.values.copy_(values.detach().to(self.values.device, self.values.dtype))
        self.ready.copy_(torch.tensor(True, device=self.ready.device))

    def forward(self, stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not bool(self.ready.item()):
            return torch.zeros(stats.shape[:2], device=stats.device, dtype=stats.dtype)
        z = torch.matmul(stats, self.projection)
        z = F.normalize(z, dim=-1, eps=1e-6)
        centers = F.normalize(self.centers, dim=-1, eps=1e-6)
        temp = F.softplus(self.temperature).clamp_min(1e-3)
        weights = torch.softmax(torch.einsum("bnd,kd->bnk", z, centers) / temp, dim=-1)
        score = self.scale * torch.einsum("bnk,k->bn", weights, self.values)
        return torch.where(valid, score, torch.zeros_like(score))


class RegimeLocalFactorMemory(nn.Module):
    """Train-only macro-neighborhood factor map.

    Each memory cell stores the average cross-sectional IC vector observed on
    train days with similar CSI300/CSI800 states. At inference, the current
    dual-index state retrieves a local factor map and applies it to the
    day's cross-sectionally normalized stock statistics.
    """

    def __init__(self, regime_dim: int, stat_dim: int, n_clusters: int = 32):
        super().__init__()
        self.regime_dim = int(regime_dim)
        self.stat_dim = int(stat_dim)
        self.n_clusters = int(n_clusters)
        self.register_buffer("centers", torch.zeros(self.n_clusters, self.regime_dim), persistent=True)
        self.register_buffer("factor_maps", torch.zeros(self.n_clusters, self.stat_dim), persistent=True)
        self.register_buffer("regime_mean", torch.zeros(self.regime_dim), persistent=True)
        self.register_buffer("regime_std", torch.ones(self.regime_dim), persistent=True)
        self.register_buffer("ready", torch.tensor(False), persistent=True)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.scale = nn.Parameter(torch.tensor(0.12))

    def set_memory(
        self,
        centers: torch.Tensor,
        factor_maps: torch.Tensor,
        regime_mean: torch.Tensor,
        regime_std: torch.Tensor,
    ) -> None:
        if centers.shape != self.centers.shape:
            raise ValueError(f"Expected centers {tuple(self.centers.shape)}, got {tuple(centers.shape)}")
        if factor_maps.shape != self.factor_maps.shape:
            raise ValueError(f"Expected maps {tuple(self.factor_maps.shape)}, got {tuple(factor_maps.shape)}")
        self.centers.copy_(centers.detach().to(self.centers.device, self.centers.dtype))
        self.factor_maps.copy_(factor_maps.detach().to(self.factor_maps.device, self.factor_maps.dtype))
        self.regime_mean.copy_(regime_mean.detach().to(self.regime_mean.device, self.regime_mean.dtype))
        self.regime_std.copy_(regime_std.detach().to(self.regime_std.device, self.regime_std.dtype).clamp_min(1e-4))
        self.ready.copy_(torch.tensor(True, device=self.ready.device))

    def forward(self, stats: torch.Tensor, regime_stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not bool(self.ready.item()):
            return torch.zeros(stats.shape[:2], device=stats.device, dtype=stats.dtype)
        regime = regime_stats.squeeze(1)
        regime = (regime - self.regime_mean.view(1, -1)) / self.regime_std.view(1, -1)
        dist = (regime[:, None, :] - self.centers[None, :, :]).pow(2).mean(dim=-1)
        temp = F.softplus(self.temperature).clamp_min(1e-3)
        weights = torch.softmax(-dist / temp, dim=-1)
        factor_map = torch.einsum("bk,kd->bd", weights, self.factor_maps)
        score = torch.einsum("bnd,bd->bn", stats, factor_map) / np.sqrt(float(self.stat_dim))
        score = self.scale * score
        return torch.where(valid, score, torch.zeros_like(score))


class StockIdentityGroupNeutralizer(nn.Module):
    """Latent sector-style neutralization from instrument identity embeddings."""

    def __init__(self, d_model: int, n_groups: int = 16):
        super().__init__()
        self.n_groups = int(n_groups)
        self.group_proj = nn.Linear(d_model, self.n_groups)
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, h: torch.Tensor, emb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.group_proj(emb), dim=-1)
        valid_f = valid.unsqueeze(-1).to(h.dtype)
        weights = weights * valid_f
        denom = weights.sum(dim=1).clamp_min(1e-6)
        group_common = torch.einsum("bng,bnd->bgd", weights, h) / denom.unsqueeze(-1)
        stock_common = torch.einsum("bng,bgd->bnd", weights, group_common)
        out = h - self.scale * stock_common
        return torch.where(valid.unsqueeze(-1), out, h)


class QuietMarketPeerContrastHead(nn.Module):
    """Low-volatility idiosyncratic alpha from latent peer-relative deviation."""

    def __init__(self, d_model: int, hidden_dim: int, n_groups: int = 24, dropout: float = 0.05):
        super().__init__()
        self.n_groups = int(n_groups)
        self.group_proj = nn.Linear(d_model, self.n_groups)
        width = max(16, hidden_dim // 2)
        self.score_head = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.08))
        self.register_buffer("quiet_threshold", torch.tensor(1.5), persistent=True)

    def set_threshold(self, threshold: float) -> None:
        self.quiet_threshold.copy_(torch.tensor(float(threshold), device=self.quiet_threshold.device))

    def forward(
        self,
        h: torch.Tensor,
        stock_emb: Optional[torch.Tensor],
        market_vol: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if stock_emb is None:
            return torch.zeros(h.shape[:2], device=h.device, dtype=h.dtype)

        weights = torch.softmax(self.group_proj(stock_emb), dim=-1)
        valid_f = valid.unsqueeze(-1).to(h.dtype)
        weights = weights * valid_f
        denom = weights.sum(dim=1).clamp_min(1e-6)
        group_common = torch.einsum("bng,bnd->bgd", weights, h) / denom.unsqueeze(-1)
        peer_common = torch.einsum("bng,bgd->bnd", weights, group_common)
        contrast = h - peer_common

        quiet_gate = torch.sigmoid(3.0 * (self.quiet_threshold.view(1, 1) - market_vol))
        score = self.scale * quiet_gate * self.score_head(contrast).squeeze(-1)
        return torch.where(valid, score, torch.zeros_like(score))


class BilinearRegimeAlphaHead(nn.Module):
    """Low-rank stock-state x market-state alpha interaction."""

    def __init__(self, d_model: int, rank: int = 16):
        super().__init__()
        self.rank = int(rank)
        self.stock_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, self.rank),
        )
        self.regime_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, self.rank),
        )
        self.scale = nn.Parameter(torch.tensor(0.08))

    def forward(self, h: torch.Tensor, regime: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        stock = self.stock_proj(h)
        market = self.regime_proj(regime)
        score = (stock * market).sum(dim=-1) / np.sqrt(float(self.rank))
        score = self.scale * score
        return torch.where(valid, score, torch.zeros_like(score))


class LowRankCommonNeutralizer(nn.Module):
    """Remove the dominant daily cross-sectional hidden factor before scoring."""

    def __init__(self, d_model: int, n_iter: int = 2):
        super().__init__()
        self.n_iter = max(1, int(n_iter))
        self.probe = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = nn.Parameter(torch.tensor(0.05))

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_f = valid.unsqueeze(-1).to(h.dtype)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        centered = h - (h * valid_f).sum(dim=1, keepdim=True) / count
        centered = centered * valid_f

        with torch.no_grad():
            q = F.normalize(self.probe, dim=0).view(1, -1).expand(h.shape[0], -1)
            h_detached = centered.detach()
            for _ in range(self.n_iter):
                exposure = torch.einsum("bnd,bd->bn", h_detached, q) * valid.to(h.dtype)
                q = torch.einsum("bnd,bn->bd", h_detached, exposure)
                q = F.normalize(q, dim=-1, eps=1e-6)

        exposure = torch.einsum("bnd,bd->bn", centered, q).unsqueeze(-1)
        common = exposure * q.unsqueeze(1)
        h = h - self.scale * common
        return torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))


class ExplicitRiskOrthogonalizer(nn.Module):
    """Masked Barra-style projection of hidden states on explicit risk factors."""

    def __init__(self, risk_dim: int, ridge: float = 1e-3):
        super().__init__()
        self.risk_dim = int(risk_dim)
        self.ridge = float(ridge)

    def forward(self, h: torch.Tensor, risk: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if risk.shape[:2] != h.shape[:2] or risk.shape[-1] != self.risk_dim:
            return h
        valid_f = valid.unsqueeze(-1).to(h.dtype)
        ones = torch.ones((*risk.shape[:2], 1), device=risk.device, dtype=risk.dtype)
        x = torch.cat([ones, risk.to(dtype=h.dtype)], dim=-1)
        x = torch.where(valid.unsqueeze(-1), torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x))
        h_clean = torch.where(valid.unsqueeze(-1), torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(h))

        xtx = torch.einsum("bnr,bns->brs", x, x)
        eye = torch.eye(xtx.shape[-1], device=h.device, dtype=h.dtype).unsqueeze(0)
        xtx = xtx + self.ridge * eye
        xth = torch.einsum("bnr,bnd->brd", x, h_clean)
        beta = torch.linalg.solve(xtx, xth)
        projected = torch.einsum("bnr,brd->bnd", x, beta)
        neutral = h - projected
        return torch.where(valid.unsqueeze(-1), neutral, torch.zeros_like(neutral))


class FastFIRMBlock(nn.Module):
    """One cheap feature mixer with market-conditioned idiosyncratic gating."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.gate_proj = nn.Linear(d_model, d_model)
        nn.init.constant_(self.gate_proj.bias, -0.25)
        self.res_scale = nn.Parameter(torch.tensor(0.12))

    def forward(self, x: torch.Tensor, regime: torch.Tensor, valid: torch.Tensor, shift_gate: torch.Tensor) -> torch.Tensor:
        delta = self.ffn(self.norm(x))
        valid_f = valid.unsqueeze(-1).to(delta.dtype)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        common = (delta * valid_f).sum(dim=1, keepdim=True) / count
        idio = delta - common
        gate = torch.sigmoid(self.gate_proj(regime)) * (1.0 + 0.25 * shift_gate)
        y = x + self.res_scale * (common + gate * idio)
        return torch.where(valid.unsqueeze(-1), y, x)


class RankPreservingTailShapeGuard(nn.Module):
    """Monotone day-level score shaper for RankIC-to-IC mismatch.

    The clean core can learn a usable ordering before it learns stable tail
    amplitudes. This guard compresses noisy score extremes with a learnable
    monotone map, then re-normalizes cross-sectionally, so rank order is
    preserved while Pearson IC has a less brittle score shape.
    """

    def __init__(self):
        super().__init__()
        self.clip_logit = nn.Parameter(torch.tensor(0.0))
        self.mix_logit = nn.Parameter(torch.tensor(-0.50))

    def forward(self, pred: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        z = _masked_robust_scale(pred, valid)
        clip = 1.25 + 2.25 * torch.sigmoid(self.clip_logit)
        clipped = clip * torch.tanh(z / clip)
        clipped = _masked_robust_scale(clipped, valid)
        mix = torch.sigmoid(self.mix_logit)
        return _masked_robust_scale((1.0 - mix) * z + mix * clipped, valid)


class BipolarEvidenceMixer(nn.Module):
    """Odd/even factor-stat mixer for drifting financial factor signs."""

    def __init__(self, stat_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(stat_dim)
        self.signed = nn.Linear(stat_dim, d_model)
        self.magnitude = nn.Linear(stat_dim, d_model)
        self.abs_scale = nn.Parameter(torch.tensor(0.10))
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.last_signed: Optional[torch.Tensor] = None
        self.last_magnitude: Optional[torch.Tensor] = None
        self.register_buffer("signed_prior", torch.ones(stat_dim), persistent=True)
        self.register_buffer("magnitude_prior", torch.ones(stat_dim), persistent=True)

    def set_stability_priors(self, signed_prior: torch.Tensor, magnitude_prior: torch.Tensor) -> None:
        if signed_prior.numel() != self.signed_prior.numel() or magnitude_prior.numel() != self.magnitude_prior.numel():
            raise ValueError("Bipolar stability prior dimension mismatch")
        self.signed_prior.copy_(signed_prior.detach().to(self.signed_prior.device, self.signed_prior.dtype).clamp(0.05, 2.0))
        self.magnitude_prior.copy_(magnitude_prior.detach().to(self.magnitude_prior.device, self.magnitude_prior.dtype).clamp(0.05, 2.0))

    def forward(self, stats: torch.Tensor, regime: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.norm(stats)
        signed_h = self.signed(z * self.signed_prior.view(1, 1, -1))
        magnitude_h = self.magnitude(z.abs() * self.magnitude_prior.view(1, 1, -1))
        self.last_signed = self.dropout(self.act(signed_h))
        self.last_magnitude = self.dropout(self.act(magnitude_h))
        h = signed_h + self.abs_scale * magnitude_h
        return self.dropout(self.act(h))


class CleanDualIndexRegimeEncoder(nn.Module):
    """Minimal dual-index encoder for CSI300 plus target-index state.

    It keeps only the pieces that are used by the clean FIRM core: a base
    market regime, a signed/absolute index-shift residual, expert weights, and
    a hidden residual gate. No dead feature bank or disabled heads are created.
    """

    def __init__(self, index_stat_dim: int, d_model: int, n_experts: int):
        super().__init__()
        self.index_stat_dim = int(index_stat_dim)
        self.n_experts = int(n_experts)
        base_dim = self.index_stat_dim * 2
        shift_dim = self.index_stat_dim * 2
        hidden = max(32, int(d_model))

        self.base_regime = nn.Sequential(
            nn.Linear(base_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        self.shift_regime = nn.Sequential(
            nn.Linear(shift_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )
        self.expert = nn.Sequential(
            nn.Linear(base_dim + shift_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.n_experts),
        )
        self.shift_gate = nn.Sequential(
            nn.Linear(shift_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
            nn.Tanh(),
        )
        self.shift_scale = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.shift_regime[-1].weight)
        nn.init.zeros_(self.shift_regime[-1].bias)

    def forward(
        self,
        csi300_stats: torch.Tensor,
        target_stats: torch.Tensor,
        primary_stats: torch.Tensor,
        spillover_stats: torch.Tensor,
    ):
        base_stats = torch.cat([csi300_stats, target_stats], dim=-1)
        signed_shift = primary_stats - spillover_stats
        shift_stats = torch.cat([signed_shift, signed_shift.abs()], dim=-1)
        regime = self.base_regime(base_stats) + self.shift_scale * self.shift_regime(shift_stats)
        expert_weight = torch.softmax(self.expert(torch.cat([base_stats, shift_stats], dim=-1)), dim=-1)
        shift_gate = self.shift_gate(shift_stats)
        return regime, expert_weight, shift_gate


class DualIndexRelativeStatGate(nn.Module):
    """Microstructure-aware gate over temporal statistic families.

    The old version only read the target-index minus CSI300 shift. This gate
    keeps that spillover signal, but the dominant inputs are absolute daily
    market-state proxies: upper/lower limit pressure, intraday range,
    liquidity-change stress, and realized cross-sectional volatility.
    """

    def __init__(self, index_stat_dim: int, stat_multiplier: int, hidden_dim: int, micro_dim: int = 7):
        super().__init__()
        self.stat_multiplier = int(stat_multiplier)
        self.micro_dim = int(micro_dim)
        hidden = max(16, int(hidden_dim))
        self.encoder = nn.Sequential(
            RMSNorm(index_stat_dim * 2 + self.micro_dim),
            nn.Linear(index_stat_dim * 2 + self.micro_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.stat_multiplier),
        )
        self.scale = nn.Parameter(torch.tensor(0.12))
        nn.init.normal_(self.encoder[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.encoder[-1].bias)

    @staticmethod
    def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_f = valid.to(x.dtype)
        return (x * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _masked_median(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for day_idx in range(x.shape[0]):
            idx = torch.nonzero(valid[day_idx], as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                out[day_idx] = x[day_idx, idx].median()
        return out

    @classmethod
    def _microstructure_features(cls, stock: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        d_feat = stock.shape[-1]
        last = stock[:, :, -1, :]
        prev = stock[:, :, -2, :] if stock.shape[-2] > 1 else stock[:, :, 0, :]
        ret_proxy = last[..., 0] if d_feat > 0 else (last - prev).mean(dim=-1)
        if d_feat > 1:
            intraday_range = last[..., 1].abs()
        else:
            intraday_range = (last - prev).abs().mean(dim=-1)
        realized_vol = stock.std(dim=-2, unbiased=False).mean(dim=-1)
        liquidity = FIRMMLPNetwork._volume_like_proxy(stock)
        liquidity_change = liquidity[..., -1] - liquidity[..., 0]

        upper_pressure = cls._masked_mean(torch.sigmoid(4.0 * (ret_proxy - 2.0)), valid)
        lower_pressure = cls._masked_mean(torch.sigmoid(4.0 * (-ret_proxy - 2.0)), valid)
        limit_imbalance = upper_pressure - lower_pressure
        range_level = cls._masked_median(intraday_range, valid)
        vol_level = cls._masked_median(realized_vol, valid)
        liquidity_stress = cls._masked_median(-liquidity_change, valid)
        liquidity_drought = cls._masked_mean(torch.sigmoid(-liquidity[..., -1]), valid)
        return torch.stack(
            [
                upper_pressure,
                lower_pressure,
                limit_imbalance,
                range_level,
                vol_level,
                liquidity_stress,
                liquidity_drought,
            ],
            dim=-1,
        )

    def forward(
        self,
        stock_stats: torch.Tensor,
        primary_stats: torch.Tensor,
        spillover_stats: torch.Tensor,
        stock: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if stock_stats.shape[-1] % self.stat_multiplier != 0:
            return stock_stats
        d_feat = stock_stats.shape[-1] // self.stat_multiplier
        shift = primary_stats - spillover_stats
        shift_feat = torch.cat([shift, shift.abs()], dim=-1)
        if stock is not None and valid is not None:
            micro_feat = self._microstructure_features(stock, valid)
        else:
            micro_feat = torch.zeros(shift_feat.shape[0], self.micro_dim, device=shift_feat.device, dtype=shift_feat.dtype)
        if shift_feat.dim() == 3:
            micro_feat = micro_feat.unsqueeze(1)
        gate_input = torch.cat([shift_feat, micro_feat.to(device=shift_feat.device, dtype=shift_feat.dtype)], dim=-1)
        gate = 1.0 + self.scale * torch.tanh(self.encoder(gate_input))
        gated = stock_stats.view(*stock_stats.shape[:-1], self.stat_multiplier, d_feat)
        gated = gated * gate.view(gate.shape[0], 1, self.stat_multiplier, 1)
        return gated.reshape_as(stock_stats)


class CrossSectionalStatGate(nn.Module):
    """Endogenous market-state gate over temporal statistic families.

    Instead of asking external macro features to explain every sign flip, this
    module reads the day's own cross-sectional factor distribution. Dispersion,
    skew, and tail intensity are cheap proxies for crowded or shock-like states
    where last/mean/trend/vol evidence should not have the same reliability.
    """

    def __init__(self, stat_multiplier: int, hidden_dim: int):
        super().__init__()
        self.stat_multiplier = int(stat_multiplier)
        in_dim = self.stat_multiplier * 4
        hidden = max(16, int(hidden_dim))
        self.encoder = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.stat_multiplier),
        )
        self.scale = nn.Parameter(torch.tensor(0.08))
        nn.init.normal_(self.encoder[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, stock_stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if stock_stats.shape[-1] % self.stat_multiplier != 0:
            return stock_stats
        d_feat = stock_stats.shape[-1] // self.stat_multiplier
        view = stock_stats.view(*stock_stats.shape[:-1], self.stat_multiplier, d_feat)
        valid_f = valid[:, :, None, None].to(view.dtype)
        denom = (valid_f.sum(dim=1, keepdim=True) * float(d_feat)).clamp_min(1.0)
        mean = (view * valid_f).sum(dim=(1, 3)) / denom.squeeze(1).squeeze(-1)
        centered = (view - mean[:, None, :, None]) * valid_f
        var = centered.pow(2).sum(dim=(1, 3)) / denom.squeeze(1).squeeze(-1)
        std = var.clamp_min(1e-6).sqrt()
        z = centered / std[:, None, :, None].clamp_min(1e-6)
        skew = z.clamp(-6.0, 6.0).pow(3).sum(dim=(1, 3)) / denom.squeeze(1).squeeze(-1)
        tail = z.abs().clamp_max(6.0).sum(dim=(1, 3)) / denom.squeeze(1).squeeze(-1)
        summary = torch.cat([mean.abs(), torch.log1p(std), skew, tail], dim=-1)
        gate = 1.0 + self.scale * torch.tanh(self.encoder(summary))
        gated = view * gate.view(gate.shape[0], 1, self.stat_multiplier, 1)
        return gated.reshape_as(stock_stats)


class TemporalViewLinearSkip(nn.Module):
    """Low-variance linear alpha skip over fixed temporal statistic views."""

    def __init__(self, d_feat: int, stat_multiplier: int):
        super().__init__()
        self.d_feat = int(d_feat)
        self.stat_multiplier = int(stat_multiplier)
        self.norms = nn.ModuleList([RMSNorm(self.d_feat) for _ in range(self.stat_multiplier)])
        self.heads = nn.ModuleList([nn.Linear(self.d_feat, 1, bias=False) for _ in range(self.stat_multiplier)])
        self.view_logits = nn.Parameter(torch.zeros(self.stat_multiplier))

    def forward(self, stock_stats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if stock_stats.shape[-1] != self.d_feat * self.stat_multiplier:
            return torch.zeros(stock_stats.shape[:2], device=stock_stats.device, dtype=stock_stats.dtype)
        view = stock_stats.view(*stock_stats.shape[:-1], self.stat_multiplier, self.d_feat)
        scores = []
        for view_id, (norm, head) in enumerate(zip(self.norms, self.heads)):
            score = head(norm(view[:, :, view_id, :])).squeeze(-1)
            scores.append(_masked_robust_scale(score, valid))
        stacked = torch.stack(scores, dim=-1)
        weights = torch.softmax(self.view_logits, dim=0).view(1, 1, -1)
        return _masked_robust_scale((stacked * weights).sum(dim=-1), valid)


class FIRMMLPNetwork(nn.Module):
    """Clean Factor-Idiosyncratic Regime MLP for daily alpha scoring.

    This is the cleaned runtime architecture after removing failed experiment
    branches from the parameter/RNG path. It intentionally keeps a narrow core:
    shared temporal filters, dual-index regime conditioning, common/idiosyncratic
    MLP residuals, optional hashed stock identity, and optional salience shaping.
    """

    def __init__(
        self,
        d_feat: int,
        d_model: int,
        seq_len: int = 8,
        n_blocks: int = 1,
        hidden_dim: int = 64,
        dropout: float = 0.05,
        factor_dropout: float = 0.0,
        universe: Optional[str] = None,
        use_single_index: bool = False,
        use_stock_only: bool = False,
        use_quantile_calibration: bool = False,
        use_shift_invariant_stats: bool = False,
        use_regime_forgetting: bool = False,
        use_mc_clusters: bool = False,
        use_sde_gate: bool = False,
        use_dift: bool = False,
        use_proto_alpha: bool = False,
        use_alpha_memory: bool = False,
        use_salience_head: bool = True,
        use_sign_adapter: bool = False,
        use_pattern_clusters: bool = False,
        use_label_memory: bool = False,
        use_regime_factor_memory: bool = False,
        use_stock_embedding: bool = True,
        use_bipolar_evidence: bool = True,
        use_shock_filter: bool = True,
        use_fixed_temporal_filters: bool = False,
        use_dual_index_stat_gate: bool = True,
        use_cross_section_stat_gate: bool = False,
        use_drift_sign_augmentation: bool = False,
        use_temporal_view_skip: bool = False,
        use_fredn_micro_mixer: bool = False,
        use_bipolar_agreement_gate: bool = False,
        use_extreme_direction_head: bool = False,
        use_magnitude_hidden_boost: bool = False,
        use_even_residual: bool = False,
        use_stability_routing: bool = False,
        use_stock_reliability_gate: bool = False,
        use_shape_guard: bool = False,
        use_risk_orthogonalization: bool = True,
        use_feature_adaptive_temporal: bool = False,
        use_quiet_peer_contrast: bool = False,
        use_bilinear_regime_alpha: bool = False,
        stock_hash_buckets: int = 2048,
        era_adv_n_eras: int = 4,
    ):
        super().__init__()
        self.d_feat = int(d_feat)
        self.d_model = int(d_model)
        self.seq_len = int(seq_len)
        self.factor_dropout = float(factor_dropout)
        self.universe = (universe or "csi500").lower()
        self.use_single_index = bool(use_single_index and self.universe == "csi300")
        self.use_stock_only = bool(use_stock_only)
        self.use_quantile_calibration = bool(use_quantile_calibration)
        self.use_shift_invariant_stats = False
        self.use_regime_forgetting = bool(use_regime_forgetting)
        self.use_alpha_memory = bool(use_alpha_memory)
        self.use_salience_head = bool(use_salience_head)
        self.use_stock_embedding = bool(use_stock_embedding)
        self.use_bipolar_evidence = bool(use_bipolar_evidence)
        self.use_shock_filter = bool(use_shock_filter)
        self.use_fixed_temporal_filters = bool(use_fixed_temporal_filters)
        self.use_dual_index_stat_gate = bool(use_dual_index_stat_gate)
        self.use_cross_section_stat_gate = bool(use_cross_section_stat_gate)
        self.use_drift_sign_augmentation = bool(use_drift_sign_augmentation)
        self.use_temporal_view_skip = bool(use_temporal_view_skip)
        self.use_fredn_micro_mixer = bool(use_fredn_micro_mixer)
        self.use_bipolar_agreement_gate = bool(use_bipolar_agreement_gate and use_bipolar_evidence)
        self.use_extreme_direction_head = bool(use_extreme_direction_head)
        self.use_magnitude_hidden_boost = bool(use_magnitude_hidden_boost and use_bipolar_evidence)
        self.use_even_residual = bool(use_even_residual and use_bipolar_evidence)
        self.use_stability_routing = bool(use_stability_routing and use_bipolar_evidence)
        self.use_stock_reliability_gate = bool(use_stock_reliability_gate and use_stock_embedding and use_bipolar_evidence)
        self.use_shape_guard = bool(use_shape_guard)
        self.use_risk_orthogonalization = bool(use_risk_orthogonalization)
        self.stock_hash_buckets = max(16, int(stock_hash_buckets))
        self.index_dim = 21
        self.d_macro = 0 if self.use_stock_only else (21 if self.use_single_index else 42)
        self.n_experts = 4

        unsupported_flags = {
            "shift_invariant_stats": use_shift_invariant_stats,
            "mc_clusters": use_mc_clusters,
            "sde_gate": use_sde_gate,
            "dift": use_dift,
            "proto_alpha": use_proto_alpha,
            "sign_adapter": use_sign_adapter,
            "pattern_clusters": use_pattern_clusters,
            "label_memory": use_label_memory,
            "regime_factor_memory": use_regime_factor_memory,
            "feature_adaptive_temporal": use_feature_adaptive_temporal,
            "quiet_peer_contrast": use_quiet_peer_contrast,
            "bilinear_regime_alpha": use_bilinear_regime_alpha,
        }
        self.disabled_legacy_flags = tuple(k for k, v in unsupported_flags.items() if bool(v))

        self.temporal = ShockTemporalFilterBank(self.seq_len) if self.use_shock_filter else TemporalFilterBank(self.seq_len, num_filters=3)
        self.index_temporal = self.temporal
        if self.use_fixed_temporal_filters:
            self.temporal.filters.requires_grad_(False)
        self.regime_forgetting = RegimeConditionedForgetting(self.seq_len) if self.use_regime_forgetting else None
        stat_dim = self.d_feat * self.temporal.out_multiplier
        index_stat_dim = self.index_dim * self.index_temporal.out_multiplier
        self.dual_index_stat_gate = (
            DualIndexRelativeStatGate(index_stat_dim, self.temporal.out_multiplier, hidden_dim)
            if self.use_dual_index_stat_gate
            else None
        )
        self.cross_section_stat_gate = (
            CrossSectionalStatGate(self.temporal.out_multiplier, hidden_dim)
            if self.use_cross_section_stat_gate
            else None
        )
        self.temporal_view_skip = (
            TemporalViewLinearSkip(self.d_feat, self.temporal.out_multiplier)
            if self.use_temporal_view_skip
            else None
        )
        self.temporal_view_skip_scale = nn.Parameter(torch.tensor(0.12)) if self.use_temporal_view_skip else None
        self.alpha_memory = TrainFittedAlphaMemoryHead(stat_dim, n_proto=6) if self.use_alpha_memory else None
        self.fredn_mixer = (
            FreDNMicroMixer(self.d_feat, self.d_model, hidden_dim, dropout)
            if self.use_fredn_micro_mixer
            else None
        )
        self.fredn_scale = nn.Parameter(torch.tensor(0.08)) if self.use_fredn_micro_mixer else None
        self.bipolar_agreement_scale = nn.Parameter(torch.tensor(0.12)) if self.use_bipolar_agreement_gate else None
        self.magnitude_hidden_scale = nn.Parameter(torch.tensor(0.10)) if self.use_magnitude_hidden_boost else None

        self.stock_proj = (
            BipolarEvidenceMixer(stat_dim, self.d_model, dropout)
            if self.use_bipolar_evidence
            else nn.Sequential(
                nn.Linear(stat_dim, self.d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
        )
        self.stock_embedding = nn.Embedding(self.stock_hash_buckets, self.d_model) if self.use_stock_embedding else None
        self.stock_embed_norm = RMSNorm(self.d_model) if self.use_stock_embedding else None
        self.stock_embed_scale = nn.Parameter(torch.tensor(0.05)) if self.use_stock_embedding else None
        self.stock_reliability = nn.Embedding(self.stock_hash_buckets, 1) if self.use_stock_reliability_gate else None
        self.stock_reliability_scale = nn.Parameter(torch.tensor(0.08)) if self.use_stock_reliability_gate else None
        if self.stock_reliability is not None:
            nn.init.zeros_(self.stock_reliability.weight)

        self.regime_encoder = CleanDualIndexRegimeEncoder(
            index_stat_dim=index_stat_dim,
            d_model=self.d_model,
            n_experts=self.n_experts,
        )
        self.blocks = nn.ModuleList(
            [FastFIRMBlock(self.d_model, hidden_dim, dropout) for _ in range(max(1, int(n_blocks)))]
        )
        self.risk_orthogonalizer = ExplicitRiskOrthogonalizer(risk_dim=4) if self.use_risk_orthogonalization else None
        self.out_norm = RMSNorm(self.d_model)
        width = max(16, self.d_model // 2)
        self.base_head = nn.Sequential(
            RMSNorm(self.d_model),
            nn.Linear(self.d_model, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(self.d_model, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, self.n_experts),
        )
        self.regime_residual_scale = nn.Parameter(torch.tensor(0.20))
        self.even_head = (
            nn.Sequential(
                RMSNorm(self.d_model),
                nn.Linear(self.d_model, width),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width, 1),
            )
            if self.use_even_residual
            else None
        )
        self.even_residual_scale = nn.Parameter(torch.tensor(0.08)) if self.use_even_residual else None
        self.salience_head = (
            ExtremeSalienceModulator(
                d_model=self.d_model,
                risk_dim=4,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            if self.use_salience_head
            else None
        )
        self.extreme_direction_head = (
            ExtremeDirectionHead(self.d_model, hidden_dim, dropout)
            if self.use_extreme_direction_head
            else None
        )
        self.shape_guard = RankPreservingTailShapeGuard() if self.use_shape_guard else None

        self.era_logits: Optional[torch.Tensor] = None
        self.salience_logits: Optional[torch.Tensor] = None
        self.extreme_direction_logits: Optional[torch.Tensor] = None
        self.base_pred: Optional[torch.Tensor] = None
        self.last_aux: Dict[str, float] = {}
        self.register_buffer("calibration_values", torch.empty(0), persistent=True)
        self.register_buffer("feature_prior", torch.ones(stat_dim), persistent=True)
        self.register_buffer("drift_prior", torch.zeros(stat_dim), persistent=True)

    def _factor_subspace_dropout(self, stats: torch.Tensor) -> torch.Tensor:
        if not self.training or self.factor_dropout <= 0.0:
            return stats
        if stats.shape[-1] % self.d_feat != 0:
            return stats
        p = min(max(self.factor_dropout, 0.0), 0.8)
        multiplier = stats.shape[-1] // self.d_feat
        view = stats.view(*stats.shape[:-1], multiplier, self.d_feat)
        keep = torch.empty((*stats.shape[:2], 1, self.d_feat), device=stats.device, dtype=stats.dtype)
        keep = keep.bernoulli_(1.0 - p) / max(1.0 - p, 1e-6)
        dropped = view * keep
        return dropped.reshape_as(stats)

    def _drift_sign_augmentation(self, stats: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.use_drift_sign_augmentation:
            return stats
        if self.drift_prior.numel() != stats.shape[-1]:
            return stats
        prob = (0.35 * self.drift_prior).to(device=stats.device, dtype=stats.dtype).clamp(0.0, 0.45)
        if float(prob.max().detach().cpu()) <= 1e-6:
            return stats
        flip = torch.rand_like(stats) < prob.view(1, 1, -1)
        sign = torch.where(flip, -torch.ones_like(stats), torch.ones_like(stats))
        return stats * sign

    def set_calibration_values(self, values: torch.Tensor) -> None:
        self.calibration_values = values.detach().to(next(self.parameters()).device)

    def set_feature_prior(self, values: torch.Tensor) -> None:
        if values.numel() != self.feature_prior.numel():
            raise ValueError(f"Expected feature prior dim {self.feature_prior.numel()}, got {values.numel()}")
        values = values.detach().to(device=self.feature_prior.device, dtype=self.feature_prior.dtype)
        self.feature_prior.copy_(values.clamp_min(1e-4))

    def set_drift_prior(self, values: torch.Tensor) -> None:
        if values.numel() != self.drift_prior.numel():
            raise ValueError(f"Expected drift prior dim {self.drift_prior.numel()}, got {values.numel()}")
        values = values.detach().to(device=self.drift_prior.device, dtype=self.drift_prior.dtype)
        self.drift_prior.copy_(values.clamp(0.0, 2.0))

    def set_bipolar_stability_priors(self, signed_prior: torch.Tensor, magnitude_prior: torch.Tensor) -> None:
        if not hasattr(self.stock_proj, "set_stability_priors"):
            return
        self.stock_proj.set_stability_priors(signed_prior, magnitude_prior)

    def _select_dual_index(self, x: torch.Tensor):
        if self.d_macro == 0:
            zeros = x.new_zeros((*x.shape[:-1], self.index_dim))
            if x.dim() == 4:
                return zeros[:, :1], zeros[:, :1], zeros[:, :1], zeros[:, :1]
            return zeros[:1], zeros[:1], zeros[:1], zeros[:1]

        macro = x[..., self.d_feat : self.d_feat + self.d_macro]
        if macro.shape[-1] < self.d_macro:
            raise ValueError(f"Expected at least {self.d_macro} macro dims, got {macro.shape[-1]}")

        csi300 = macro[..., : self.index_dim]
        if self.use_single_index:
            target_index = torch.zeros_like(csi300)
        else:
            target_index = macro[..., self.index_dim : 2 * self.index_dim]

        if self.universe in {"csi500", "csi800", "xsi500"}:
            primary, spillover = target_index, csi300
        else:
            primary, spillover = csi300, target_index

        if x.dim() == 4:
            return csi300[:, :1], target_index[:, :1], primary[:, :1], spillover[:, :1]
        return csi300[:1], target_index[:1], primary[:1], spillover[:1]

    @staticmethod
    def _risk_features(stock: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        stock_drift = stock[..., -1, :] - stock[..., 0, :]
        stock_diffusion = stock.std(dim=-2, unbiased=False).clamp_min(1e-4)
        stock_snr = torch.log1p(stock_drift.abs() / stock_diffusion)
        risk_feat = torch.stack(
            [
                stock_drift.abs().mean(dim=-1),
                stock_diffusion.mean(dim=-1),
                stock_snr.mean(dim=-1),
                stock.abs().amax(dim=(-2, -1)),
            ],
            dim=-1,
        )
        return _masked_feature_rank_normal(risk_feat, valid)

    @staticmethod
    def _volume_like_proxy(stock: torch.Tensor) -> torch.Tensor:
        d_feat = stock.shape[-1]
        slices = []
        if d_feat >= 39:
            for start in range(9, d_feat, 30):
                end = min(start + 30, d_feat)
                if end - start >= 6:
                    slices.append(stock[..., end - 6 : end].mean(dim=-1))
        if not slices:
            width = min(6, d_feat)
            slices.append(stock[..., d_feat - width : d_feat].mean(dim=-1))
        return torch.stack(slices, dim=-1).mean(dim=-1)

    def _explicit_risk_factors(self, stock: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        d_feat = stock.shape[-1]
        if d_feat > 12:
            level = stock[..., 9 : min(13, d_feat)].mean(dim=-1)
        else:
            level = stock[..., : min(4, d_feat)].mean(dim=-1)
        volume_like = self._volume_like_proxy(stock)

        log_size_proxy = torch.sign(level[..., -1]) * torch.log1p(level[..., -1].abs())
        turnover_proxy = volume_like[..., -1]
        turnover_change = volume_like[..., -1] - volume_like[..., 0]
        realized_vol = stock.std(dim=-2, unbiased=False).mean(dim=-1)
        risk = torch.stack([log_size_proxy, turnover_proxy, turnover_change, realized_vol], dim=-1)
        return _masked_feature_rank_normal(risk, valid)

    def forward(
        self,
        x: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        instrument_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.era_logits = None
        self.salience_logits = None
        self.extreme_direction_logits = None
        self.base_pred = None

        squeeze_batch = False
        if x.dim() == 3:
            x = x.unsqueeze(0)
            squeeze_batch = True
            if valid is not None and valid.dim() == 1:
                valid = valid.unsqueeze(0)
            if instrument_id is not None and instrument_id.dim() == 1:
                instrument_id = instrument_id.unsqueeze(0)
        if x.dim() != 4:
            raise ValueError(f"Expected [N,T,F] or [B,N,T,F], got {tuple(x.shape)}")
        if x.shape[2] != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {x.shape[2]}")
        if x.shape[-1] < self.d_feat + self.d_macro:
            raise ValueError(f"Expected at least {self.d_feat + self.d_macro} features, got {x.shape[-1]}")
        if valid is None:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)

        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        stock = x[..., : self.d_feat]
        csi300_index, target_index, primary_index, spillover_index = self._select_dual_index(x)
        if self.regime_forgetting is not None:
            stock = self.regime_forgetting(stock, primary_index, spillover_index)

        risk_feat = self._risk_features(stock, valid)
        risk_exposure = self._explicit_risk_factors(stock, valid)
        stock_stats = self.temporal(stock)
        if self.cross_section_stat_gate is not None:
            stock_stats = self.cross_section_stat_gate(stock_stats, valid)
        skip_stats = stock_stats
        stock_stats = self._factor_subspace_dropout(stock_stats)
        stock_stats = self._drift_sign_augmentation(stock_stats)

        csi300_stats = self.index_temporal(csi300_index)
        target_stats = self.index_temporal(target_index)
        primary_stats = self.index_temporal(primary_index)
        spillover_stats = self.index_temporal(spillover_index)
        regime, expert_weight, shift_gate = self.regime_encoder(
            csi300_stats,
            target_stats,
            primary_stats,
            spillover_stats,
        )
        if self.dual_index_stat_gate is not None:
            stock_stats = self.dual_index_stat_gate(stock_stats, primary_stats, spillover_stats, stock, valid)

        if self.use_bipolar_evidence:
            h = self.stock_proj(stock_stats, regime)
        else:
            h = self.stock_proj(stock_stats)
        if self.use_magnitude_hidden_boost and hasattr(self.stock_proj, "last_magnitude"):
            magnitude_h = self.stock_proj.last_magnitude
            if magnitude_h is not None:
                h = h + self.magnitude_hidden_scale * magnitude_h
        if self.fredn_mixer is not None:
            h = h + self.fredn_scale * self.fredn_mixer(stock)
        if self.use_stock_embedding and instrument_id is not None and self.stock_embedding is not None:
            instrument_id = instrument_id.to(device=x.device, dtype=torch.long) % self.stock_hash_buckets
            stock_emb = self.stock_embed_norm(self.stock_embedding(instrument_id))
            if self.stock_reliability is not None and hasattr(self.stock_proj, "last_magnitude"):
                magnitude_h = self.stock_proj.last_magnitude
                if magnitude_h is not None:
                    reliability = torch.tanh(self.stock_reliability(instrument_id))
                    h = h + self.stock_reliability_scale * reliability * magnitude_h
            h = h + self.stock_embed_scale * stock_emb

        valid_f = valid.unsqueeze(-1).to(h.dtype)
        count = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        if self.risk_orthogonalizer is not None:
            h = self.risk_orthogonalizer(h, risk_exposure, valid)
        for block in self.blocks:
            h = block(h, regime, valid, shift_gate)
        if self.risk_orthogonalizer is not None:
            h = self.risk_orthogonalizer(h, risk_exposure, valid)
        h = torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))
        h = h - (h * valid_f).sum(dim=1, keepdim=True) / count

        h_out = self.out_norm(h)
        base_pred = self.base_head(h_out).squeeze(-1)
        self.base_pred = _score_cross_section_transform(base_pred, valid, self.training)
        expert_pred = self.head(h_out)
        regime_residual = (expert_pred * expert_weight).sum(dim=-1)
        pred = self.base_pred + self.regime_residual_scale * regime_residual
        if self.temporal_view_skip is not None:
            pred = pred + self.temporal_view_skip_scale * self.temporal_view_skip(skip_stats, valid)
        if self.alpha_memory is not None:
            memory_stats = _masked_feature_robust_scale(skip_stats, valid)
            pred = pred + self.alpha_memory(memory_stats, valid)
        if self.even_head is not None and hasattr(self.stock_proj, "last_magnitude"):
            magnitude_h = self.stock_proj.last_magnitude
            if magnitude_h is not None:
                even_pred = self.even_head(magnitude_h).squeeze(-1)
                pred = pred + self.even_residual_scale * even_pred
        if self.use_bipolar_agreement_gate and hasattr(self.stock_proj, "last_signed"):
            signed_h = self.stock_proj.last_signed
            magnitude_h = self.stock_proj.last_magnitude
            if signed_h is not None and magnitude_h is not None:
                agreement = F.cosine_similarity(signed_h, magnitude_h, dim=-1).clamp(-1.0, 1.0)
                agreement = _masked_robust_scale(agreement, valid)
                pred = pred * (1.0 + self.bipolar_agreement_scale * torch.tanh(agreement))
        if self.extreme_direction_head is not None:
            direction_score, self.extreme_direction_logits = self.extreme_direction_head(h_out, valid)
            pred = pred + direction_score

        if self.salience_head is not None:
            pred, self.salience_logits = self.salience_head(pred, h, risk_feat, valid)

        pred = _score_cross_section_transform(pred, valid, self.training)
        if self.shape_guard is not None:
            pred = self.shape_guard(pred, valid)
        if self.use_quantile_calibration and not self.training and self.calibration_values.numel() > 0:
            pred = _masked_empirical_quantile_map(pred, valid, self.calibration_values)
        self.last_aux = {
            "regime_norm": float(regime.detach().norm().cpu().item()),
            "legacy_flags_disabled": float(len(self.disabled_legacy_flags)),
        }
        return pred.squeeze(0) if squeeze_batch else pred


class FIRMMLPModel(SequenceModel):
    """Training wrapper with fast daily batching and IC-friendly objective."""

    def __init__(
        self,
        d_feat: int = 158,
        d_model: int = 64,
        seq_len: int = 8,
        n_blocks: int = 1,
        hidden_dim: int = 64,
        dropout: float = 0.05,
        factor_dropout: float = 0.0,
        universe: Optional[str] = None,
        use_single_index: bool = False,
        use_stock_only: bool = False,
        use_quantile_calibration: bool = False,
        use_shift_invariant_stats: bool = False,
        use_regime_forgetting: bool = False,
        use_mc_clusters: bool = False,
        use_sde_gate: bool = False,
        use_dift: bool = False,
        use_proto_alpha: bool = False,
        use_alpha_memory: bool = False,
        use_salience_head: bool = True,
        use_sign_adapter: bool = False,
        use_pattern_clusters: bool = False,
        use_label_memory: bool = False,
        use_regime_factor_memory: bool = False,
        use_stock_embedding: bool = True,
        use_bipolar_evidence: bool = True,
        use_shock_filter: bool = True,
        use_fixed_temporal_filters: bool = False,
        use_dual_index_stat_gate: bool = True,
        use_cross_section_stat_gate: bool = False,
        use_drift_sign_augmentation: bool = False,
        use_temporal_view_skip: bool = False,
        use_fredn_micro_mixer: bool = False,
        use_bipolar_agreement_gate: bool = False,
        use_extreme_direction_head: bool = False,
        use_magnitude_hidden_boost: bool = False,
        use_even_residual: bool = False,
        use_stability_routing: bool = False,
        use_stock_reliability_gate: bool = False,
        use_shape_guard: bool = False,
        use_risk_orthogonalization: bool = True,
        use_feature_adaptive_temporal: bool = False,
        use_quiet_peer_contrast: bool = False,
        use_bilinear_regime_alpha: bool = False,
        stock_hash_buckets: int = 2048,
        use_era_feature_prior: bool = False,
        use_hard_stability_routing: bool = False,
        corr_loss_weight: float = 0.10,
        corr_stability_weight: float = 0.10,
        salience_loss_weight: float = 0.05,
        extreme_direction_loss_weight: float = 0.0,
        invariant_loss_weight: float = 0.0,
        tail_mse_weight: float = 0.0,
        rank_loss_weight: float = 0.05,
        rank_topk: int = 20,
        drop_extreme: bool = False,
        train_days_per_batch: int = 8,
        train_balanced_eras: bool = True,
        train_recency_half_life_days: float = 0.0,
        era_adv_weight: float = 0.0,
        era_adv_n_eras: int = 4,
        era_dro_weight: float = 0.0,
        era_dro_temp: float = 5.0,
        **kwargs,
    ):
        kwargs.pop("use_hinge_loss", None)
        kwargs.pop("graph_loss_weight", None)
        super().__init__(use_hinge_loss=False, graph_loss_weight=0.0, **kwargs)
        self.corr_loss_weight = float(corr_loss_weight)
        self.corr_stability_weight = float(corr_stability_weight)
        self.salience_loss_weight = float(salience_loss_weight)
        self.extreme_direction_loss_weight = float(extreme_direction_loss_weight)
        self.invariant_loss_weight = float(invariant_loss_weight)
        self.tail_mse_weight = float(tail_mse_weight)
        self.rank_loss_weight = float(rank_loss_weight)
        self.rank_topk = int(rank_topk)
        self.drop_extreme = bool(drop_extreme)
        self.train_days_per_batch = max(1, int(train_days_per_batch))
        self.train_balanced_eras = bool(train_balanced_eras)
        self.train_recency_half_life_days = float(train_recency_half_life_days)
        self.era_adv_weight = float(era_adv_weight)
        self.era_adv_n_eras = max(2, int(era_adv_n_eras))
        self.era_dro_weight = float(era_dro_weight)
        self.era_dro_temp = float(era_dro_temp)
        self.use_mc_clusters = False
        self.use_alpha_memory = bool(use_alpha_memory)
        self.use_salience_head = bool(use_salience_head)
        self.use_sign_adapter = False
        self.use_pattern_clusters = False
        self.use_label_memory = False
        self.use_regime_factor_memory = False
        self.use_stock_embedding = bool(use_stock_embedding)
        self.use_stock_only = bool(use_stock_only)
        self.use_bipolar_evidence = bool(use_bipolar_evidence)
        self.use_shock_filter = bool(use_shock_filter)
        self.use_fixed_temporal_filters = bool(use_fixed_temporal_filters)
        self.use_dual_index_stat_gate = bool(use_dual_index_stat_gate)
        self.use_cross_section_stat_gate = bool(use_cross_section_stat_gate)
        self.use_drift_sign_augmentation = bool(use_drift_sign_augmentation)
        self.use_temporal_view_skip = bool(use_temporal_view_skip)
        self.use_fredn_micro_mixer = bool(use_fredn_micro_mixer)
        self.use_bipolar_agreement_gate = bool(use_bipolar_agreement_gate)
        self.use_extreme_direction_head = bool(use_extreme_direction_head or extreme_direction_loss_weight > 0.0)
        self.use_magnitude_hidden_boost = bool(use_magnitude_hidden_boost)
        self.use_even_residual = bool(use_even_residual)
        self.use_stability_routing = bool(use_stability_routing)
        self.use_stock_reliability_gate = bool(use_stock_reliability_gate)
        self.use_shape_guard = bool(use_shape_guard)
        self.use_risk_orthogonalization = bool(use_risk_orthogonalization)
        self.use_feature_adaptive_temporal = False
        self.use_quiet_peer_contrast = False
        self.use_bilinear_regime_alpha = False
        self.stock_hash_buckets = max(16, int(stock_hash_buckets))
        self.use_era_feature_prior = False
        self.use_hard_stability_routing = bool(use_hard_stability_routing)
        self.feature_prior_summary: Dict[str, float] = {}
        self.mc_cluster_summary: Dict[str, float] = {}
        self.alpha_memory_summary: Dict[str, float] = {}
        self.sign_adapter_summary: Dict[str, float] = {}
        self.pattern_cluster_summary: Dict[str, float] = {}
        self.label_memory_summary: Dict[str, float] = {}
        self.regime_factor_memory_summary: Dict[str, float] = {}
        self.quiet_peer_summary: Dict[str, float] = {}
        self.stability_routing_summary: Dict[str, float] = {}

        self.model = FIRMMLPNetwork(
            d_feat=d_feat,
            d_model=d_model,
            seq_len=seq_len,
            n_blocks=n_blocks,
            hidden_dim=hidden_dim,
            dropout=dropout,
            factor_dropout=factor_dropout,
            universe=universe,
            use_single_index=use_single_index,
            use_stock_only=use_stock_only,
            use_quantile_calibration=use_quantile_calibration,
            use_shift_invariant_stats=use_shift_invariant_stats,
            use_regime_forgetting=use_regime_forgetting,
            use_mc_clusters=use_mc_clusters,
            use_sde_gate=use_sde_gate,
            use_dift=use_dift,
            use_proto_alpha=use_proto_alpha,
            use_alpha_memory=use_alpha_memory,
            use_salience_head=use_salience_head,
            use_sign_adapter=use_sign_adapter,
            use_pattern_clusters=use_pattern_clusters,
            use_label_memory=use_label_memory,
            use_regime_factor_memory=use_regime_factor_memory,
            use_stock_embedding=use_stock_embedding,
            use_bipolar_evidence=use_bipolar_evidence,
            use_shock_filter=use_shock_filter,
            use_fixed_temporal_filters=use_fixed_temporal_filters,
            use_dual_index_stat_gate=use_dual_index_stat_gate,
            use_cross_section_stat_gate=use_cross_section_stat_gate,
            use_drift_sign_augmentation=use_drift_sign_augmentation,
            use_temporal_view_skip=use_temporal_view_skip,
            use_fredn_micro_mixer=use_fredn_micro_mixer,
            use_bipolar_agreement_gate=use_bipolar_agreement_gate,
            use_extreme_direction_head=self.use_extreme_direction_head,
            use_magnitude_hidden_boost=use_magnitude_hidden_boost,
            use_even_residual=use_even_residual,
            use_stability_routing=use_stability_routing,
            use_stock_reliability_gate=use_stock_reliability_gate,
            use_shape_guard=use_shape_guard,
            use_risk_orthogonalization=use_risk_orthogonalization,
            use_feature_adaptive_temporal=use_feature_adaptive_temporal,
            use_quiet_peer_contrast=use_quiet_peer_contrast,
            use_bilinear_regime_alpha=use_bilinear_regime_alpha,
            stock_hash_buckets=self.stock_hash_buckets,
            era_adv_n_eras=self.era_adv_n_eras,
        )
        self.last_loss_parts: Dict[str, float] = {}
        self._calibration_ready = False
        self.init_model()

    def configure_mc_clusters(self, dataset, max_samples: int = 200_000, n_iter: int = 12) -> None:
        """Fit MC-ANN-style train-only risk clusters for stock-level attention."""
        if not self.use_mc_clusters:
            return

        rng = np.random.default_rng(int(self.seed or 0))
        chunks = []
        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1]
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue
            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            drift = stock[:, -1, :] - stock[:, 0, :]
            diffusion = np.maximum(stock.std(axis=1), 1e-4)
            snr = np.log1p(np.abs(drift) / diffusion)
            risk = np.stack(
                [
                    np.abs(drift).mean(axis=1),
                    diffusion.mean(axis=1),
                    snr.mean(axis=1),
                    np.abs(stock).max(axis=(1, 2)),
                ],
                axis=1,
            )
            risk = self._np_zscore(risk, axis=0)
            risk = np.nan_to_num(risk, nan=0.0, posinf=0.0, neginf=0.0)
            chunks.append(risk.astype(np.float32))

        if not chunks:
            return
        data = np.concatenate(chunks, axis=0)
        if data.shape[0] > max_samples:
            data = data[rng.choice(data.shape[0], size=max_samples, replace=False)]

        k = int(self.model.cluster_head.n_clusters)
        score = data[:, 0] + data[:, 1] + data[:, 3]
        quantiles = np.linspace(0.08, 0.92, k)
        init_idx = [int(np.argmin(np.abs(score - np.quantile(score, q)))) for q in quantiles]
        centers = data[init_idx].copy()

        for _ in range(max(1, int(n_iter))):
            dist = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
            assign = dist.argmin(axis=1)
            for j in range(k):
                mask = assign == j
                if np.any(mask):
                    centers[j] = data[mask].mean(axis=0)

        dist = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = dist.argmin(axis=1)
        counts = np.bincount(assign, minlength=k).astype(np.float64)
        self.model.cluster_head.set_centers(torch.from_numpy(centers.astype(np.float32)))
        self.mc_cluster_summary = {
            "samples": float(data.shape[0]),
            "min_frac": float(counts.min() / max(1.0, counts.sum())),
            "max_frac": float(counts.max() / max(1.0, counts.sum())),
            "inertia": float(np.mean(np.min(dist, axis=1))),
        }

    @staticmethod
    def _kmeans_np(data: np.ndarray, n_clusters: int, rng: np.random.Generator, n_iter: int = 12) -> np.ndarray:
        if data.shape[0] == 0:
            return np.zeros((n_clusters, data.shape[1]), dtype=np.float32)
        if data.shape[0] < n_clusters:
            reps = np.resize(np.arange(data.shape[0]), n_clusters)
            return data[reps].astype(np.float32)
        init = rng.choice(data.shape[0], size=n_clusters, replace=False)
        centers = data[init].astype(np.float32).copy()
        for _ in range(max(1, int(n_iter))):
            dist = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
            assign = dist.argmin(axis=1)
            for cluster_id in range(n_clusters):
                mask = assign == cluster_id
                if np.any(mask):
                    centers[cluster_id] = data[mask].mean(axis=0)
        return centers.astype(np.float32)

    def configure_alpha_memory(
        self,
        dataset,
        top_frac: float = 0.12,
        max_samples_per_side: int = 160_000,
        n_iter: int = 12,
    ) -> None:
        """Fit train-only long/short alpha prototypes from daily label extremes."""
        if not self.use_alpha_memory or self.model.use_shift_invariant_stats:
            return

        rng = np.random.default_rng(int(self.seed or 0) + 17)
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        long_chunks = []
        short_chunks = []
        daily_spreads = []

        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            n_valid = int(valid.sum())
            if n_valid < 40:
                continue

            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            stats = np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            k = max(4, int(round(top_frac * n_valid)))
            k = min(k, n_valid // 2)
            order = np.argsort(y)
            short_idx = order[:k]
            long_idx = order[-k:]
            long_chunks.append(stats[long_idx])
            short_chunks.append(stats[short_idx])
            daily_spreads.append(float(y[long_idx].mean() - y[short_idx].mean()))

        if not long_chunks or not short_chunks:
            return

        long_data = np.concatenate(long_chunks, axis=0)
        short_data = np.concatenate(short_chunks, axis=0)
        if long_data.shape[0] > max_samples_per_side:
            long_data = long_data[rng.choice(long_data.shape[0], size=max_samples_per_side, replace=False)]
        if short_data.shape[0] > max_samples_per_side:
            short_data = short_data[rng.choice(short_data.shape[0], size=max_samples_per_side, replace=False)]

        n_proto = int(self.model.alpha_memory.n_proto)
        long_centers = self._kmeans_np(long_data, n_proto, rng, n_iter=n_iter)
        short_centers = self._kmeans_np(short_data, n_proto, rng, n_iter=n_iter)
        self.model.alpha_memory.set_centers(torch.from_numpy(long_centers), torch.from_numpy(short_centers))
        self.alpha_memory_summary = {
            "long_samples": float(long_data.shape[0]),
            "short_samples": float(short_data.shape[0]),
            "daily_spread": float(np.mean(daily_spreads)) if daily_spreads else 0.0,
        }

    def configure_sign_adapter(self, dataset, n_eras: int = 6) -> None:
        """Fit train-only era sign priors for the drift-conditioned sign adapter."""
        if not self.use_sign_adapter or self.model.use_shift_invariant_stats:
            return

        day_slices = list(self._iter_day_slices(dataset.get_index()))
        if not day_slices:
            return

        n_eras = max(2, min(int(n_eras), len(day_slices)))
        stat_dim = int(self.model.sign_adapter.stat_dim)
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        era_sum = np.zeros((n_eras, stat_dim), dtype=np.float64)
        era_count = np.zeros(n_eras, dtype=np.float64)
        daily_abs_ic = []

        for day_idx, (start, end) in enumerate(day_slices):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue

            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            ic = np.nanmean(stats * y[:, None], axis=0)
            ic = np.nan_to_num(ic, nan=0.0, posinf=0.0, neginf=0.0)

            era = min(n_eras - 1, day_idx * n_eras // len(day_slices))
            era_sum[era] += ic
            era_count[era] += 1.0
            daily_abs_ic.append(np.abs(ic))

        usable = era_count > 0
        if not np.any(usable):
            return

        era_ic = era_sum[usable] / np.maximum(era_count[usable, None], 1.0)
        mean_ic = era_ic.mean(axis=0)
        abs_ic = np.mean(np.abs(era_ic), axis=0)
        sign_stability = np.abs(mean_ic) / np.maximum(abs_ic, 1e-6)

        lo, hi = np.percentile(abs_ic, [50, 92])
        strength = np.clip((abs_ic - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        drift_prior = strength * (1.0 - sign_stability)
        positive = drift_prior[drift_prior > 0]
        if positive.size:
            drift_prior = drift_prior / max(np.percentile(positive, 90), 1e-6)
        drift_prior = np.clip(drift_prior, 0.0, 1.0)
        base_sign = np.where(mean_ic >= 0.0, 1.0, -1.0).astype(np.float32)

        self.model.sign_adapter.set_priors(
            torch.from_numpy(base_sign),
            torch.from_numpy(drift_prior.astype(np.float32)),
        )
        daily_abs = np.mean(np.stack(daily_abs_ic, axis=0), axis=0) if daily_abs_ic else abs_ic
        self.sign_adapter_summary = {
            "drift_frac": float(np.mean(drift_prior > 0.25)),
            "strong_drift_frac": float(np.mean(drift_prior > 0.70)),
            "stable_frac": float(np.mean(sign_stability > 0.55)),
            "mean_abs_ic": float(np.mean(abs_ic)),
            "mean_daily_abs_ic": float(np.mean(daily_abs)),
        }

    def configure_pattern_clusters(
        self,
        dataset,
        max_samples: int = 180_000,
        n_iter: int = 12,
    ) -> None:
        """Fit train-only temporal pattern clusters without using labels."""
        if not self.use_pattern_clusters or self.model.use_shift_invariant_stats:
            return

        rng = np.random.default_rng(int(self.seed or 0) + 31)
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        projection = self.model.pattern_cluster_head.projection.detach().cpu().numpy().astype(np.float64)
        chunks = []

        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1]
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue
            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            proj = stats @ projection
            norm = np.linalg.norm(proj, axis=1, keepdims=True)
            proj = proj / np.maximum(norm, 1e-6)
            proj = np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            chunks.append(proj)

        if not chunks:
            return
        data = np.concatenate(chunks, axis=0)
        if data.shape[0] > max_samples:
            data = data[rng.choice(data.shape[0], size=max_samples, replace=False)]

        k = int(self.model.pattern_cluster_head.n_clusters)
        centers = self._kmeans_np(data, k, rng, n_iter=n_iter)
        centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
        dist = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = dist.argmin(axis=1)
        counts = np.bincount(assign, minlength=k).astype(np.float64)
        self.model.pattern_cluster_head.set_centers(torch.from_numpy(centers.astype(np.float32)))
        self.pattern_cluster_summary = {
            "samples": float(data.shape[0]),
            "min_frac": float(counts.min() / max(1.0, counts.sum())),
            "max_frac": float(counts.max() / max(1.0, counts.sum())),
            "inertia": float(np.mean(np.min(dist, axis=1))),
        }

    def configure_label_memory(
        self,
        dataset,
        max_samples: int = 220_000,
        n_iter: int = 12,
    ) -> None:
        """Fit train-only temporal pattern memory with cluster-average labels."""
        if not self.use_label_memory or self.model.use_shift_invariant_stats:
            return

        rng = np.random.default_rng(int(self.seed or 0) + 43)
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        projection = self.model.label_memory_head.projection.detach().cpu().numpy().astype(np.float64)
        x_chunks = []
        y_chunks = []

        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue
            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            proj = stats @ projection
            proj = proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-6)
            x_chunks.append(np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
            y_chunks.append(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))

        if not x_chunks:
            return
        data = np.concatenate(x_chunks, axis=0)
        target = np.concatenate(y_chunks, axis=0)
        if data.shape[0] > max_samples:
            idx = rng.choice(data.shape[0], size=max_samples, replace=False)
            data = data[idx]
            target = target[idx]

        k = int(self.model.label_memory_head.n_clusters)
        centers = self._kmeans_np(data, k, rng, n_iter=n_iter)
        centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
        dist = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = dist.argmin(axis=1)
        values = np.zeros(k, dtype=np.float64)
        counts = np.bincount(assign, minlength=k).astype(np.float64)
        global_mean = float(np.mean(target))
        for cluster_id in range(k):
            mask = assign == cluster_id
            if np.any(mask):
                shrink = counts[cluster_id] / (counts[cluster_id] + 200.0)
                values[cluster_id] = shrink * float(np.mean(target[mask])) + (1.0 - shrink) * global_mean

        values = np.clip(values, -0.5, 0.5).astype(np.float32)
        self.model.label_memory_head.set_memory(
            torch.from_numpy(centers.astype(np.float32)),
            torch.from_numpy(values),
        )
        self.label_memory_summary = {
            "samples": float(data.shape[0]),
            "min_frac": float(counts.min() / max(1.0, counts.sum())),
            "max_frac": float(counts.max() / max(1.0, counts.sum())),
            "value_std": float(np.std(values)),
            "value_abs_max": float(np.max(np.abs(values))),
            "inertia": float(np.mean(np.min(dist, axis=1))),
        }

    def _np_temporal_stats(self, x: np.ndarray, filters: np.ndarray) -> np.ndarray:
        filtered = np.einsum("ntf,kt->nkf", x, filters, optimize=True).reshape(x.shape[0], -1)
        vol = x.std(axis=1)
        return np.concatenate([filtered, vol], axis=1)

    def _np_index_stats(self, x: np.ndarray, filters: np.ndarray) -> np.ndarray:
        filtered = np.einsum("tf,kt->kf", x, filters, optimize=True).reshape(-1)
        vol = x.std(axis=0)
        return np.concatenate([filtered, vol], axis=0)

    def configure_regime_factor_memory(self, dataset, n_eras: int = 32, n_iter: int = 12) -> None:
        """Fit train-only regime-neighborhood factor IC maps."""
        if (
            not self.use_regime_factor_memory
            or self.model.use_shift_invariant_stats
            or self.model.use_feature_adaptive_temporal
        ):
            return

        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        regime_rows = []
        ic_rows = []
        valid_days = 0

        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            n_valid = int(valid.sum())
            if n_valid < 40:
                continue

            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            stats = self._np_temporal_stats(stock, filters)
            stats = self._np_zscore(stats, axis=0)
            stats = np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0)
            daily_ic = np.nanmean(stats * y[:, None], axis=0)
            daily_ic = np.nan_to_num(daily_ic, nan=0.0, posinf=0.0, neginf=0.0)

            macro = panel[valid][0, :, self.model.d_feat : self.model.d_feat + 42].astype(np.float64, copy=False)
            csi300 = macro[:, : self.model.index_dim]
            csi800 = macro[:, self.model.index_dim : 2 * self.model.index_dim]
            regime = np.concatenate(
                [
                    self._np_index_stats(csi300, filters),
                    self._np_index_stats(csi800, filters),
                ],
                axis=0,
            )
            regime_rows.append(np.nan_to_num(regime, nan=0.0, posinf=0.0, neginf=0.0))
            ic_rows.append(daily_ic)
            valid_days += 1

        if not regime_rows:
            return

        regimes = np.stack(regime_rows, axis=0).astype(np.float64)
        daily_ic = np.stack(ic_rows, axis=0).astype(np.float64)
        regime_mean = regimes.mean(axis=0)
        regime_std = regimes.std(axis=0)
        regimes_z = (regimes - regime_mean) / np.maximum(regime_std, 1e-6)

        rng = np.random.default_rng(int(self.seed or 0) + 59)
        k = int(self.model.regime_factor_memory.n_clusters)
        centers = self._kmeans_np(regimes_z.astype(np.float32), k, rng, n_iter=n_iter).astype(np.float64)
        dist = ((regimes_z[:, None, :] - centers[None, :, :]) ** 2).mean(axis=-1)
        assign = dist.argmin(axis=1)
        counts = np.bincount(assign, minlength=k).astype(np.float64)
        global_ic = daily_ic.mean(axis=0)
        maps = np.zeros((k, daily_ic.shape[1]), dtype=np.float64)

        for cluster_id in range(k):
            mask = assign == cluster_id
            if np.any(mask):
                local = daily_ic[mask].mean(axis=0)
                shrink = counts[cluster_id] / (counts[cluster_id] + 20.0)
                maps[cluster_id] = shrink * local + (1.0 - shrink) * global_ic
            else:
                maps[cluster_id] = global_ic

        map_abs = np.abs(maps)
        clip = max(float(np.percentile(map_abs, 98)), 1e-4)
        maps = np.clip(maps, -clip, clip)
        centers = centers.astype(np.float32)
        maps = maps.astype(np.float32)
        self.model.regime_factor_memory.set_memory(
            torch.from_numpy(centers),
            torch.from_numpy(maps),
            torch.from_numpy(regime_mean.astype(np.float32)),
            torch.from_numpy(np.maximum(regime_std, 1e-6).astype(np.float32)),
        )
        self.regime_factor_memory_summary = {
            "days": float(valid_days),
            "min_days": float(counts.min()),
            "max_days": float(counts.max()),
            "map_abs_mean": float(np.mean(np.abs(maps))),
            "map_abs_p95": float(np.percentile(np.abs(maps), 95)),
            "inertia": float(np.mean(np.min(dist, axis=1))),
        }

    def configure_quiet_peer_contrast(self, dataset, quantile: float = 0.25) -> None:
        """Set the quiet-market threshold from train-only dual-index volatility."""
        if not self.use_quiet_peer_contrast:
            return

        vols = []
        for start, end in self._iter_day_slices(dataset.get_index()):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1]
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue
            macro = panel[valid][0, :, self.model.d_feat : self.model.d_feat + 42].astype(np.float64, copy=False)
            csi300 = macro[:, : self.model.index_dim]
            csi800 = macro[:, self.model.index_dim : 2 * self.model.index_dim]
            vols.append(float(np.std(csi300) + np.std(csi800)))

        if not vols:
            return
        threshold = float(np.quantile(np.asarray(vols, dtype=np.float64), float(quantile)))
        self.model.quiet_peer_contrast.set_threshold(threshold)
        self.quiet_peer_summary = {
            "threshold": threshold,
            "mean_vol": float(np.mean(vols)),
            "q10": float(np.quantile(vols, 0.10)),
            "q25": float(np.quantile(vols, 0.25)),
            "q50": float(np.quantile(vols, 0.50)),
        }

    @staticmethod
    def _iter_day_slices(index):
        dates = index.get_level_values("datetime").values
        if len(dates) == 0:
            return
        start = 0
        for end in range(1, len(dates) + 1):
            if end == len(dates) or dates[end] != dates[start]:
                yield start, end
                start = end

    @staticmethod
    def _np_zscore(x: np.ndarray, axis: int = 0, eps: float = 1e-6) -> np.ndarray:
        median = np.nanmedian(x, axis=axis, keepdims=True)
        mad = np.nanmedian(np.abs(x - median), axis=axis, keepdims=True)
        fallback = np.maximum(np.nanmedian(np.abs(x), axis=axis, keepdims=True), 1.0)
        scale = np.where(mad > eps, 1.4826 * mad, fallback)
        z = (x - median) / np.maximum(scale, eps)
        return np.tanh(z / 5.0) * 5.0

    def configure_bipolar_stability_routing(self, dataset, n_eras: int = 6) -> None:
        """Route train-era stable factors to signed evidence and drifting ones to magnitude evidence."""
        if (
            not self.use_stability_routing
            or not self.use_bipolar_evidence
            or not hasattr(self.model, "set_bipolar_stability_priors")
        ):
            return

        day_slices = list(self._iter_day_slices(dataset.get_index()))
        if not day_slices:
            return

        n_eras = max(2, min(int(n_eras), len(day_slices)))
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        stat_dim = int(self.model.feature_prior.numel())
        era_sum = np.zeros((n_eras, stat_dim), dtype=np.float64)
        era_abs_sum = np.zeros((n_eras, stat_dim), dtype=np.float64)
        era_count = np.zeros(n_eras, dtype=np.float64)

        for day_idx, (start, end) in enumerate(day_slices):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue

            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            ic = np.nanmean(stats * y[:, None], axis=0)
            ic = np.nan_to_num(ic, nan=0.0, posinf=0.0, neginf=0.0)

            era = min(n_eras - 1, day_idx * n_eras // len(day_slices))
            era_sum[era] += ic
            era_abs_sum[era] += np.abs(ic)
            era_count[era] += 1.0

        usable = era_count > 0
        if not np.any(usable):
            return

        era_ic = era_sum[usable] / np.maximum(era_count[usable, None], 1.0)
        era_abs_ic = era_abs_sum[usable] / np.maximum(era_count[usable, None], 1.0)
        mean_ic = era_ic.mean(axis=0)
        abs_ic = era_abs_ic.mean(axis=0)
        sign_stability = np.abs(mean_ic) / np.maximum(abs_ic, 1e-6)

        lo, hi = np.percentile(abs_ic, [50, 90])
        strength = np.clip((abs_ic - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        if self.use_hard_stability_routing:
            signed_prior = 0.10 + 1.40 * np.power(sign_stability, 1.5)
            magnitude_prior = 0.50 + 1.50 * strength * (1.0 - sign_stability)
        else:
            signed_prior = 0.50 + 0.75 * sign_stability
            magnitude_prior = 0.75 + 0.75 * strength * (1.0 - sign_stability)
        drift_prior = strength * (1.0 - sign_stability)
        positive = drift_prior[drift_prior > 0]
        if positive.size:
            drift_prior = drift_prior / max(np.percentile(positive, 90), 1e-6)
        drift_prior = np.clip(drift_prior, 0.0, 1.0)
        signed_prior = signed_prior / np.mean(signed_prior).clip(min=1e-6)
        magnitude_prior = magnitude_prior / np.mean(magnitude_prior).clip(min=1e-6)

        self.model.set_bipolar_stability_priors(
            torch.from_numpy(signed_prior.astype(np.float32)),
            torch.from_numpy(magnitude_prior.astype(np.float32)),
        )
        self.model.set_drift_prior(torch.from_numpy(drift_prior.astype(np.float32)))
        self.stability_routing_summary = {
            "stable_frac": float(np.mean(sign_stability > 0.55)),
            "drift_frac": float(np.mean((strength > 0.5) & (sign_stability < 0.45))),
            "aug_drift_frac": float(np.mean(drift_prior > 0.25)),
            "signed_min": float(np.min(signed_prior)),
            "signed_max": float(np.max(signed_prior)),
            "mag_min": float(np.min(magnitude_prior)),
            "mag_max": float(np.max(magnitude_prior)),
            "mean_abs_ic": float(np.mean(abs_ic)),
        }

    def configure_feature_prior(self, dataset, n_eras: int = 6) -> None:
        """Build a train-only drift prior over temporal-stat features.

        High absolute daily IC but low sign stability indicates a factor that is useful
        yet regime-dependent. DIFT routes only these dimensions through the dual-index
        feature tuner, instead of globally suppressing them.
        """
        if not self.use_era_feature_prior or self.model.use_shift_invariant_stats:
            return

        day_slices = list(self._iter_day_slices(dataset.get_index()))
        if not day_slices:
            return

        n_eras = max(1, min(int(n_eras), len(day_slices)))
        stat_dim = self.model.feature_prior.numel()
        filters = self.model.temporal.filters.detach().cpu().numpy().astype(np.float64)
        era_sum = np.zeros((n_eras, stat_dim), dtype=np.float64)
        era_count = np.zeros(n_eras, dtype=np.float64)

        for day_idx, (start, end) in enumerate(day_slices):
            panel = dataset.data[start:end]
            label = panel[:, -1, -1].astype(np.float64)
            valid = np.isfinite(label)
            if int(valid.sum()) < 20:
                continue

            stock = panel[valid, :, : self.model.d_feat].astype(np.float64, copy=False)
            y = self._np_zscore(label[valid], axis=0).reshape(-1)
            filtered = np.einsum("ntf,kt->nkf", stock, filters, optimize=True).reshape(stock.shape[0], -1)
            vol = stock.std(axis=1)
            stats = np.concatenate([filtered, vol], axis=1)
            stats = self._np_zscore(stats, axis=0)
            ic = np.nanmean(stats * y[:, None], axis=0)
            ic = np.nan_to_num(ic, nan=0.0, posinf=0.0, neginf=0.0)

            era = min(n_eras - 1, day_idx * n_eras // len(day_slices))
            era_sum[era] += ic
            era_count[era] += 1.0

        usable = era_count > 0
        if not np.any(usable):
            return

        era_ic = era_sum[usable] / np.maximum(era_count[usable, None], 1.0)
        mean_ic = era_ic.mean(axis=0)
        abs_ic = np.mean(np.abs(era_ic), axis=0)
        sign_stability = np.abs(mean_ic) / np.maximum(abs_ic, 1e-6)

        lo, hi = np.percentile(abs_ic, [50, 90])
        strength = np.clip((abs_ic - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        drift_prior = strength * (1.0 - sign_stability)
        if np.max(drift_prior) > 1e-8:
            drift_prior = drift_prior / np.percentile(drift_prior[drift_prior > 0], 90).clip(min=1e-6)
        drift_prior = np.clip(drift_prior, 0.0, 1.5)

        self.model.set_feature_prior(torch.ones_like(self.model.feature_prior))
        self.model.set_drift_prior(torch.from_numpy(drift_prior.astype(np.float32)))
        self.feature_prior_summary = {
            "min": float(np.min(drift_prior)),
            "max": float(np.max(drift_prior)),
            "mean": float(np.mean(drift_prior)),
            "stable_frac": float(np.mean(sign_stability > 0.55)),
            "drift_frac": float(np.mean(drift_prior > 0.25)),
        }

    def _init_data_loader(self, data, shuffle=True, drop_last=True):
        days_per_batch = self.train_days_per_batch if shuffle else 1
        return FastDailyLoader(
            data,
            shuffle=shuffle,
            days_per_batch=days_per_batch,
            balanced_eras=(shuffle and self.train_balanced_eras),
            recency_half_life_days=(self.train_recency_half_life_days if shuffle else 0.0),
            n_eras=(
                self.era_adv_n_eras
                if shuffle and (self.era_adv_weight > 0.0 or self.era_dro_weight > 0.0)
                else 0
            ),
            include_instrument_ids=self.use_stock_embedding,
            hash_buckets=self.stock_hash_buckets,
        )

    def init_model(self):
        if self.model is None:
            raise ValueError("model has not been initialized")
        self.train_optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.model.to(self.device)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.train_optimizer,
            T_max=max(1, self.n_epochs),
            eta_min=self.lr * 0.35,
        )

    @staticmethod
    def _corr_loss(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if pred.numel() < 3:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        p = pred - pred.mean()
        y = label - label.mean()
        denom = torch.sqrt(p.pow(2).mean().clamp_min(1e-8) * y.pow(2).mean().clamp_min(1e-8))
        corr = (p * y).mean() / denom
        return 1.0 - corr.clamp(-1.0, 1.0)

    def _masked_corr_loss(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid: torch.Tensor,
        day_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid_f = valid.to(pred.dtype)
        count = valid_f.sum(dim=1).clamp_min(1.0)
        p_mean = (pred * valid_f).sum(dim=1) / count
        y_mean = (label * valid_f).sum(dim=1) / count
        p = (pred - p_mean[:, None]) * valid_f
        y = (label - y_mean[:, None]) * valid_f
        denom = torch.sqrt(
            p.pow(2).sum(dim=1).clamp_min(1e-8) * y.pow(2).sum(dim=1).clamp_min(1e-8)
        )
        corr = (p * y).sum(dim=1) / denom
        usable = valid.sum(dim=1) >= 3
        if usable.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        daily_corr = corr[usable].clamp(-1.0, 1.0)
        if day_weight is not None:
            w = day_weight.to(pred.device, pred.dtype)[usable]
            w = w / w.sum().clamp_min(1e-6)
            mean_corr = (daily_corr * w).sum()
            stability = torch.sqrt(((daily_corr - mean_corr).pow(2) * w).sum().clamp_min(0.0))
            return 1.0 - mean_corr + self.corr_stability_weight * stability
        stability = daily_corr.std(unbiased=False) if daily_corr.numel() > 1 else torch.tensor(0.0, device=pred.device)
        return 1.0 - daily_corr.mean() + self.corr_stability_weight * stability

    @staticmethod
    def _masked_mse_loss(
        pred: torch.Tensor,
        label: torch.Tensor,
        valid: torch.Tensor,
        day_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid_f = valid.to(pred.dtype)
        count = valid_f.sum(dim=1).clamp_min(1.0)
        daily_mse = ((pred - label).pow(2) * valid_f).sum(dim=1) / count
        usable = valid.sum(dim=1) >= 3
        if usable.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        if day_weight is not None:
            w = day_weight.to(pred.device, pred.dtype)[usable]
            w = w / w.sum().clamp_min(1e-6)
            return (daily_mse[usable] * w).sum()
        return daily_mse[usable].mean()

    def _rank_loss(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if self.rank_loss_weight <= 0.0:
            return torch.tensor(0.0, device=pred.device)
        n = pred.numel()
        if n < 4:
            return torch.tensor(0.0, device=pred.device)
        k = min(self.rank_topk, n // 2)
        pos = pred[torch.topk(label, k=k, largest=True).indices]
        neg = pred[torch.topk(label, k=k, largest=False).indices]
        return F.softplus(neg[:, None] - pos[None, :]).mean()

    def _masked_rank_loss(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid: torch.Tensor,
        day_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.rank_loss_weight <= 0.0:
            return torch.tensor(0.0, device=pred.device)

        losses = []
        weights = []
        for day_idx in range(pred.shape[0]):
            day_valid = valid[day_idx]
            if int(day_valid.sum().item()) < 4:
                continue
            p = pred[day_idx, day_valid]
            y = label[day_idx, day_valid]
            k = min(self.rank_topk, p.numel() // 2)
            if k < 1:
                continue
            pos = p[torch.topk(y, k=k, largest=True).indices]
            neg = p[torch.topk(y, k=k, largest=False).indices]
            losses.append(F.softplus(neg[:, None] - pos[None, :]).mean())
            if day_weight is not None:
                weights.append(day_weight[day_idx].to(pred.device, pred.dtype))

        if not losses:
            return torch.tensor(0.0, device=pred.device)
        stacked = torch.stack(losses)
        if day_weight is not None and weights:
            w = torch.stack(weights)
            w = w / w.sum().clamp_min(1e-6)
            return (stacked * w).sum()
        return stacked.mean()

    def _masked_salience_loss(
        self,
        logits: Optional[torch.Tensor],
        label: torch.Tensor,
        valid: torch.Tensor,
        day_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            not self.use_salience_head
            or self.salience_loss_weight <= 0.0
            or logits is None
        ):
            return torch.tensor(0.0, device=label.device)

        logits = logits.to(label.device)
        losses = []
        weights = []
        for day_idx in range(label.shape[0]):
            day_valid = valid[day_idx]
            n = int(day_valid.sum().item())
            if n < 10:
                continue
            y = label[day_idx, day_valid].detach()
            z = logits[day_idx, day_valid]
            k = max(1, min(n // 2, int(round(0.20 * n))))
            target = torch.zeros_like(y)
            target[torch.topk(y.abs(), k=k, largest=True).indices] = 1.0
            pos_weight = torch.tensor(float(n - k) / float(max(k, 1)), device=label.device, dtype=label.dtype)
            losses.append(F.binary_cross_entropy_with_logits(z, target, pos_weight=pos_weight))
            if day_weight is not None:
                weights.append(day_weight[day_idx].to(label.device, label.dtype))

        if not losses:
            return torch.tensor(0.0, device=label.device)
        stacked = torch.stack(losses)
        if day_weight is not None and weights:
            w = torch.stack(weights)
            w = w / w.sum().clamp_min(1e-6)
            return (stacked * w).sum()
        return stacked.mean()

    def _salience_loss(
        self,
        logits: Optional[torch.Tensor],
        label: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self.use_salience_head
            or self.salience_loss_weight <= 0.0
            or logits is None
        ):
            return torch.tensor(0.0, device=label.device)
        n = int(valid.sum().item())
        if n < 10:
            return torch.tensor(0.0, device=label.device)
        y = label[valid].detach()
        z = logits.squeeze(0)[valid]
        k = max(1, min(n // 2, int(round(0.20 * n))))
        target = torch.zeros_like(y)
        target[torch.topk(y.abs(), k=k, largest=True).indices] = 1.0
        pos_weight = torch.tensor(float(n - k) / float(max(k, 1)), device=label.device, dtype=label.dtype)
        return F.binary_cross_entropy_with_logits(z, target, pos_weight=pos_weight)

    def _masked_extreme_direction_loss(
        self,
        logits: Optional[torch.Tensor],
        label: torch.Tensor,
        valid: torch.Tensor,
        day_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.extreme_direction_loss_weight <= 0.0 or logits is None:
            return torch.tensor(0.0, device=label.device)
        logits = logits.to(label.device)
        losses = []
        weights = []
        for day_idx in range(label.shape[0]):
            day_valid = valid[day_idx]
            n = int(day_valid.sum().item())
            if n < 10:
                continue
            y = label[day_idx, day_valid].detach()
            z = logits[day_idx, day_valid]
            k = max(1, min(n // 2, int(round(0.20 * n))))
            order = torch.argsort(y)
            idx = torch.cat([order[:k], order[-k:]], dim=0)
            target = torch.empty(idx.numel(), device=label.device, dtype=torch.long)
            target[:k] = 0
            target[k:] = 2
            losses.append(F.cross_entropy(z[idx], target))
            if day_weight is not None:
                weights.append(day_weight[day_idx].to(label.device, label.dtype))
        if not losses:
            return torch.tensor(0.0, device=label.device)
        stacked = torch.stack(losses)
        if day_weight is not None and weights:
            w = torch.stack(weights)
            w = w / w.sum().clamp_min(1e-6)
            return (stacked * w).sum()
        return stacked.mean()

    def _extreme_direction_loss(
        self,
        logits: Optional[torch.Tensor],
        label: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if self.extreme_direction_loss_weight <= 0.0 or logits is None:
            return torch.tensor(0.0, device=label.device)
        n = int(valid.sum().item())
        if n < 10:
            return torch.tensor(0.0, device=label.device)
        y = label[valid].detach()
        z = logits.squeeze(0)[valid]
        k = max(1, min(n // 2, int(round(0.20 * n))))
        order = torch.argsort(y)
        idx = torch.cat([order[:k], order[-k:]], dim=0)
        target = torch.empty(idx.numel(), device=label.device, dtype=torch.long)
        target[:k] = 0
        target[k:] = 2
        return F.cross_entropy(z[idx], target)

    def loss_fn(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        day_weight: Optional[torch.Tensor] = None,
        era_label: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if valid is not None:
            label = label.to(pred.device)
            valid = valid.to(pred.device) & torch.isfinite(pred) & torch.isfinite(label)
            if valid.sum() == 0:
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            mse = self._masked_mse_loss(pred, label, valid, day_weight)
            if era_label is not None and self.era_dro_weight > 0.0:
                valid_f = valid.to(pred.dtype)
                day_count = valid_f.sum(dim=1).clamp_min(1.0)
                daily_mse = ((pred - label).pow(2) * valid_f).sum(dim=1) / day_count
                usable = valid.sum(dim=1) >= 3
                era = era_label.to(pred.device).long()
                group_losses = []
                for era_id in torch.unique(era[usable]):
                    group_mask = usable & (era == era_id)
                    if bool(group_mask.any()):
                        group_losses.append(daily_mse[group_mask].mean())
                if group_losses:
                    groups = torch.stack(group_losses)
                    temp = max(self.era_dro_temp, 1e-3)
                    dro_mse = torch.logsumexp(groups * temp, dim=0) / temp
                    mse = (1.0 - self.era_dro_weight) * mse + self.era_dro_weight * dro_mse
            if self.tail_mse_weight > 0.0:
                tail_weight = 1.0 + self.tail_mse_weight * label.abs().clamp_max(3.0)
                daily_tail = ((pred - label).pow(2) * tail_weight * valid.to(pred.dtype)).sum(dim=1)
                daily_tail = daily_tail / valid.to(pred.dtype).sum(dim=1).clamp_min(1.0)
                usable = valid.sum(dim=1) >= 3
                if day_weight is not None:
                    w = day_weight.to(pred.device, pred.dtype)[usable]
                    w = w / w.sum().clamp_min(1e-6)
                    tail_mse = (daily_tail[usable] * w).sum()
                else:
                    tail_mse = daily_tail[usable].mean()
                mse = 0.5 * mse + 0.5 * tail_mse
            corr = self._masked_corr_loss(pred, label, valid, day_weight)
            rank = self._masked_rank_loss(pred, label, valid, day_weight)
            salience = self._masked_salience_loss(self.model.salience_logits, label, valid, day_weight)
            extreme_direction = self._masked_extreme_direction_loss(
                self.model.extreme_direction_logits,
                label,
                valid,
                day_weight,
            )
            invariant = torch.tensor(0.0, device=pred.device)
            if self.invariant_loss_weight > 0.0 and self.model.base_pred is not None:
                invariant = self._masked_corr_loss(self.model.base_pred, label, valid, day_weight)
            era_loss = torch.tensor(0.0, device=pred.device)
            if era_label is not None and self.era_adv_weight > 0.0 and self.model.era_logits is not None:
                era_loss = F.cross_entropy(self.model.era_logits, era_label.to(pred.device).long())
            loss = (
                mse
                + self.corr_loss_weight * corr
                + self.rank_loss_weight * rank
                + self.salience_loss_weight * salience
                + self.extreme_direction_loss_weight * extreme_direction
                + self.invariant_loss_weight * invariant
                + self.era_adv_weight * era_loss
            )
            self.last_loss_parts = {
                "mse": float(mse.detach().cpu().item()),
                "corr": float(corr.detach().cpu().item()),
                "rank": float(rank.detach().cpu().item()),
                "salience": float(salience.detach().cpu().item()),
                "extreme_direction": float(extreme_direction.detach().cpu().item()),
                "invariant": float(invariant.detach().cpu().item()),
                "era": float(era_loss.detach().cpu().item()),
            }
            return torch.clamp(loss, 0.0, 1e6)

        pred = pred.squeeze()
        label = label.squeeze().to(pred.device)
        valid = torch.isfinite(pred) & torch.isfinite(label)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        pred = pred[valid]
        label = label[valid]
        mse = (pred - label).pow(2).mean()
        if self.tail_mse_weight > 0.0:
            tail_weight = 1.0 + self.tail_mse_weight * label.abs().clamp_max(3.0)
            mse = 0.5 * mse + 0.5 * ((pred - label).pow(2) * tail_weight).mean()
        corr = self._corr_loss(pred, label)
        rank = self._rank_loss(pred, label)
        logits = self.model.salience_logits
        salience = self._salience_loss(logits, label, valid)
        extreme_direction = self._extreme_direction_loss(self.model.extreme_direction_logits, label, valid)
        invariant = torch.tensor(0.0, device=pred.device)
        if self.invariant_loss_weight > 0.0 and self.model.base_pred is not None:
            invariant = self._corr_loss(self.model.base_pred.squeeze(0)[valid], label)
        loss = (
            mse
            + self.corr_loss_weight * corr
            + self.rank_loss_weight * rank
            + self.salience_loss_weight * salience
            + self.extreme_direction_loss_weight * extreme_direction
            + self.invariant_loss_weight * invariant
        )
        self.last_loss_parts = {
            "mse": float(mse.detach().cpu().item()),
            "corr": float(corr.detach().cpu().item()),
            "rank": float(rank.detach().cpu().item()),
            "salience": float(salience.detach().cpu().item()),
            "extreme_direction": float(extreme_direction.detach().cpu().item()),
            "invariant": float(invariant.detach().cpu().item()),
        }
        return torch.clamp(loss, 0.0, 1e6)

    @staticmethod
    def _daily_corr_np(pred: np.ndarray, label: np.ndarray, method: str = "pearson") -> float:
        df = pd.DataFrame({"pred": pred.reshape(-1), "label": label.reshape(-1)})
        return float(df["pred"].corr(df["label"], method=method))

    def predict(self, dl_test):
        if self.fitted < 0:
            raise ValueError("model is not fitted yet!")
        print("Epoch:", self.fitted)

        test_loader = self._init_data_loader(dl_test, shuffle=False, drop_last=False)
        preds = []
        ic = []
        ric = []
        self.model.eval()
        used_dim = self.model.d_feat + self.model.d_macro

        for data in test_loader:
            instrument_id = None
            valid_mask = None
            if isinstance(data, tuple):
                if len(data) == 5:
                    data_cpu, valid_mask, _, _, instrument_cpu = data
                    instrument_id = instrument_cpu.squeeze(0).to(self.device, non_blocking=True).long()
                else:
                    data_cpu = data[0]
                    valid_mask = data[1] if len(data) > 1 else None
                data_cpu = torch.squeeze(data_cpu, dim=0)
                if valid_mask is not None:
                    valid_mask = torch.squeeze(valid_mask, dim=0)
            else:
                data_cpu = torch.squeeze(data, dim=0)

            label = data_cpu[:, -1, -1]
            feature = data_cpu[:, :, :used_dim].to(self.device, non_blocking=True).float()
            with torch.no_grad():
                if valid_mask is not None:
                    pred = self.model(feature, valid_mask.to(self.device), instrument_id)
                else:
                    pred = self.model(feature, instrument_id=instrument_id)
                pred_np = pred.detach().cpu().numpy()
            label_np = label.detach().cpu().numpy()
            preds.append(pred_np.ravel())
            ic.append(self._daily_corr_np(pred_np, label_np, method="pearson"))
            ric.append(self._daily_corr_np(pred_np, label_np, method="spearman"))

        predictions = pd.Series(np.concatenate(preds), index=dl_test.get_index())
        ic = np.asarray(ic, dtype=np.float64)
        ric = np.asarray(ric, dtype=np.float64)
        metrics = {
            "IC": float(np.nanmean(ic)),
            "ICIR": float(np.nanmean(ic) / np.nanstd(ic)),
            "RIC": float(np.nanmean(ric)),
            "RICIR": float(np.nanmean(ric) / np.nanstd(ric)),
        }
        return predictions, metrics

    def train_epoch(self, data_loader):
        self.model.train()
        losses = []
        calibration_chunks = [] if not self._calibration_ready else None

        for data in data_loader:
            if isinstance(data, tuple):
                instrument_cpu = None
                if len(data) == 5:
                    data_cpu, pad_mask_cpu, day_weight_cpu, era_label_cpu, instrument_cpu = data
                elif len(data) == 4:
                    data_cpu, pad_mask_cpu, day_weight_cpu, era_label_cpu = data
                elif len(data) == 3:
                    data_cpu, pad_mask_cpu, day_weight_cpu = data
                    era_label_cpu = None
                else:
                    data_cpu, pad_mask_cpu = data
                    day_weight_cpu = None
                    era_label_cpu = None
                label_cpu = data_cpu[:, :, -1, -1].float()
                valid_cpu = pad_mask_cpu & torch.isfinite(label_cpu)
                if self.drop_extreme:
                    trimmed = torch.zeros_like(valid_cpu)
                    for day_idx in range(valid_cpu.shape[0]):
                        trimmed[day_idx] = _drop_extreme_mask(torch.where(valid_cpu[day_idx], label_cpu[day_idx], torch.nan))
                    valid_cpu = trimmed
                if int(valid_cpu.sum().item()) < 3:
                    continue

                used_dim = self.model.d_feat + self.model.d_macro
                feature = data_cpu[:, :, :, :used_dim].to(self.device, non_blocking=True).float()
                valid = valid_cpu.to(self.device, non_blocking=True)
                day_weight = (
                    day_weight_cpu.to(self.device, non_blocking=True).float()
                    if day_weight_cpu is not None
                    else None
                )
                era_label = (
                    era_label_cpu.to(self.device, non_blocking=True).long()
                    if era_label_cpu is not None
                    else None
                )
                instrument_id = (
                    instrument_cpu.to(self.device, non_blocking=True).long()
                    if instrument_cpu is not None
                    else None
                )
                label = _masked_rank_normal(label_cpu.to(self.device, non_blocking=True), valid)
                if calibration_chunks is not None:
                    calibration_chunks.append(label[valid].detach().cpu())
                pred = self.model(feature, valid, instrument_id)
                loss = self.loss_fn(pred, label, valid, day_weight, era_label)
                if not torch.isfinite(loss):
                    continue

                self.train_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.model.parameters(), 3.0)
                self.train_optimizer.step()
                losses.append(float(loss.detach().cpu().item()))
                continue

            data = torch.squeeze(data, dim=0)
            label_cpu = data[:, -1, -1].float()
            if self.drop_extreme:
                mask = _drop_extreme_mask(label_cpu)
            else:
                mask = torch.isfinite(label_cpu)
            if int(mask.sum().item()) < 3:
                continue

            used_dim = self.model.d_feat + self.model.d_macro
            feature = data[mask, :, :used_dim].to(self.device, non_blocking=True).float()
            label_raw = label_cpu[mask].to(self.device, non_blocking=True)
            label = _masked_rank_normal(label_raw, torch.ones_like(label_raw, dtype=torch.bool))
            if calibration_chunks is not None:
                calibration_chunks.append(label.detach().cpu())

            pred = self.model(feature)
            loss = self.loss_fn(pred, label)
            if not torch.isfinite(loss):
                continue

            self.train_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 3.0)
            self.train_optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        if calibration_chunks:
            labels = torch.cat(calibration_chunks).float()
            labels = labels[torch.isfinite(labels)]
            if labels.numel() > 1024:
                q = torch.linspace(0.001, 0.999, 1001)
                values = torch.quantile(labels, q)
                values = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)
                self.model.set_calibration_values(values)
                self._calibration_ready = True

        return float(np.mean(losses)) if losses else 0.0
