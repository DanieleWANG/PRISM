from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def zscore_cross_section(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.dim() == 1:
        x = x.unsqueeze(-1)
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)


class IdentityLayer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True).detach()
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        out = (x - mean) / std
        if self.affine:
            out = out * self.affine_weight + self.affine_bias
        return out


class DishTS(nn.Module):
    def __init__(self, num_features: int, time_steps: int, init: str = "avg"):
        super().__init__()
        if init == "standard":
            coeff = torch.rand(num_features, time_steps, 2) / max(1, time_steps)
        elif init == "uniform":
            coeff = torch.ones(num_features, time_steps, 2) / max(1, time_steps)
            coeff = coeff + torch.rand(num_features, time_steps, 2) / max(1, time_steps)
        else:
            coeff = torch.ones(num_features, time_steps, 2) / max(1, time_steps)
        self.reduce_mlayer = nn.Parameter(coeff)
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.activate = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_transpose = x.permute(2, 0, 1)
        theta = torch.bmm(x_transpose, self.reduce_mlayer).permute(1, 2, 0)
        if self.activate:
            theta = F.gelu(theta)
        phil = theta[:, :1, :]
        xil = torch.sum(torch.pow(x - phil, 2), dim=1, keepdim=True) / max(1, x.shape[1] - 1)
        out = (x - phil) / torch.sqrt(xil + 1e-8)
        return out * self.gamma + self.beta


class ReVol(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        close = x[:, :, -1].abs().clamp_min(self.eps)
        log_close = torch.log(close)
        ret = log_close[:, 1:] - log_close[:, :-1]
        if ret.shape[1] == 0:
            self.last_mu = torch.zeros_like(close[:, -1:])
            self.last_sigma = torch.ones_like(close[:, -1:])
            return x

        med = ret.median(dim=1, keepdim=True).values
        mad = (ret - med).abs().median(dim=1, keepdim=True).values.clamp_min(self.eps)
        weights = torch.softmax(-(ret - med).abs() / (1.4826 * mad), dim=1)
        mu = (weights * ret).sum(dim=1, keepdim=True)
        sigma = torch.sqrt((weights * (ret - mu).square()).sum(dim=1, keepdim=True) + self.eps)
        self.last_mu = mu.detach()
        self.last_sigma = sigma.detach()

        t = torch.arange(close.shape[1], device=x.device, dtype=x.dtype).view(1, -1)
        centered_close = (log_close - log_close[:, :1] - mu * t) / (sigma * torch.sqrt(t + 1.0))
        out = x.clone()
        out[:, :, -1] = centered_close

        if x.shape[-1] > 1:
            others = x[:, :, :-1]
            other_mean = others.mean(dim=1, keepdim=True).detach()
            other_std = others.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps).detach()
            out[:, :, :-1] = (others - other_mean) / other_std
        return out


def build_preprocessor(name: str | None, features: int | None = None, time_steps: int | None = None) -> nn.Module:
    if name is None:
        return IdentityLayer()
    norm = name.lower().replace("_", "-")
    if norm in {"identity", "none", ""}:
        return IdentityLayer()
    if norm == "revin":
        if features is None:
            raise ValueError("RevIN requires feature count.")
        return RevIN(features)
    if norm in {"dish-ts", "dishts", "dish"}:
        if features is None or time_steps is None:
            raise ValueError("Dish-TS requires feature count and time steps.")
        return DishTS(features, time_steps)
    if norm in {"revol", "re-vol", "re_vol"}:
        return ReVol()
    raise ValueError(f"Unknown preprocessor: {name}")


class TemporalEncoder(nn.Module):
    def __init__(self, channels: int, hidden: int = 16, kind: str = "lstm", nhead: int = 2, time_steps: int | None = None):
        super().__init__()
        self.kind = kind
        self.input_proj = nn.Linear(channels, hidden)
        if kind == "mlp":
            self.encoder = nn.Sequential(
                nn.Linear(channels, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
        elif kind == "patchtst":
            self.patch_size = 4
            self.time_steps = int(time_steps or 16)
            self.n_patches = (self.time_steps + self.patch_size - 1) // self.patch_size
            self.patch_embed = nn.Linear(channels * self.patch_size, hidden)
            self.patch_pos = nn.Parameter(torch.zeros(1, self.n_patches, hidden))
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=nhead,
                dim_feedforward=hidden * 2,
                dropout=0.05,
                batch_first=True,
                activation="gelu",
            )
            self.patch_encoder = nn.TransformerEncoder(layer, num_layers=1)
        elif kind == "lstm":
            self.encoder = nn.LSTM(hidden, hidden, batch_first=True)
        elif kind == "gru":
            self.encoder = nn.GRU(hidden, hidden, batch_first=True)
        elif kind == "alstm":
            self.encoder = nn.LSTM(hidden, hidden, batch_first=True)
            self.attn = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=nhead,
                dim_feedforward=hidden * 2,
                dropout=0.05,
                batch_first=True,
                activation="gelu",
            )
            self.pos = nn.Parameter(torch.zeros(1, 64, hidden))
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        elif kind == "hiats":
            self.time_attn = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.feature_gate = nn.Sequential(nn.Linear(channels, hidden), nn.Sigmoid())
        else:
            raise ValueError(f"Unknown encoder kind: {kind}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.encoder(x).mean(dim=1)
        if self.kind == "patchtst":
            n_steps = x.size(1)
            pad = max(0, self.n_patches * self.patch_size - n_steps)
            if pad > 0:
                pad_tensor = torch.zeros((x.size(0), pad, x.size(2)), device=x.device, dtype=x.dtype)
                x_pad = torch.cat([x, pad_tensor], dim=1)
            else:
                x_pad = x[:, : self.n_patches * self.patch_size, :]
            windows = []
            for p in range(self.n_patches):
                win = x_pad[:, p * self.patch_size : (p + 1) * self.patch_size, :].reshape(x_pad.size(0), -1)
                windows.append(win)
            patch_tokens = torch.stack(windows, dim=1)
            h = self.patch_embed(patch_tokens) + self.patch_pos[:, : self.n_patches, :]
            h = self.patch_encoder(h)
            return h.mean(dim=1)
        h = self.input_proj(x)
        if self.kind in {"lstm", "gru"}:
            out, state = self.encoder(h)
            return state[0][-1] if self.kind == "lstm" else state[-1]
        if self.kind == "alstm":
            out, _ = self.encoder(h)
            weight = torch.softmax(self.attn(out), dim=1)
            return (out * weight).sum(dim=1)
        if self.kind == "transformer":
            h = h + self.pos[:, : h.shape[1], :]
            out = self.encoder(h)
            return out[:, -1, :]
        if self.kind == "hiats":
            weight = torch.softmax(self.time_attn(h), dim=1)
            temporal = (h * weight).sum(dim=1)
            feature = self.feature_gate(x[:, -1, :])
            return temporal * feature
        raise RuntimeError("unreachable")


class LatentRelation(nn.Module):
    def __init__(self, stocks: int, hidden: int, concepts: int = 8, mode: str = "concept"):
        super().__init__()
        self.mode = mode
        self.stock_emb = nn.Embedding(stocks, hidden)
        self.assign = nn.Linear(hidden, concepts, bias=False)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        ids = torch.arange(h.shape[0], device=h.device).clamp_max(self.stock_emb.num_embeddings - 1)
        emb = self.stock_emb(ids)
        assign = torch.softmax(self.assign(emb), dim=-1)
        if self.mode == "rsr":
            assign = F.normalize(assign, p=1, dim=0)
        concept = assign.t() @ h
        denom = assign.sum(dim=0).unsqueeze(-1).clamp_min(1e-6)
        concept = concept / denom
        rel = assign @ concept
        return h + self.scale * self.out(rel)


class LightweightBackbone(nn.Module):
    def __init__(
        self,
        stocks: int,
        time_steps: int,
        channels: int,
        hidden: int = 16,
        kind: str = "lstm",
        relation: str | None = None,
        experts: int = 0,
    ):
        super().__init__()
        self.encoder = TemporalEncoder(channels, hidden=hidden, kind=kind, time_steps=time_steps)
        self.relation = LatentRelation(stocks, hidden, concepts=8, mode=relation or "concept") if relation else None
        self.experts = experts
        if experts > 0:
            self.expert_heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(experts)])
            self.gate = nn.Sequential(nn.Linear(hidden, experts), nn.Softmax(dim=-1))
        else:
            self.head = nn.Linear(hidden, 1)

    def forward_score(self, inputs: torch.Tensor) -> torch.Tensor:
        h = self.encoder(inputs)
        if self.relation is not None:
            h = self.relation(h)
        if self.experts > 0:
            weights = self.gate(h)
            preds = torch.cat([head(h) for head in self.expert_heads], dim=1)
            score = (weights * preds).sum(dim=1, keepdim=True)
        else:
            score = self.head(h)
        return score

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_price = inputs[:, -1, -1:].clamp_min(1e-6)
        return base_price * (1.0 + self.forward_score(inputs))


class PRISMWrapper(nn.Module):
    def __init__(
        self,
        backbone: LightweightBackbone,
        residual_shrink: float = 0.35,
        agreement_temperature: float = 2.0,
        jump_mad_multiplier: float = 3.0,
        ridge: float = 1e-3,
    ):
        super().__init__()
        self.backbone = backbone
        self.residual_shrink = float(residual_shrink)
        self.agreement_temperature = float(agreement_temperature)
        self.jump_mad_multiplier = float(jump_mad_multiplier)
        self.ridge = float(ridge)

    def robust_split(self, close: torch.Tensor, eps: float = 1e-6):
        log_close = torch.log(close.abs().clamp_min(eps))
        raw_returns = log_close[:, 1:] - log_close[:, :-1]
        med = raw_returns.median(dim=1, keepdim=True).values
        mad = (raw_returns - med).abs().median(dim=1, keepdim=True).values.clamp_min(eps)
        tau = (self.jump_mad_multiplier * 1.4826 * mad).clamp_min(eps)
        continuous = med + tau * torch.tanh((raw_returns - med) / tau)
        jump = raw_returns - continuous
        reverse_cumsum = torch.flip(torch.cumsum(torch.flip(continuous, dims=[1]), dim=1), dims=[1])
        denoised_log = torch.cat([log_close[:, -1:] - reverse_cumsum, log_close[:, -1:]], dim=1)
        return torch.exp(denoised_log), raw_returns, jump

    def confounder_proxy(self, inputs: torch.Tensor) -> torch.Tensor:
        close = inputs[:, :, -1]
        neg_close = zscore_cross_section(-close[:, -1:])
        raw_vol = (close[:, 1:] - close[:, :-1]).std(dim=1, unbiased=False, keepdim=True)
        neg_raw_vol = zscore_cross_section(-raw_vol)
        return zscore_cross_section(neg_close + neg_raw_vol)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        denoised_close, returns, jump = self.robust_split(inputs[:, :, -1], eps=eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        local_score = (self.backbone(denoised_inputs) - base_price) / base_price
        proxy = self.confounder_proxy(inputs)

        denom = proxy.square().sum(dim=0, keepdim=True).clamp_min(eps) + self.ridge
        proxy_component = proxy * ((proxy.t() @ local_score) / denom)
        residual = local_score - proxy_component

        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        jump_abs = jump.abs()
        jump_intensity = zscore_cross_section(0.5 * jump_abs[:, -1:] + 0.5 * jump_abs.mean(dim=1, keepdim=True))
        event_risk = zscore_cross_section(vol + jump_intensity)
        event_gate = 1.0 - self.residual_shrink * torch.sigmoid(event_risk)
        consensus_gate = 0.5 + 0.5 * torch.sigmoid(
            self.agreement_temperature * proxy * zscore_cross_section(residual)
        )
        score = proxy_component + event_gate * consensus_gate * residual
        return base_price * (1.0 + score)


class ModuleWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, preprocessor: str | None = None, features: int | None = None, time_steps: int | None = None):
        super().__init__()
        self.backbone = backbone
        self.preprocessor = build_preprocessor(preprocessor, features=features, time_steps=time_steps)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_price = inputs[:, -1, -1:].clamp_min(1e-6)
        processed = self.preprocessor(inputs)
        if hasattr(self.backbone, "forward_score"):
            score = self.backbone.forward_score(processed)
            if hasattr(self.preprocessor, "last_mu") and hasattr(self.preprocessor, "last_sigma"):
                score = self.preprocessor.last_mu + self.preprocessor.last_sigma * score
            return base_price * (1.0 + score)
        prediction = self.backbone(processed)
        processed_base = processed[:, -1, -1:].clamp_min(1e-6)
        score = (prediction - processed_base) / processed_base
        return base_price * (1.0 + score)


def build_backbone(name: str, stocks: int, time_steps: int, channels: int, hidden: int = 16) -> nn.Module:
    name = name.lower().replace("-", "_")
    if name == "mlp":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="mlp")
    if name == "lstm":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="lstm")
    if name == "gru":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="gru")
    if name == "alstm":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="alstm")
    if name == "transformer":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="transformer")
    if name == "patchtst":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="patchtst")
    if name == "hiats":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="hiats")
    if name == "lstm_rgcn":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="lstm", relation="concept")
    if name == "rsr":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="lstm", relation="rsr")
    if name == "sthan_sr":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="transformer", relation="concept")
    if name == "hist":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="alstm", relation="concept")
    if name == "estimate":
        return LightweightBackbone(stocks, time_steps, channels, hidden=hidden, kind="gru", relation="concept", experts=3)
    raise ValueError(f"Unknown lightweight backbone: {name}")


def build_model(
    name: str,
    stocks: int,
    time_steps: int,
    channels: int,
    hidden: int,
    use_prism: bool,
    preprocess: str | None = None,
) -> nn.Module:
    backbone = build_backbone(name, stocks, time_steps, channels, hidden=hidden)
    if preprocess is not None:
        backbone = ModuleWrapper(backbone, preprocessor=preprocess, features=channels, time_steps=time_steps)
    if use_prism:
        return PRISMWrapper(backbone)
    return backbone
