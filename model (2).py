import torch
import torch.nn as nn
import torch.nn.functional as F

acv = nn.GELU()


def get_loss(prediction, ground_truth, base_price, mask, batch_size, alpha):
    device = prediction.device
    all_one = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
    return_ratio = torch.div(torch.sub(prediction, base_price), base_price)
    reg_loss = F.mse_loss(return_ratio * mask, ground_truth * mask)
    pre_pw_dif = torch.sub(return_ratio @ all_one.t(), all_one @ return_ratio.t())
    gt_pw_dif = torch.sub(all_one @ ground_truth.t(), ground_truth @ all_one.t())
    mask_pw = mask @ mask.t()
    rank_loss = torch.mean(F.relu(pre_pw_dif * gt_pw_dif * mask_pw))
    loss = reg_loss + alpha * rank_loss
    return loss, reg_loss, rank_loss, return_ratio


def get_ic_aligned_loss(prediction, ground_truth, base_price, mask, batch_size, alpha):
    device = prediction.device
    all_one = torch.ones(batch_size, 1, dtype=torch.float32, device=device)
    return_ratio = torch.div(torch.sub(prediction, base_price), base_price)
    reg_loss = F.mse_loss(return_ratio * mask, ground_truth * mask)

    count = mask.sum().clamp_min(1.0)
    pred_mean = (return_ratio * mask).sum(dim=0, keepdim=True) / count
    gt_mean = (ground_truth * mask).sum(dim=0, keepdim=True) / count
    pred_centered = (return_ratio - pred_mean) * mask
    gt_centered = (ground_truth - gt_mean) * mask
    corr = (pred_centered * gt_centered).sum()
    corr = corr / (
        pred_centered.square().sum().sqrt() * gt_centered.square().sum().sqrt()
    ).clamp_min(1e-6)
    corr_loss = 1.0 - corr

    pre_pw_dif = torch.sub(return_ratio @ all_one.t(), all_one @ return_ratio.t())
    gt_pw_dif = torch.sub(all_one @ ground_truth.t(), ground_truth @ all_one.t())
    mask_pw = mask @ mask.t()
    # Note: pre_pw_dif[i,j] = pred_i - pred_j and gt_pw_dif[i,j] = gt_j - gt_i,
    # so pre_pw_dif * gt_pw_dif already equals -(pred_i - pred_j)(gt_i - gt_j).
    # The earlier extra negation flipped this into a penalty on correctly
    # ordered pairs; paper Eq.(15) is max(0, -(pred_i - pred_j)(gt_i - gt_j)).
    rank_loss = torch.mean(F.relu(pre_pw_dif * gt_pw_dif) * mask_pw)
    loss = reg_loss + reg_loss.detach() * corr_loss + alpha * rank_loss
    return loss, reg_loss, rank_loss, return_ratio


class MixerBlock(nn.Module):
    def __init__(self, mlp_dim, hidden_dim, dropout=0.0):
        super(MixerBlock, self).__init__()
        self.dropout = dropout
        self.dense_1 = nn.Linear(mlp_dim, hidden_dim)
        self.dense_2 = nn.Linear(hidden_dim, mlp_dim)

    def forward(self, x):
        x = self.dense_1(x)
        x = acv(x)
        if self.dropout != 0.0:
            x = F.dropout(x, p=self.dropout)
        x = self.dense_2(x)
        if self.dropout != 0.0:
            x = F.dropout(x, p=self.dropout)
        return x


class TriU(nn.Module):
    def __init__(self, time_step):
        super(TriU, self).__init__()
        self.time_step = time_step
        self.triU = nn.ParameterList([nn.Linear(i + 1, 1) for i in range(time_step)])

    def forward(self, inputs):
        x = self.triU[0](inputs[:, :, 0].unsqueeze(-1))
        for i in range(1, self.time_step):
            x = torch.cat([x, self.triU[i](inputs[:, :, 0 : i + 1])], dim=-1)
        return x


class Mixer2dTriU(nn.Module):
    def __init__(self, time_steps, channels):
        super(Mixer2dTriU, self).__init__()
        self.LN_1 = nn.LayerNorm([time_steps, channels])
        self.LN_2 = nn.LayerNorm([time_steps, channels])
        self.timeMixer = TriU(time_steps)
        self.channelMixer = MixerBlock(channels, channels)

    def forward(self, inputs):
        x = self.LN_1(inputs)
        x = x.permute(0, 2, 1)
        x = self.timeMixer(x)
        x = x.permute(0, 2, 1)

        x = self.LN_2(x + inputs)
        y = self.channelMixer(x)
        return x + y


class MultTime2dMixer(nn.Module):
    def __init__(self, time_step, channel, scale_dim=8):
        super(MultTime2dMixer, self).__init__()
        self.mix_layer = Mixer2dTriU(time_step, channel)
        self.scale_mix_layer = Mixer2dTriU(scale_dim, channel)

    def forward(self, inputs, y):
        y = self.scale_mix_layer(y)
        x = self.mix_layer(inputs)
        return torch.cat([inputs, x, y], dim=1)


class NoGraphMixer(nn.Module):
    def __init__(self, stocks, hidden_dim=20):
        super(NoGraphMixer, self).__init__()
        self.dense1 = nn.Linear(stocks, hidden_dim)
        self.activation = nn.Hardswish()
        self.dense2 = nn.Linear(hidden_dim, stocks)
        self.layer_norm_stock = nn.LayerNorm(stocks)

    def forward(self, inputs):
        x = inputs.permute(1, 0)
        x = self.layer_norm_stock(x)
        x = self.dense1(x)
        x = self.activation(x)
        x = self.dense2(x)
        return x.permute(1, 0)


class StockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(StockMixer, self).__init__()
        scale_dim = max(1, time_steps // 2)
        total_steps = time_steps * 2 + scale_dim
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(total_steps, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)
        self.stock_mixer = NoGraphMixer(stocks, market)
        self.time_fc_ = nn.Linear(total_steps, 1)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        y = self.channel_fc(y).squeeze(-1)

        z = self.stock_mixer(y)
        y = self.time_fc(y)
        z = self.time_fc_(z)
        return y + z


class LocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(LocalStockMixer, self).__init__()
        scale_dim = max(1, time_steps // 2)
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        y = self.channel_fc(y).squeeze(-1)
        return self.time_fc(y)


def make_orthogonal_temporal_basis(length, max_freq=3):
    t = torch.linspace(-1.0, 1.0, steps=length)
    cols = [torch.ones_like(t), t]
    if length >= 3:
        cols.append(t.square() - t.square().mean())
    for freq in range(1, min(max_freq, max(1, length // 2)) + 1):
        phase = torch.pi * freq * (t + 1.0)
        cols.append(torch.sin(phase))
        cols.append(torch.cos(phase))
    basis = torch.stack(cols, dim=1)
    q, _ = torch.linalg.qr(basis, mode="reduced")
    return q.t().contiguous()


class PeriodicJumpIDLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(PeriodicJumpIDLocalStockMixer, self).__init__()
        self.local = LocalStockMixer(stocks, time_steps, channels, market, scale)
        self.id_embedding = nn.Embedding(stocks, 8)
        self.register_buffer("price_basis", make_orthogonal_temporal_basis(time_steps))
        self.register_buffer("return_basis", make_orthogonal_temporal_basis(time_steps - 1))
        aux_dim = self.price_basis.shape[0] + 2 * self.return_basis.shape[0] + 4
        self.id_gate = nn.Linear(8, aux_dim)
        self.aux_mlp = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.aux_scale = nn.Parameter(torch.tensor(0.08))

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        local_price = self.local(inputs)
        local_score = (local_price - base_price) / base_price

        close = inputs[:, :, -1].abs().clamp_min(eps)
        log_close = torch.log(close)
        log_close = (log_close - log_close.mean(dim=1, keepdim=True))
        log_close = log_close / log_close.std(dim=1, unbiased=False, keepdim=True).clamp_min(eps)
        trend_cycle = log_close @ self.price_basis.t()

        returns = log_close[:, 1:] - log_close[:, :-1]
        med = returns.median(dim=1, keepdim=True).values
        mad = (returns - med).abs().median(dim=1, keepdim=True).values.clamp_min(eps)
        tau = (3.0 * 1.4826 * mad).clamp_min(eps)
        continuous = med + tau * torch.tanh((returns - med) / tau)
        jump = returns - continuous
        continuous_coeff = continuous @ self.return_basis.t()
        jump_coeff = jump @ self.return_basis.t()
        jump_abs = jump.abs()
        jump_stats = torch.cat(
            [
                jump[:, -1:],
                jump_abs[:, -1:],
                jump_abs.mean(dim=1, keepdim=True),
                jump_abs.max(dim=1, keepdim=True).values,
            ],
            dim=1,
        )

        aux = torch.cat([trend_cycle, continuous_coeff, jump_coeff, jump_stats], dim=1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        ids = torch.arange(inputs.shape[0], device=inputs.device).clamp_max(self.id_embedding.num_embeddings - 1)
        id_gate = 0.75 + 0.50 * torch.sigmoid(self.id_gate(self.id_embedding(ids)))
        aux_score = self.aux_mlp(aux * id_gate)
        aux_score = zscore_cross_section(aux_score)

        local_rank = zscore_cross_section(local_score.detach())
        agreement_gate = torch.sigmoid(2.0 * local_rank * aux_score)
        pure_score = local_score + self.aux_scale.clamp(0.0, 0.3) * agreement_gate * aux_score
        return base_price * (1.0 + pure_score)


class RobustPeriodicJumpIDLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(RobustPeriodicJumpIDLocalStockMixer, self).__init__()
        self.local = LocalStockMixer(stocks, time_steps, channels, market, scale)
        self.id_embedding = nn.Embedding(stocks, 8)
        self.register_buffer("price_basis", make_orthogonal_temporal_basis(time_steps))
        self.register_buffer("return_basis", make_orthogonal_temporal_basis(time_steps - 1))
        aux_dim = self.price_basis.shape[0] + 2 * self.return_basis.shape[0] + 4
        self.id_gate = nn.Linear(8, aux_dim)
        self.aux_mlp = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.aux_scale = nn.Parameter(torch.tensor(0.06))

    def robust_close_path(self, close, eps=1e-6):
        log_close = torch.log(close.abs().clamp_min(eps))
        raw_returns = log_close[:, 1:] - log_close[:, :-1]
        med = raw_returns.median(dim=1, keepdim=True).values
        mad = (raw_returns - med).abs().median(dim=1, keepdim=True).values.clamp_min(eps)
        tau = (3.0 * 1.4826 * mad).clamp_min(eps)
        continuous = med + tau * torch.tanh((raw_returns - med) / tau)
        jump = raw_returns - continuous
        denoised_log = torch.empty_like(log_close)
        denoised_log[:, -1:] = log_close[:, -1:]
        for t in range(close.shape[1] - 2, -1, -1):
            denoised_log[:, t : t + 1] = denoised_log[:, t + 1 : t + 2] - continuous[:, t : t + 1]
        return torch.exp(denoised_log), log_close, continuous, jump

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        close = inputs[:, :, -1]
        denoised_close, log_close, continuous, jump = self.robust_close_path(close, eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price

        normalized_log_close = log_close - log_close.mean(dim=1, keepdim=True)
        normalized_log_close = normalized_log_close / normalized_log_close.std(
            dim=1, unbiased=False, keepdim=True
        ).clamp_min(eps)
        trend_cycle = normalized_log_close @ self.price_basis.t()
        continuous_coeff = continuous @ self.return_basis.t()
        jump_coeff = jump @ self.return_basis.t()
        jump_abs = jump.abs()
        jump_stats = torch.cat(
            [
                jump[:, -1:],
                jump_abs[:, -1:],
                jump_abs.mean(dim=1, keepdim=True),
                jump_abs.max(dim=1, keepdim=True).values,
            ],
            dim=1,
        )
        aux = torch.cat([trend_cycle, continuous_coeff, jump_coeff, jump_stats], dim=1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        ids = torch.arange(inputs.shape[0], device=inputs.device).clamp_max(self.id_embedding.num_embeddings - 1)
        id_gate = 0.75 + 0.50 * torch.sigmoid(self.id_gate(self.id_embedding(ids)))
        aux_score = zscore_cross_section(self.aux_mlp(aux * id_gate))

        local_rank = zscore_cross_section(local_score.detach())
        agreement_gate = torch.sigmoid(2.0 * local_rank * aux_score)
        pure_score = local_score + self.aux_scale.clamp(0.0, 0.3) * agreement_gate * aux_score
        return base_price * (1.0 + pure_score)


class StableAnchorRobustPeriodicJumpIDLocalStockMixer(RobustPeriodicJumpIDLocalStockMixer):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(StableAnchorRobustPeriodicJumpIDLocalStockMixer, self).__init__(
            stocks, time_steps, channels, market, scale
        )
        self.anchor_scale = nn.Parameter(torch.tensor(0.03))

    def stable_anchor(self, inputs, eps=1e-6):
        close = inputs[:, :, -1].abs().clamp_min(eps)
        log_close = torch.log(close)
        returns = log_close[:, 1:] - log_close[:, :-1]
        neg_close = zscore_cross_section(-close[:, -1:])
        reversal = zscore_cross_section(-returns[:, -1:])
        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        return zscore_cross_section(neg_close + 0.25 * reversal - 0.10 * vol)

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        close = inputs[:, :, -1]
        denoised_close, log_close, continuous, jump = self.robust_close_path(close, eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price
        anchor_score = self.stable_anchor(inputs, eps)

        normalized_log_close = log_close - log_close.mean(dim=1, keepdim=True)
        normalized_log_close = normalized_log_close / normalized_log_close.std(
            dim=1, unbiased=False, keepdim=True
        ).clamp_min(eps)
        trend_cycle = normalized_log_close @ self.price_basis.t()
        continuous_coeff = continuous @ self.return_basis.t()
        jump_coeff = jump @ self.return_basis.t()
        jump_abs = jump.abs()
        jump_stats = torch.cat(
            [
                jump[:, -1:],
                jump_abs[:, -1:],
                jump_abs.mean(dim=1, keepdim=True),
                jump_abs.max(dim=1, keepdim=True).values,
            ],
            dim=1,
        )
        aux = torch.cat([trend_cycle, continuous_coeff, jump_coeff, jump_stats], dim=1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        ids = torch.arange(inputs.shape[0], device=inputs.device).clamp_max(self.id_embedding.num_embeddings - 1)
        id_gate = 0.75 + 0.50 * torch.sigmoid(self.id_gate(self.id_embedding(ids)))
        aux_score = zscore_cross_section(self.aux_mlp(aux * id_gate))

        local_rank = zscore_cross_section(local_score.detach())
        anchor_gate = torch.sigmoid(2.0 * local_rank * anchor_score)
        aux_gate = torch.sigmoid(2.0 * local_rank * aux_score)
        pure_score = local_score
        pure_score = pure_score + self.anchor_scale.clamp(0.0, 0.2) * anchor_gate * anchor_score
        pure_score = pure_score + self.aux_scale.clamp(0.0, 0.3) * aux_gate * aux_score
        return base_price * (1.0 + pure_score)


class CalibratedAnchorRobustLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(CalibratedAnchorRobustLocalStockMixer, self).__init__()
        self.local = LocalStockMixer(stocks, time_steps, channels, market, scale)
        self.anchor_mix = 0.35
        self.jump_mad_multiplier = 3.0
        self.ridge = 1e-3

    def robust_close_path(self, close, eps=1e-6):
        log_close = torch.log(close.abs().clamp_min(eps))
        raw_returns = log_close[:, 1:] - log_close[:, :-1]
        med = raw_returns.median(dim=1, keepdim=True).values
        mad = (raw_returns - med).abs().median(dim=1, keepdim=True).values.clamp_min(eps)
        tau = (self.jump_mad_multiplier * 1.4826 * mad).clamp_min(eps)
        continuous = med + tau * torch.tanh((raw_returns - med) / tau)
        reverse_cumsum = torch.flip(torch.cumsum(torch.flip(continuous, dims=[1]), dim=1), dims=[1])
        denoised_log = torch.cat([log_close[:, -1:] - reverse_cumsum, log_close[:, -1:]], dim=1)
        return torch.exp(denoised_log)

    def stable_anchor(self, inputs, eps=1e-6):
        close = inputs[:, :, -1].abs().clamp_min(eps)
        log_close = torch.log(close)
        returns = log_close[:, 1:] - log_close[:, :-1]
        neg_close = zscore_cross_section(-close[:, -1:])
        reversal = zscore_cross_section(-returns[:, -1:])
        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        return zscore_cross_section(neg_close + 0.25 * reversal - 0.10 * vol)

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = self.robust_close_path(inputs[:, :, -1], eps)

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price
        anchor_score = self.stable_anchor(inputs, eps)

        local_rank = zscore_cross_section(local_score.detach())
        local_scale = local_score.detach().std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        anchor_gate = torch.sigmoid(2.0 * local_rank * anchor_score)
        pure_score = local_score + self.anchor_mix * local_scale * anchor_gate * anchor_score
        return base_price * (1.0 + pure_score)


class AnchorResidualRiskGateLocalStockMixer(CalibratedAnchorRobustLocalStockMixer):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(AnchorResidualRiskGateLocalStockMixer, self).__init__(stocks, time_steps, channels, market, scale)
        self.residual_shrink = 0.30

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = self.robust_close_path(inputs[:, :, -1], eps)

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price
        anchor_score = self.stable_anchor(inputs, eps)

        denom = (anchor_score.square().sum(dim=0, keepdim=True) + self.ridge).clamp_min(eps)
        anchor_component = anchor_score * ((anchor_score.t() @ local_score) / denom)
        residual_score = local_score - anchor_component

        close = inputs[:, :, -1].abs().clamp_min(eps)
        returns = torch.log(close[:, 1:]) - torch.log(close[:, :-1])
        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        residual_confidence = 1.0 - self.residual_shrink * torch.sigmoid(vol)

        local_rank = zscore_cross_section(local_score.detach())
        local_scale = local_score.detach().std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        anchor_gate = torch.sigmoid(2.0 * local_rank * anchor_score)
        pure_score = anchor_component + residual_confidence * residual_score
        pure_score = pure_score + self.anchor_mix * local_scale * anchor_gate * anchor_score
        return base_price * (1.0 + pure_score)


class EventRiskAnchorLocalStockMixer(CalibratedAnchorRobustLocalStockMixer):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(EventRiskAnchorLocalStockMixer, self).__init__(stocks, time_steps, channels, market, scale)
        self.residual_shrink = 0.35
        self.agreement_temperature = 2.0

    def robust_split(self, close, eps=1e-6):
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

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        denoised_close, returns, jump = self.robust_split(inputs[:, :, -1], eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price
        anchor_score = self.stable_anchor(inputs, eps)

        denom = (anchor_score.square().sum(dim=0, keepdim=True) + self.ridge).clamp_min(eps)
        anchor_component = anchor_score * ((anchor_score.t() @ local_score) / denom)
        residual_score = local_score - anchor_component

        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        jump_abs = jump.abs()
        jump_intensity = zscore_cross_section(
            0.5 * jump_abs[:, -1:] + 0.5 * jump_abs.mean(dim=1, keepdim=True)
        )
        event_risk = zscore_cross_section(vol + jump_intensity)
        residual_confidence = 1.0 - self.residual_shrink * torch.sigmoid(event_risk)

        local_rank = zscore_cross_section(local_score.detach())
        local_scale = local_score.detach().std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        anchor_gate = torch.sigmoid(2.0 * local_rank * anchor_score)
        pure_score = anchor_component + residual_confidence * residual_score
        pure_score = pure_score + self.anchor_mix * local_scale * anchor_gate * anchor_score
        return base_price * (1.0 + pure_score)


class LowVarianceEventAnchorLocalStockMixer(EventRiskAnchorLocalStockMixer):
    def stable_anchor(self, inputs, eps=1e-6):
        close = inputs[:, :, -1].abs().clamp_min(eps)
        log_close = torch.log(close)
        returns = log_close[:, 1:] - log_close[:, :-1]
        neg_close = zscore_cross_section(-close[:, -1:])
        neg_vol = zscore_cross_section(-returns.std(dim=1, unbiased=False, keepdim=True))
        return zscore_cross_section(neg_close + neg_vol)


class RawVolLowVarianceEventAnchorLocalStockMixer(EventRiskAnchorLocalStockMixer):
    def stable_anchor(self, inputs, eps=1e-6):
        close = inputs[:, :, -1]
        neg_close = zscore_cross_section(-close[:, -1:])
        raw_vol = (close[:, 1:] - close[:, :-1]).std(dim=1, unbiased=False, keepdim=True)
        neg_raw_vol = zscore_cross_section(-raw_vol)
        return zscore_cross_section(neg_close + neg_raw_vol)


class AgreementLowVarianceEventAnchorLocalStockMixer(RawVolLowVarianceEventAnchorLocalStockMixer):
    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        denoised_close, returns, jump = self.robust_split(inputs[:, :, -1], eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        local_price = self.local(denoised_inputs)
        local_score = (local_price - base_price) / base_price
        anchor_score = self.stable_anchor(inputs, eps)

        denom = (anchor_score.square().sum(dim=0, keepdim=True) + self.ridge).clamp_min(eps)
        anchor_component = anchor_score * ((anchor_score.t() @ local_score) / denom)
        residual_score = local_score - anchor_component

        vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True))
        jump_abs = jump.abs()
        jump_intensity = zscore_cross_section(
            0.5 * jump_abs[:, -1:] + 0.5 * jump_abs.mean(dim=1, keepdim=True)
        )
        event_risk = zscore_cross_section(vol + jump_intensity)
        event_confidence = 1.0 - self.residual_shrink * torch.sigmoid(event_risk)
        residual_rank = zscore_cross_section(residual_score.detach())
        agreement_confidence = 0.5 + 0.5 * torch.sigmoid(
            self.agreement_temperature * anchor_score * residual_rank
        )
        residual_confidence = event_confidence * agreement_confidence

        local_rank = zscore_cross_section(local_score.detach())
        local_scale = local_score.detach().std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        anchor_gate = torch.sigmoid(2.0 * local_rank * anchor_score)
        pure_score = anchor_component + residual_confidence * residual_score
        pure_score = pure_score + self.anchor_mix * local_scale * anchor_gate * anchor_score
        return base_price * (1.0 + pure_score)


class IDCalibratedRobustPeriodicJumpLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(IDCalibratedRobustPeriodicJumpLocalStockMixer, self).__init__()
        scale_dim = 8
        total_steps = time_steps * 2 + scale_dim
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(total_steps, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)
        self.id_embedding = nn.Embedding(stocks, 8)
        self.hidden_gate = nn.Linear(8, total_steps)
        self.hidden_bias = nn.Linear(8, total_steps)
        nn.init.zeros_(self.hidden_gate.weight)
        nn.init.zeros_(self.hidden_gate.bias)
        nn.init.zeros_(self.hidden_bias.weight)
        nn.init.zeros_(self.hidden_bias.bias)

        self.register_buffer("price_basis", make_orthogonal_temporal_basis(time_steps))
        self.register_buffer("return_basis", make_orthogonal_temporal_basis(time_steps - 1))
        aux_dim = self.price_basis.shape[0] + 2 * self.return_basis.shape[0] + 4
        self.id_gate = nn.Linear(8, aux_dim)
        nn.init.zeros_(self.id_gate.weight)
        nn.init.zeros_(self.id_gate.bias)
        self.aux_mlp = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.aux_scale = nn.Parameter(torch.tensor(0.05))

    def robust_close_path(self, close, eps=1e-6):
        log_close = torch.log(close.abs().clamp_min(eps))
        raw_returns = log_close[:, 1:] - log_close[:, :-1]
        med = raw_returns.median(dim=1, keepdim=True).values
        mad = (raw_returns - med).abs().median(dim=1, keepdim=True).values.clamp_min(eps)
        tau = (3.0 * 1.4826 * mad).clamp_min(eps)
        continuous = med + tau * torch.tanh((raw_returns - med) / tau)
        jump = raw_returns - continuous
        denoised_log = torch.empty_like(log_close)
        denoised_log[:, -1:] = log_close[:, -1:]
        for t in range(close.shape[1] - 2, -1, -1):
            denoised_log[:, t : t + 1] = denoised_log[:, t + 1 : t + 2] - continuous[:, t : t + 1]
        return torch.exp(denoised_log), log_close, continuous, jump

    def forward(self, inputs):
        eps = 1e-6
        base_price = inputs[:, -1, -1:].clamp_min(eps)
        close = inputs[:, :, -1]
        denoised_close, log_close, continuous, jump = self.robust_close_path(close, eps)
        denoised_inputs = inputs.clone()
        denoised_inputs[:, :, -1] = denoised_close

        x = denoised_inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        hidden = self.mixer(denoised_inputs, x)
        hidden = self.channel_fc(hidden).squeeze(-1)

        ids = torch.arange(inputs.shape[0], device=inputs.device).clamp_max(self.id_embedding.num_embeddings - 1)
        stock_id = self.id_embedding(ids)
        hidden = hidden * (1.0 + 0.10 * torch.tanh(self.hidden_gate(stock_id)))
        hidden = hidden + 0.02 * torch.tanh(self.hidden_bias(stock_id))
        local_price = self.time_fc(hidden)
        local_score = (local_price - base_price) / base_price

        normalized_log_close = log_close - log_close.mean(dim=1, keepdim=True)
        normalized_log_close = normalized_log_close / normalized_log_close.std(
            dim=1, unbiased=False, keepdim=True
        ).clamp_min(eps)
        trend_cycle = normalized_log_close @ self.price_basis.t()
        continuous_coeff = continuous @ self.return_basis.t()
        jump_coeff = jump @ self.return_basis.t()
        jump_abs = jump.abs()
        jump_stats = torch.cat(
            [
                jump[:, -1:],
                jump_abs[:, -1:],
                jump_abs.mean(dim=1, keepdim=True),
                jump_abs.max(dim=1, keepdim=True).values,
            ],
            dim=1,
        )
        aux = torch.cat([trend_cycle, continuous_coeff, jump_coeff, jump_stats], dim=1)
        aux = torch.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0)
        id_gate = 0.75 + 0.50 * torch.sigmoid(self.id_gate(stock_id))
        aux_score = zscore_cross_section(self.aux_mlp(aux * id_gate))

        local_rank = zscore_cross_section(local_score.detach())
        agreement_gate = torch.sigmoid(2.0 * local_rank * aux_score)
        pure_score = local_score + self.aux_scale.clamp(0.0, 0.3) * agreement_gate * aux_score
        return base_price * (1.0 + pure_score)


def realized_vol_factor(inputs, eps=1e-6):
    close = inputs[:, :, -1]
    returns = (close[:, 1:] - close[:, :-1]) / (close[:, :-1].abs() + eps)
    returns = torch.nan_to_num(returns, nan=0.0, posinf=0.2, neginf=-0.2).clamp(-0.2, 0.2)
    vol = returns.std(dim=1, unbiased=False, keepdim=True)
    vol = vol - vol.mean(dim=0, keepdim=True)
    return vol / vol.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)


def zscore_cross_section(x, eps=1e-6):
    x = x - x.mean(dim=0, keepdim=True)
    return x / x.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)


def residualized_vol_factor(inputs, eps=1e-6):
    close = inputs[:, :, -1]
    returns = (close[:, 1:] - close[:, :-1]) / (close[:, :-1].abs() + eps)
    returns = torch.nan_to_num(returns, nan=0.0, posinf=0.2, neginf=-0.2).clamp(-0.2, 0.2)
    vol = zscore_cross_section(returns.std(dim=1, unbiased=False, keepdim=True), eps)
    neg_close = zscore_cross_section(-close[:, -1:].detach(), eps)
    neg_ret1 = zscore_cross_section(-returns[:, -1:].detach(), eps)
    style = torch.cat([neg_close, neg_ret1], dim=1)
    gram = style.t() @ style
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coef = torch.linalg.solve(gram + 1e-3 * eye, style.t() @ vol)
    residual = vol - style @ coef
    return zscore_cross_section(residual, eps)


def orthogonalize_against_factor(hidden, factor, eps=1e-6):
    factor = factor.detach()
    denom = factor.square().sum(dim=0, keepdim=True).clamp_min(eps)
    projection = factor @ ((factor.t() @ hidden) / denom)
    return hidden - projection


def style_factor_matrix(inputs, eps=1e-6):
    close = inputs[:, :, -1]
    returns = (close[:, 1:] - close[:, :-1]) / (close[:, :-1].abs() + eps)
    returns = torch.nan_to_num(returns, nan=0.0, posinf=0.2, neginf=-0.2).clamp(-0.2, 0.2)
    last_close = close[:, -1:]
    neg_close = -last_close
    reversal = -returns[:, -1:]
    momentum = (last_close - close[:, :1]) / (close[:, :1].abs() + eps)
    vol = returns.std(dim=1, unbiased=False, keepdim=True)
    market_ret = returns.mean(dim=0, keepdim=True)
    stock_ret_centered = returns - returns.mean(dim=1, keepdim=True)
    market_centered = market_ret - market_ret.mean(dim=1, keepdim=True)
    beta = (stock_ret_centered * market_centered).sum(dim=1, keepdim=True)
    beta = beta / market_centered.square().sum(dim=1, keepdim=True).clamp_min(eps)
    illiquidity = vol / last_close.abs().clamp_min(eps)
    factors = [neg_close, reversal, momentum, vol, beta, illiquidity]
    factors = [zscore_cross_section(f.detach(), eps) for f in factors]
    return torch.nan_to_num(torch.cat(factors, dim=1), nan=0.0, posinf=0.0, neginf=0.0)


def orthogonalize_against_factors(signal, factors, ridge=1e-3):
    factors = factors.detach()
    gram = factors.t() @ factors
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coef = torch.linalg.solve(gram + ridge * eye, factors.t() @ signal)
    return signal - factors @ coef


class StyleNeutralStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(StyleNeutralStockMixer, self).__init__()
        scale_dim = 8
        total_steps = time_steps * 2 + scale_dim
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(total_steps, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)
        self.stock_mixer = NoGraphMixer(stocks, market)
        self.time_fc_ = nn.Linear(total_steps, 1)
        self.relation_scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, inputs):
        base_price = inputs[:, -1, -1:].clamp_min(1e-6)
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        hidden = self.mixer(inputs, x)
        hidden = self.channel_fc(hidden).squeeze(-1)

        local_price = self.time_fc(hidden)
        local_score = (local_price - base_price) / base_price

        relation_hidden = self.stock_mixer(hidden)
        relation_price = self.time_fc_(relation_hidden)
        relation_score = relation_price / base_price
        relation_score = orthogonalize_against_factors(relation_score, style_factor_matrix(inputs))

        local_rank = zscore_cross_section(local_score.detach())
        relation_rank = zscore_cross_section(relation_score)
        agreement_gate = torch.sigmoid(2.0 * local_rank * relation_rank)
        pure_score = local_score + self.relation_scale.clamp(-0.5, 0.5) * agreement_gate * relation_score
        return base_price * (1.0 + pure_score)


class VolOrthogonalLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(VolOrthogonalLocalStockMixer, self).__init__()
        scale_dim = 8
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        hidden = self.channel_fc(y).squeeze(-1)
        vol = realized_vol_factor(inputs)
        hidden = orthogonalize_against_factor(hidden, vol)
        return self.time_fc(hidden)


class ResidualVolOrthogonalLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(ResidualVolOrthogonalLocalStockMixer, self).__init__()
        scale_dim = 8
        self.mixer = MultTime2dMixer(time_steps, channels, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        hidden = self.channel_fc(y).squeeze(-1)
        residual_vol = residualized_vol_factor(inputs)
        hidden = orthogonalize_against_factor(hidden, residual_vol)
        return self.time_fc(hidden)


class ResidualVolScoreOrthogonalLocalStockMixer(nn.Module):
    def __init__(self, stocks, time_steps, channels, market, scale):
        super(ResidualVolScoreOrthogonalLocalStockMixer, self).__init__()
        self.local = LocalStockMixer(stocks, time_steps, channels, market, scale)

    def forward(self, inputs):
        base_price = inputs[:, -1, -1:].clamp_min(1e-6)
        raw_price = self.local(inputs)
        score = (raw_price - base_price) / base_price
        residual_vol = residualized_vol_factor(inputs)
        pure_score = orthogonalize_against_factor(score, residual_vol)
        return base_price * (1.0 + pure_score)
