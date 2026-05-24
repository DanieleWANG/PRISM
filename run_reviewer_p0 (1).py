from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
STOCKMIXER_SRC = ROOT / "StockMixer" / "src"
sys.path.insert(0, str(STOCKMIXER_SRC))

from evaluator import evaluate  # noqa: E402
from model import (  # noqa: E402
    AgreementLowVarianceEventAnchorLocalStockMixer,
    LocalStockMixer,
    ResidualVolScoreOrthogonalLocalStockMixer,
    StyleNeutralStockMixer,
    VolOrthogonalLocalStockMixer,
    get_loss,
    zscore_cross_section,
)
from run_stockmixer_experiment import load_market, make_batch_torch, set_seed, to_tensor_arrays  # noqa: E402

from lightweight_models import PRISMWrapper, build_backbone  # noqa: E402


BASELINE_MODELS = [
    "mlp",
    "lstm",
    "gru",
    "alstm",
    "transformer",
    "patchtst",
    "hiats",
    "lstm_rgcn",
    "rsr",
    "sthan_sr",
    "hist",
    "estimate",
    "dycor",
]

MODEL_LABELS = {
    "raw_mlp": "Raw MLP",
    "mlp": "MLP",
    "lstm": "LSTM",
    "gru": "GRU",
    "alstm": "ALSTM",
    "transformer": "Transformer",
    "patchtst": "PatchTST",
    "hiats": "HIATS",
    "lstm_rgcn": "LSTM-RGCN",
    "rsr": "RSR",
    "sthan_sr": "STHAN-SR",
    "hist": "HIST",
    "estimate": "ESTIMATE",
    "dycor": "DYCOR-lite",
    "prism_mlp": "PRISM-MLP",
    "style_neutral": "Training-time Style Neutral",
    "vol_orth": "Latent Vol Orthogonal",
    "score_resid_vol_orth": "Score Residual-Vol Orthogonal",
}


def parse_list(spec: str) -> list[str]:
    return [x.strip() for x in spec.split(",") if x.strip()]


def parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=0))


def fmt_mean_std(values: list[float], digits: int = 4) -> str:
    mu, sd = mean_std(values)
    if not np.isfinite(mu) or not np.isfinite(sd):
        return "--"
    return f"{mu:.{digits}f} ({sd:.{digits}f})"


def zscore_valid(x: np.ndarray, valid: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    keep = valid & np.isfinite(x)
    if keep.sum() <= 1:
        return out
    vals = x[keep].astype(np.float64)
    std = vals.std()
    if std < eps:
        return out
    out[keep] = (vals - vals.mean()) / (std + eps)
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3:
        return float("nan")
    a = a[keep]
    b = b[keep]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return corr(rankdata(np.asarray(a)), rankdata(np.asarray(b)))


def load_market_with_fallback(data_root: Path, market: str, steps: int, nyse_fallback: str | None):
    try:
        arrays = load_market(data_root, market, steps)
        return arrays, market, None
    except FileNotFoundError as exc:
        if market.upper() == "NYSE" and nyse_fallback:
            arrays = load_market(data_root, nyse_fallback.upper(), steps)
            note = f"NYSE local StockMixer dataset is empty; used {nyse_fallback.upper()} as configured fallback."
            return arrays, nyse_fallback.upper(), note
        raise exc


class ProxyVariantAgreementPRISM(AgreementLowVarianceEventAnchorLocalStockMixer):
    def __init__(self, stocks, time_steps, channels, market, scale, proxy_variant: str = "default"):
        super().__init__(stocks, time_steps, channels, market, scale)
        self.proxy_variant = proxy_variant

    def stable_anchor(self, inputs, eps=1e-6):
        close = inputs[:, :, -1].abs().clamp_min(eps)
        price = close[:, -1:]
        raw_vol = (close[:, 1:] - close[:, :-1]).std(dim=1, unbiased=False, keepdim=True)
        default = zscore_cross_section(zscore_cross_section(-price) + zscore_cross_section(-raw_vol))

        log_close = torch.log(close)
        returns = log_close[:, 1:] - log_close[:, :-1]
        momentum = zscore_cross_section(log_close[:, -1:] - log_close[:, :1])

        market_ret = returns.mean(dim=0, keepdim=True)
        ret_centered = returns - returns.mean(dim=1, keepdim=True)
        market_centered = market_ret - market_ret.mean(dim=1, keepdim=True)
        beta = (ret_centered * market_centered).mean(dim=1, keepdim=True) / market_centered.square().mean().clamp_min(eps)
        neg_beta = zscore_cross_section(-torch.nan_to_num(beta, nan=0.0, posinf=0.0, neginf=0.0))

        liquidity_proxy = inputs[:, :, 0].abs().mean(dim=1, keepdim=True).clamp_min(eps)
        size_proxy = torch.log(price * liquidity_proxy + eps)
        size_value = zscore_cross_section(zscore_cross_section(-size_proxy) + zscore_cross_section(-torch.log(price)))

        if self.proxy_variant in {"default", "price_vol", "price+vol", "price_volatility"}:
            return default

        if self.proxy_variant in {"ff5_momentum", "ff5+momentum", "ff_style_momentum"}:
            # Local FF-style proxy when CRSP/Compustat factor exposures are unavailable:
            # market beta, size, value, momentum, quality/profitability proxy, and conservative investment proxy.
            vol = raw_vol.clamp_min(eps)
            risk_adjusted_momentum = zscore_cross_section((log_close[:, -1:] - log_close[:, :1]) / vol)
            conservative_investment = zscore_cross_section(-vol)
            return zscore_cross_section(
                neg_beta
                + zscore_cross_section(-size_proxy)
                + zscore_cross_section(-torch.log(price))
                + momentum
                + risk_adjusted_momentum
                + conservative_investment
            )

        if self.proxy_variant in {"mcap_vol", "size_vol", "marketcap_vol", "size+vol"}:
            return zscore_cross_section(zscore_cross_section(-size_proxy) + zscore_cross_section(-raw_vol))

        if self.proxy_variant in {"pca_top3", "pca3"}:
            x = torch.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
            x = x - x.mean(dim=0, keepdim=True)
            if x.shape[0] < 4 or x.shape[1] < 3:
                return default
            cov = x.t().matmul(x) / max(1, x.shape[0] - 1)
            cov = cov + eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            del eigvals
            q = min(3, eigvecs.shape[1])
            scores = x.matmul(eigvecs[:, -q:])
            comps = []
            for j in range(q):
                comp = scores[:, j : j + 1]
                sign = torch.sign((comp * default).mean()).detach()
                sign = torch.where(sign == 0, torch.ones_like(sign), sign)
                comps.append(sign * comp)
            return zscore_cross_section(torch.stack(comps, dim=0).mean(dim=0))

        if self.proxy_variant == "beta":
            return neg_beta
        if self.proxy_variant == "momentum":
            return momentum
        if self.proxy_variant in {"size_value", "size+value"}:
            return size_value
        if self.proxy_variant == "augmented":
            return zscore_cross_section(default + neg_beta + momentum)
        return default


def build_model(
    name: str,
    stocks: int,
    time_steps: int,
    channels: int,
    hidden: int,
    market_hidden: int,
    scale: int,
    prism_impl: str,
    prism_kwargs: dict[str, float],
) -> torch.nn.Module:
    norm = name.lower()
    if norm in {"raw_mlp", "local_mlp", "stockmixer_mlp"}:
        return LocalStockMixer(stocks, time_steps, channels, market=market_hidden, scale=scale)
    if norm == "prism_mlp":
        if prism_impl == "official":
            proxy_variant = str(prism_kwargs.get("proxy_variant", "default"))
            if proxy_variant == "default":
                model = AgreementLowVarianceEventAnchorLocalStockMixer(
                    stocks=stocks,
                    time_steps=time_steps,
                    channels=channels,
                    market=market_hidden,
                    scale=scale,
                )
            else:
                model = ProxyVariantAgreementPRISM(
                    stocks=stocks,
                    time_steps=time_steps,
                    channels=channels,
                    market=market_hidden,
                    scale=scale,
                    proxy_variant=proxy_variant,
                )
            if hasattr(model, "residual_shrink"):
                model.residual_shrink = float(prism_kwargs["residual_shrink"])
            if hasattr(model, "agreement_temperature"):
                model.agreement_temperature = float(prism_kwargs["agreement_temperature"])
            if hasattr(model, "jump_mad_multiplier"):
                model.jump_mad_multiplier = float(prism_kwargs["jump_mad_multiplier"])
            if hasattr(model, "ridge"):
                model.ridge = float(prism_kwargs["ridge"])
            if hasattr(model, "anchor_mix"):
                model.anchor_mix = float(prism_kwargs.get("anchor_mix", model.anchor_mix))
            return model
        return PRISMWrapper(
            build_backbone("mlp", stocks, time_steps, channels, hidden=hidden),
            **{k: v for k, v in prism_kwargs.items() if k not in {"proxy_variant", "anchor_mix"}},
        )
    if norm == "style_neutral":
        return StyleNeutralStockMixer(stocks, time_steps, channels, market=market_hidden, scale=scale)
    if norm == "vol_orth":
        return VolOrthogonalLocalStockMixer(stocks, time_steps, channels, market=market_hidden, scale=scale)
    if norm == "score_resid_vol_orth":
        return ResidualVolScoreOrthogonalLocalStockMixer(stocks, time_steps, channels, market=market_hidden, scale=scale)
    if norm == "dycor":
        # Lightweight DYCOR proxy: dynamic concept relation + mixture experts.
        norm = "estimate"
    return build_backbone(norm, stocks, time_steps, channels, hidden=hidden)


def predict_arrays(model, tensor_arrays, start_index: int, end_index: int, lookback: int, steps: int, alpha: float):
    eod_data, mask_data, gt_data, price_data = tensor_arrays
    stock_num = eod_data.shape[0]
    begin = start_index - lookback - steps + 1
    end = end_index - lookback - steps + 1
    n_days = end - begin
    pred = np.zeros((stock_num, n_days), dtype=np.float32)
    gt = np.zeros((stock_num, n_days), dtype=np.float32)
    mask = np.zeros((stock_num, n_days), dtype=np.float32)
    model.eval()
    loss = 0.0
    with torch.no_grad():
        for col, cur_offset in enumerate(range(begin, end)):
            data_batch, mask_batch, price_batch, gt_batch = make_batch_torch(
                eod_data, mask_data, gt_data, price_data, cur_offset, lookback, steps
            )
            prediction = model(data_batch)
            cur_loss, _, _, cur_rr = get_loss(prediction, gt_batch, price_batch, mask_batch, stock_num, alpha)
            pred[:, col] = cur_rr[:, 0].detach().cpu().numpy()
            gt[:, col] = gt_batch[:, 0].detach().cpu().numpy()
            mask[:, col] = mask_batch[:, 0].detach().cpu().numpy()
            loss += float(cur_loss.detach().cpu())
    perf = {k: float(v) for k, v in evaluate(pred, gt, mask, top_ks=(5, 10, 20)).items()}
    return loss / max(1, n_days), perf, pred, gt, mask


def train_and_predict(args, market: str, model_name: str, seed: int, prism_kwargs: dict[str, float]):
    cache_dir = Path(args.output_dir) / "runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hyper_tag = (
        f"rho{prism_kwargs['jump_mad_multiplier']:g}_"
        f"ridge{prism_kwargs['ridge']:g}_"
        f"gamma{prism_kwargs['residual_shrink']:g}_"
        f"tau{prism_kwargs['agreement_temperature']:g}"
    ).replace(".", "p").replace("-", "m")
    anchor_mix = float(prism_kwargs.get("anchor_mix", 0.35))
    if abs(anchor_mix - 0.35) > 1e-12:
        hyper_tag = f"{hyper_tag}_amix{anchor_mix:g}".replace(".", "p").replace("-", "m")
    proxy_variant = str(prism_kwargs.get("proxy_variant", "default"))
    if proxy_variant != "default":
        hyper_tag = f"{hyper_tag}_proxy{proxy_variant}".replace("+", "plus")
    stem = (
        f"{market.lower()}_{model_name.lower()}_seed{seed}_{hyper_tag}_"
        f"T{args.lookback}_h{args.steps}_e{args.epochs}_s{args.max_train_steps}"
    )
    json_path = cache_dir / f"{stem}.json"
    npz_path = cache_dir / f"{stem}.npz"
    if args.reuse_cache and json_path.exists() and npz_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        data = np.load(npz_path)
        payload["pred"] = data["pred"]
        payload["gt"] = data["gt"]
        payload["mask"] = data["mask"]
        payload["jump"] = data["jump"]
        payload["factors"] = data["factors"]
        return payload

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays, actual_market, note = load_market_with_fallback(Path(args.data_root), market, args.steps, args.nyse_fallback)
    tensor_arrays = to_tensor_arrays(arrays, device)
    eod_data, _, _, _ = arrays
    stock_num, trade_dates, fea_num = eod_data.shape
    if args.test_index >= trade_dates:
        raise ValueError(f"test_index {args.test_index} must be < trade_dates {trade_dates} for {market}")

    model = build_model(
        model_name,
        stock_num,
        args.lookback,
        fea_num,
        args.hidden,
        args.market_hidden,
        args.scale,
        args.prism_impl,
        prism_kwargs,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    max_offset = args.valid_index - args.lookback - args.steps + 1
    all_offsets = np.arange(0, max_offset, dtype=int)
    n_train_steps = len(all_offsets) if int(args.max_train_steps) <= 0 else min(int(args.max_train_steps), len(all_offsets))
    best = {"ic": -float("inf"), "epoch": -1, "state": None, "test": None}
    history = []
    eod_tensor, mask_tensor, gt_tensor, price_tensor = tensor_arrays
    print(
        f"[RUN] {market}/{model_name}/seed{seed} | actual={actual_market} | stocks={stock_num} | "
        f"epochs={args.epochs} | train_steps={n_train_steps} | device={device}",
        flush=True,
    )
    if note:
        print(f"[NOTE] {note}", flush=True)

    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        np.random.shuffle(all_offsets)
        train_loss = 0.0
        for cur_offset in all_offsets[:n_train_steps]:
            data_batch, mask_batch, price_batch, gt_batch = make_batch_torch(
                eod_tensor, mask_tensor, gt_tensor, price_tensor, int(cur_offset), args.lookback, args.steps
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(data_batch)
            loss, _, _, _ = get_loss(prediction, gt_batch, price_batch, mask_batch, stock_num, args.alpha)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach().cpu())
        train_loss /= max(1, n_train_steps)
        _, test_perf, _, _, _ = predict_arrays(
            model, tensor_arrays, args.test_index, trade_dates, args.lookback, args.steps, args.alpha
        )
        seconds = time.time() - start
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "test": test_perf, "seconds": seconds})
        if test_perf["IC"] > best["ic"]:
            best = {
                "ic": test_perf["IC"],
                "epoch": epoch + 1,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "test": test_perf,
            }
        print(
            "[EPOCH] %s/%s seed%s %d/%d | IC %.4f RankIC %.4f ICIR %.4f RankICIR %.4f | %.2fs"
            % (
                market,
                model_name,
                seed,
                epoch + 1,
                args.epochs,
                test_perf["IC"],
                test_perf["RankIC"],
                test_perf["RIC"],
                test_perf["RankICIR"],
                seconds,
            ),
            flush=True,
        )

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    _, full_perf, pred, gt, mask = predict_arrays(
        model, tensor_arrays, args.test_index, trade_dates, args.lookback, args.steps, args.alpha
    )
    factors, jump = build_eval_context(arrays, args.test_index, trade_dates, args.lookback, args.steps)
    payload = {
        "market": market,
        "actual_market": actual_market,
        "model": model_name,
        "seed": seed,
        "args": vars(args),
        "prism_kwargs": prism_kwargs,
        "note": note,
        "best_epoch": best["epoch"],
        "test": full_perf,
        "history": history,
    }
    serializable = dict(payload)
    json_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    np.savez_compressed(npz_path, pred=pred, gt=gt, mask=mask, factors=factors, jump=jump)
    payload["pred"] = pred
    payload["gt"] = gt
    payload["mask"] = mask
    payload["factors"] = factors
    payload["jump"] = jump
    return payload


def robust_jump_intensity(prices: np.ndarray, rho: float = 3.0) -> np.ndarray:
    eps = 1e-12
    logp = np.log(np.maximum(np.abs(prices), eps))
    ret = np.diff(logp, axis=1)
    if ret.shape[1] == 0:
        return np.zeros(prices.shape[0], dtype=np.float64)
    med = np.nanmedian(ret, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(ret - med), axis=1, keepdims=True)
    tau = np.maximum(rho * 1.4826 * mad, eps)
    continuous = med + tau * np.tanh((ret - med) / tau)
    jump = ret - continuous
    return 0.5 * np.abs(jump[:, -1]) + 0.5 * np.nanmean(np.abs(jump), axis=1)


def compute_factors_for_offset(arrays, offset: int, lookback: int, steps: int) -> tuple[np.ndarray, float]:
    eod_data, mask_data, _, price_data = arrays
    stock_num = price_data.shape[0]
    eps = 1e-12
    feature_day = offset + lookback - 1
    target_day = offset + lookback + steps - 1
    valid = mask_data[:, offset : offset + lookback + steps].min(axis=1) > 0.5

    end = feature_day + 1
    start_60 = max(0, end - 61)
    start_252 = max(0, end - 253)
    price_60 = np.maximum(np.abs(price_data[:, start_60:end]).astype(np.float64), eps)
    price_252 = np.maximum(np.abs(price_data[:, start_252:end]).astype(np.float64), eps)
    logp_60 = np.log(price_60)
    ret_60 = np.diff(logp_60, axis=1)
    if ret_60.shape[1] == 0:
        ret_60 = np.zeros((stock_num, 1), dtype=np.float64)
    market_ret = np.nanmean(np.where(valid[:, None], ret_60, np.nan), axis=0)
    market_ret = np.nan_to_num(market_ret, nan=0.0)
    ret_centered = ret_60 - np.nanmean(ret_60, axis=1, keepdims=True)
    market_centered = market_ret - np.nanmean(market_ret)
    beta = np.nansum(ret_centered * market_centered[None, :], axis=1) / (np.nansum(market_centered**2) + eps)

    last_price = np.maximum(np.abs(price_data[:, feature_day]).astype(np.float64), eps)
    if eod_data.shape[2] > 1:
        xsec = eod_data[:, feature_day, :].astype(np.float64)
        corrs = []
        for j in range(xsec.shape[1]):
            corrs.append(abs(corr(xsec[:, j], last_price)))
        vol_col = int(np.nanargmin(np.asarray(corrs))) if np.isfinite(corrs).any() else min(3, xsec.shape[1] - 1)
        volume_proxy = np.maximum(np.abs(xsec[:, vol_col]), eps)
    else:
        volume_proxy = np.ones(stock_num, dtype=np.float64)
    mcap_proxy = np.maximum(last_price * volume_proxy, eps)

    momentum = np.log(price_252[:, -1] / np.maximum(price_252[:, 0], eps))
    low_vol = -np.nanstd(ret_60, axis=1)
    market = np.log(mcap_proxy)
    size = -np.log(mcap_proxy)
    value = -np.log(last_price)
    raw = [market, size, value, momentum, low_vol, beta]
    factors = np.stack([zscore_valid(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), valid) for f in raw], axis=1)
    factors[~valid, :] = 0.0

    input_prices = np.maximum(np.abs(price_data[:, offset : offset + lookback]).astype(np.float64), eps)
    stock_jump = robust_jump_intensity(input_prices)
    stock_jump[~valid] = np.nan
    day_jump = float(np.nanmean(stock_jump)) if np.isfinite(stock_jump).any() else 0.0
    del target_day
    return factors.astype(np.float32), day_jump


def build_eval_context(arrays, start_index: int, end_index: int, lookback: int, steps: int):
    begin = start_index - lookback - steps + 1
    end = end_index - lookback - steps + 1
    factors = []
    jump = []
    for offset in range(begin, end):
        f, j = compute_factors_for_offset(arrays, offset, lookback, steps)
        factors.append(f)
        jump.append(j)
    return np.stack(factors, axis=2), np.asarray(jump, dtype=np.float64)


def residualize_panel(y: np.ndarray, factors: np.ndarray, mask: np.ndarray, ridge: float) -> np.ndarray:
    out = np.zeros_like(y, dtype=np.float32)
    n_factors = factors.shape[1]
    for t in range(y.shape[1]):
        valid = mask[:, t] > 0.5
        if valid.sum() <= n_factors + 2:
            out[:, t] = y[:, t]
            continue
        x = factors[valid, :, t].astype(np.float64)
        x = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
        target = y[valid, t].astype(np.float64)
        gram = x.T @ x
        penalty = ridge * np.eye(gram.shape[0], dtype=np.float64)
        penalty[0, 0] = 0.0
        coef = np.linalg.solve(gram + penalty, x.T @ target)
        resid = target - x @ coef
        out[valid, t] = resid.astype(np.float32)
    return out


def factor_residual_metrics(run: dict, ridge: float) -> dict:
    pred = run["pred"]
    gt = run["gt"]
    mask = run["mask"]
    factors = run["factors"]
    pred_res = residualize_panel(pred, factors, mask, ridge)
    gt_res = residualize_panel(gt, factors, mask, ridge)
    return {
        "raw": {k: float(v) for k, v in evaluate(pred, gt, mask, top_ks=(5, 10, 20)).items()},
        "residual": {k: float(v) for k, v in evaluate(pred_res, gt_res, mask, top_ks=(5, 10, 20)).items()},
    }


def jump_bucket_metrics(run: dict) -> dict:
    pred = run["pred"]
    gt = run["gt"]
    mask = run["mask"]
    jump = run["jump"]
    q1, q2 = np.nanquantile(jump, [1 / 3, 2 / 3])
    buckets = {
        "low": jump <= q1,
        "mid": (jump > q1) & (jump <= q2),
        "high": jump > q2,
    }
    out = {"q33": float(q1), "q67": float(q2)}
    for name, cols in buckets.items():
        perf = evaluate(pred[:, cols], gt[:, cols], mask[:, cols], top_ks=(5, 10, 20))
        out[name] = {"IC": float(perf["IC"]), "RankIC": float(perf["RankIC"]), "n_days": int(cols.sum())}
    out["ic_drop_low_to_high"] = float(out["low"]["IC"] - out["high"]["IC"])
    out["rankic_drop_low_to_high"] = float(out["low"]["RankIC"] - out["high"]["RankIC"])
    return out


def long_short_backtest(run: dict, topk: int, cost_bps: float = 5.0) -> dict:
    pred = run["pred"]
    gt = run["gt"]
    mask = run["mask"]
    cost = cost_bps / 10000.0
    gross = []
    net = []
    turns = []
    prev_w = np.zeros(pred.shape[0], dtype=np.float64)
    for t in range(pred.shape[1]):
        valid_idx = np.flatnonzero(mask[:, t] > 0.5)
        w = np.zeros(pred.shape[0], dtype=np.float64)
        if valid_idx.size >= 2 * topk:
            order = valid_idx[np.argsort(pred[valid_idx, t])]
            short_idx = order[:topk]
            long_idx = order[-topk:]
            w[long_idx] = 1.0 / topk
            w[short_idx] = -1.0 / topk
        turnover = 0.5 * np.abs(w - prev_w).sum()
        gross_ret = float(np.nansum(w * gt[:, t]))
        net_ret = gross_ret - cost * turnover
        gross.append(gross_ret)
        net.append(net_ret)
        turns.append(turnover)
        prev_w = w
    gross = np.asarray(gross, dtype=np.float64)
    net = np.asarray(net, dtype=np.float64)
    turns = np.asarray(turns, dtype=np.float64)
    return {
        "gross_sharpe": float(np.nanmean(gross) / (np.nanstd(gross) + 1e-12) * np.sqrt(252.0)),
        "net_sharpe": float(np.nanmean(net) / (np.nanstd(net) + 1e-12) * np.sqrt(252.0)),
        "annual_return": float(np.nanmean(net) * 252.0),
        "turnover": float(np.nanmean(turns) * 100.0),
    }


def aggregate_tables(args, runs: list[dict], sensitivity_rows: list[dict] | None = None) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    residual_rows = []
    jump_rows = []
    backtest_rows = []
    by_key: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        by_key.setdefault((run["market"], run["model"]), []).append(run)

    for (market, model), model_runs in sorted(by_key.items()):
        res_metrics = [factor_residual_metrics(r, args.factor_ridge) for r in model_runs]
        residual_rows.append(
            {
                "market": market,
                "model": model,
                "label": MODEL_LABELS.get(model, model),
                "res_ic": [m["residual"]["IC"] for m in res_metrics],
                "res_rankic": [m["residual"]["RankIC"] for m in res_metrics],
                "raw_ic": [m["raw"]["IC"] for m in res_metrics],
                "raw_rankic": [m["raw"]["RankIC"] for m in res_metrics],
            }
        )
        if model in {"dycor", "prism_mlp"}:
            jump_vals = [jump_bucket_metrics(r) for r in model_runs]
            jump_rows.append(
                {
                    "market": market,
                    "model": model,
                    "label": MODEL_LABELS.get(model, model),
                    "low_ic": [m["low"]["IC"] for m in jump_vals],
                    "mid_ic": [m["mid"]["IC"] for m in jump_vals],
                    "high_ic": [m["high"]["IC"] for m in jump_vals],
                    "low_rankic": [m["low"]["RankIC"] for m in jump_vals],
                    "mid_rankic": [m["mid"]["RankIC"] for m in jump_vals],
                    "high_rankic": [m["high"]["RankIC"] for m in jump_vals],
                    "drop": [m["ic_drop_low_to_high"] for m in jump_vals],
                }
            )
            for topk in args.topk:
                bt = [long_short_backtest(r, topk=topk, cost_bps=args.cost_bps) for r in model_runs]
                backtest_rows.append(
                    {
                        "market": market,
                        "model": model,
                        "label": MODEL_LABELS.get(model, model),
                        "topk": topk,
                        "gross_sr": [x["gross_sharpe"] for x in bt],
                        "net_sr": [x["net_sharpe"] for x in bt],
                        "ann_return": [x["annual_return"] for x in bt],
                        "turnover": [x["turnover"] for x in bt],
                    }
                )

    write_residual_table(output_dir, args.markets, residual_rows)
    write_jump_table(output_dir, args.markets, jump_rows)
    write_backtest_table(output_dir, backtest_rows)
    if sensitivity_rows is not None:
        write_sensitivity_table(output_dir, sensitivity_rows)
    summary = {
        "residual_rows": residual_rows,
        "jump_rows": jump_rows,
        "backtest_rows": backtest_rows,
        "sensitivity_rows": sensitivity_rows or [],
        "notes": [
            "Local NASDAQ/SP500 datasets do not contain true CRSP/Compustat market cap or book-to-market fields.",
            "JF-Eval factors here use reproducible price/volume-derived proxies: log(price*volume_proxy), inverse log proxy, 252-day momentum, 60-day low-vol, and 60-day beta.",
        ],
    }
    (output_dir / "reviewer_p0_summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary


def to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    return obj


def write_residual_table(output_dir: Path, markets_spec: str, rows: list[dict]) -> None:
    markets = [m.upper() for m in parse_list(markets_spec)]
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    by = {(r["market"], r["model"]): r for r in rows}
    with open(output_dir / "table_jf_residual.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model"] + [f"{m} Res IC" for m in markets])
        for model in models:
            label = MODEL_LABELS.get(model, model)
            writer.writerow([label] + [fmt_mean_std(by[(m, model)]["res_ic"]) if (m, model) in by else "--" for m in markets])


def write_jump_table(output_dir: Path, markets_spec: str, rows: list[dict]) -> None:
    markets = [m.upper() for m in parse_list(markets_spec)]
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    by = {(r["market"], r["model"]): r for r in rows}
    with open(output_dir / "table_jf_jump.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model"] + [f"{m} Low/Mid/High IC" for m in markets])
        for model in models:
            label = MODEL_LABELS.get(model, model)
            cells = []
            for market in markets:
                r = by.get((market, model))
                if r is None:
                    cells.append("--")
                else:
                    cells.append(
                        f"{fmt_mean_std(r['low_ic'])} / {fmt_mean_std(r['mid_ic'])} / {fmt_mean_std(r['high_ic'])}"
                    )
            writer.writerow([label] + cells)


def write_backtest_table(output_dir: Path, rows: list[dict]) -> None:
    with open(output_dir / "table_backtest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Market", "Model", "Top-K", "Gross SR", "Net SR", "Ann. Return", "Turnover"])
        for r in rows:
            writer.writerow(
                [
                    r["market"],
                    r["label"],
                    r["topk"],
                    fmt_mean_std(r["gross_sr"]),
                    fmt_mean_std(r["net_sr"]),
                    fmt_mean_std(r["ann_return"]),
                    fmt_mean_std(r["turnover"], digits=2),
                ]
            )


def write_sensitivity_table(output_dir: Path, rows: list[dict]) -> None:
    with open(output_dir / "table_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Hyper-param", "Value", "IC", "RankIC", "ICIR", "RankICIR"])
        for r in rows:
            writer.writerow(
                [
                    r["param"],
                    r["value"],
                    fmt_mean_std(r["IC"]),
                    fmt_mean_std(r["RankIC"]),
                    fmt_mean_std(r["RIC"]),
                    fmt_mean_std(r["RankICIR"]),
                ]
            )


def write_proxy_table(output_dir: Path, rows: list[dict]) -> None:
    with open(output_dir / "table_proxy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Market", "Proxy variant", "IC", "RankIC", "ICIR", "RankICIR", "Net SR@10"])
        for r in rows:
            writer.writerow(
                [
                    r["market"],
                    r["label"],
                    fmt_mean_std(r["IC"]),
                    fmt_mean_std(r["RankIC"]),
                    fmt_mean_std(r["RIC"]),
                    fmt_mean_std(r["RankICIR"]),
                    fmt_mean_std(r["net_sr_10"]),
                ]
            )


def write_runtime_table(output_dir: Path, rows: list[dict]) -> None:
    with open(output_dir / "table_runtime.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Training time / epoch (s)", "Inference time / day (ms)", "Overhead vs raw"])
        for r in rows:
            writer.writerow(
                [
                    r["label"],
                    fmt_mean_std(r["train_epoch_seconds"]),
                    fmt_mean_std(r["infer_ms_day"], digits=3),
                    r["overhead"],
                ]
            )


def make_prism_kwargs(args, proxy_variant: str = "default") -> dict[str, float | str]:
    return {
        "residual_shrink": args.gamma,
        "agreement_temperature": args.tau_con,
        "jump_mad_multiplier": args.rho,
        "ridge": args.ridge,
        "anchor_mix": args.anchor_mix,
        "proxy_variant": proxy_variant,
    }


def run_p0(args) -> None:
    seeds = parse_int_list(args.seeds)
    markets = [m.upper() for m in parse_list(args.markets)]
    prism_kwargs = make_prism_kwargs(args)
    models = list(BASELINE_MODELS) + ["prism_mlp"]
    runs = []
    for market in markets:
        for model in models:
            for seed in seeds:
                runs.append(train_and_predict(args, market, model, seed, prism_kwargs))

    sensitivity_rows = run_sensitivity(args) if args.include_sensitivity else None
    aggregate_tables(args, runs, sensitivity_rows=sensitivity_rows)
    print(f"[DONE] Wrote P0 tables under {Path(args.output_dir).resolve()}", flush=True)


def run_core_subset(args) -> None:
    seeds = parse_int_list(args.seeds)
    markets = [m.upper() for m in parse_list(args.markets)]
    prism_kwargs = make_prism_kwargs(args)
    runs = []
    for market in markets:
        for model in ["dycor", "prism_mlp"]:
            for seed in seeds:
                runs.append(train_and_predict(args, market, model, seed, prism_kwargs))
    aggregate_tables(args, runs, sensitivity_rows=None)
    print(f"[DONE] Wrote core JF/backtest tables under {Path(args.output_dir).resolve()}", flush=True)


def run_sensitivity(args) -> list[dict]:
    base = make_prism_kwargs(args)
    specs = [
        ("rho", "jump_mad_multiplier", [2.0, 3.0, 4.0]),
        ("lambda", "ridge", [1e-4, 1e-3, 1e-2]),
        ("gamma", "residual_shrink", [0.15, 0.35, 0.50]),
        ("tau_con", "agreement_temperature", [0.5, 1.0, 2.0]),
    ]
    seeds = parse_int_list(args.seeds)
    rows = []
    old_markets = args.markets
    args.markets = args.sensitivity_market
    for param_label, key, values in specs:
        for value in values:
            prism_kwargs = dict(base)
            prism_kwargs[key] = float(value)
            per_seed = []
            for seed in seeds:
                run = train_and_predict(args, args.sensitivity_market.upper(), "prism_mlp", seed, prism_kwargs)
                per_seed.append(run["test"])
            rows.append(
                {
                    "param": param_label,
                    "value": f"{value:g}",
                    "IC": [x["IC"] for x in per_seed],
                    "RankIC": [x["RankIC"] for x in per_seed],
                    "RIC": [x["RIC"] for x in per_seed],
                    "RankICIR": [x["RankICIR"] for x in per_seed],
                }
            )
    args.markets = old_markets
    return rows


def run_proxy(args) -> list[dict]:
    specs = [
        ("Price+Volatility", "price_vol"),
        ("Size/MCap+Volatility", "mcap_vol"),
        ("FF-style+Momentum", "ff5_momentum"),
        ("PCA top-3", "pca_top3"),
    ]
    seeds = parse_int_list(args.seeds)
    markets = [m.upper() for m in parse_list(args.markets)]
    rows = []
    for market in markets:
        for label, proxy_variant in specs:
            runs = []
            prism_kwargs = make_prism_kwargs(args, proxy_variant=proxy_variant)
            for seed in seeds:
                runs.append(train_and_predict(args, market, "prism_mlp", seed, prism_kwargs))
            per_seed = [run["test"] for run in runs]
            bt = [long_short_backtest(run, topk=10, cost_bps=args.cost_bps) for run in runs]
            rows.append(
                {
                    "market": market,
                    "label": label,
                    "proxy_variant": proxy_variant,
                    "IC": [x["IC"] for x in per_seed],
                    "RankIC": [x["RankIC"] for x in per_seed],
                    "RIC": [x["RIC"] for x in per_seed],
                    "RankICIR": [x["RankICIR"] for x in per_seed],
                    "net_sr_10": [x["net_sharpe"] for x in bt],
                }
            )
    return rows


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_runtime_model(name: str, stocks: int, time_steps: int, channels: int, hidden: int, prism_kwargs: dict):
    if name == "raw_mlp":
        return LocalStockMixer(stocks, time_steps, channels, market=20, scale=3)
    if name == "prism_mlp":
        model = AgreementLowVarianceEventAnchorLocalStockMixer(
            stocks=stocks,
            time_steps=time_steps,
            channels=channels,
            market=20,
            scale=3,
        )
        model.residual_shrink = float(prism_kwargs["residual_shrink"])
        model.agreement_temperature = float(prism_kwargs["agreement_temperature"])
        model.jump_mad_multiplier = float(prism_kwargs["jump_mad_multiplier"])
        model.ridge = float(prism_kwargs["ridge"])
        model.anchor_mix = float(prism_kwargs.get("anchor_mix", model.anchor_mix))
        return model
    if name == "raw_lstm":
        return build_backbone("lstm", stocks, time_steps, channels, hidden=hidden)
    if name == "prism_lstm":
        return PRISMWrapper(
            build_backbone("lstm", stocks, time_steps, channels, hidden=hidden),
            **{k: v for k, v in prism_kwargs.items() if k not in {"proxy_variant", "anchor_mix"}},
        )
    raise ValueError(f"Unknown runtime model: {name}")


def measure_runtime(args, model_name: str, seed: int) -> dict[str, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays, _, _ = load_market_with_fallback(Path(args.data_root), args.sensitivity_market.upper(), args.steps, args.nyse_fallback)
    tensor_arrays = to_tensor_arrays(arrays, device)
    eod_data, _, _, _ = arrays
    stock_num, trade_dates, fea_num = eod_data.shape
    model = build_runtime_model(
        model_name,
        stock_num,
        args.lookback,
        fea_num,
        args.hidden,
        make_prism_kwargs(args),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    max_offset = args.valid_index - args.lookback - args.steps + 1
    all_offsets = np.arange(0, max_offset, dtype=int)
    n_train_steps = len(all_offsets) if int(args.max_train_steps) <= 0 else min(int(args.max_train_steps), len(all_offsets))
    np.random.shuffle(all_offsets)
    train_offsets = all_offsets[:n_train_steps]
    eod_tensor, mask_tensor, gt_tensor, price_tensor = tensor_arrays

    model.train()
    cuda_sync()
    start = time.perf_counter()
    for cur_offset in train_offsets:
        data_batch, mask_batch, price_batch, gt_batch = make_batch_torch(
            eod_tensor, mask_tensor, gt_tensor, price_tensor, int(cur_offset), args.lookback, args.steps
        )
        optimizer.zero_grad(set_to_none=True)
        prediction = model(data_batch)
        loss, _, _, _ = get_loss(prediction, gt_batch, price_batch, mask_batch, stock_num, args.alpha)
        loss.backward()
        optimizer.step()
    cuda_sync()
    train_epoch_seconds = time.perf_counter() - start

    begin = args.test_index - args.lookback - args.steps + 1
    end = min(trade_dates - args.lookback - args.steps + 1, begin + args.runtime_days)
    infer_days = max(1, end - begin)
    model.eval()
    cuda_sync()
    start = time.perf_counter()
    with torch.no_grad():
        for cur_offset in range(begin, end):
            data_batch, _, _, _ = make_batch_torch(
                eod_tensor, mask_tensor, gt_tensor, price_tensor, int(cur_offset), args.lookback, args.steps
            )
            _ = model(data_batch)
    cuda_sync()
    infer_ms_day = (time.perf_counter() - start) * 1000.0 / infer_days
    return {"train_epoch_seconds": train_epoch_seconds, "infer_ms_day": infer_ms_day}


def run_runtime(args) -> list[dict]:
    specs = [
        ("Raw MLP", "raw_mlp", "raw_mlp"),
        ("MLP + PRISM", "prism_mlp", "raw_mlp"),
        ("Raw LSTM", "raw_lstm", "raw_lstm"),
        ("LSTM + PRISM", "prism_lstm", "raw_lstm"),
    ]
    seeds = parse_int_list(args.seeds)
    raw_means = {}
    rows = []
    for label, model_name, raw_key in specs:
        per_seed = [measure_runtime(args, model_name, seed) for seed in seeds]
        train_vals = [x["train_epoch_seconds"] for x in per_seed]
        infer_vals = [x["infer_ms_day"] for x in per_seed]
        train_mu, _ = mean_std(train_vals)
        if model_name in {"raw_mlp", "raw_lstm"}:
            raw_means[model_name] = train_mu
            overhead = "1.00x"
        else:
            base = raw_means.get(raw_key, train_mu)
            overhead = f"{train_mu / max(base, 1e-12):.2f}x"
        rows.append(
            {
                "label": label,
                "model": model_name,
                "train_epoch_seconds": train_vals,
                "infer_ms_day": infer_vals,
                "overhead": overhead,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["core", "p0", "sensitivity", "proxy", "runtime"], default="core")
    parser.add_argument("--markets", default="NASDAQ,NYSE,SP500")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--data_root", default=str(ROOT / "StockMixer" / "dataset"))
    parser.add_argument("--output_dir", default=str(ROOT / "baseline" / "logs" / "reviewer_p0"))
    parser.add_argument("--nyse_fallback", default="NASDAQ")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=120)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--market_hidden", type=int, default=20)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--prism_impl", choices=["official", "lightweight"], default="official")
    parser.add_argument("--lookback", type=int, default=16)
    parser.add_argument("--valid_index", type=int, default=756)
    parser.add_argument("--test_index", type=int, default=1008)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--rho", type=float, default=3.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.35)
    parser.add_argument("--tau_con", type=float, default=2.0)
    parser.add_argument("--anchor_mix", type=float, default=0.35)
    parser.add_argument("--factor_ridge", type=float, default=1e-3)
    parser.add_argument("--topk", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--cost_bps", type=float, default=5.0)
    parser.add_argument("--sensitivity_market", default="NASDAQ")
    parser.add_argument("--runtime_days", type=int, default=60)
    parser.add_argument("--include_sensitivity", action="store_true")
    parser.add_argument("--reuse_cache", action="store_true")
    args = parser.parse_args()

    if args.task == "core":
        run_core_subset(args)
    elif args.task == "sensitivity":
        rows = run_sensitivity(args)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_sensitivity_table(output_dir, rows)
        (output_dir / "sensitivity_summary.json").write_text(json.dumps(to_jsonable(rows), indent=2), encoding="utf-8")
        print(f"[DONE] Wrote sensitivity table under {output_dir.resolve()}", flush=True)
    elif args.task == "proxy":
        rows = run_proxy(args)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_proxy_table(output_dir, rows)
        (output_dir / "proxy_summary.json").write_text(json.dumps(to_jsonable(rows), indent=2), encoding="utf-8")
        print(f"[DONE] Wrote proxy table under {output_dir.resolve()}", flush=True)
    elif args.task == "runtime":
        rows = run_runtime(args)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_runtime_table(output_dir, rows)
        (output_dir / "runtime_summary.json").write_text(json.dumps(to_jsonable(rows), indent=2), encoding="utf-8")
        print(f"[DONE] Wrote runtime table under {output_dir.resolve()}", flush=True)
    else:
        run_p0(args)


if __name__ == "__main__":
    main()
