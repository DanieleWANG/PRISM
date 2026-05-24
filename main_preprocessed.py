"""
Train lightweight financial time-series models on preprocessed daily panels.

Default model:
- FIRMMLP: Factor-Idiosyncratic Regime MLP
  - MLP-only temporal/feature mixing
  - regime-conditioned residual gates
  - common/idiosyncratic residual split
  - IC-friendly MSE + correlation + ranking objective

The legacy HMSA model is kept as an explicit opt-in option, but this entrypoint
defaults to the clean FIRMMLP core and targets CSI300/CSI500.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PreprocessedTimeSeriesDataset import PreprocessedTimeSeriesDataset
from firm_mlp_model import FIRMMLPModel
from hybermodel import HMSAModel


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train FIRMMLP on preprocessed financial time series")
    parser.add_argument("--model", type=str, default="firm_mlp", choices=["firm_mlp", "hmsa"],
                        help="Model to train. Defaults to the lightweight FIRMMLP.")
    parser.add_argument("--universe", type=str, default=None, choices=["csi300", "csi500", "xsi500"],
                        help="Market universe: csi300 or csi500")
    parser.add_argument("--auto_train_both", action="store_true", default=False,
                        help="Train both csi300 and csi500; ignores --universe")
    parser.add_argument("--no_auto_train_both", dest="auto_train_both", action="store_false",
                        help="Train only the selected --universe")
    parser.add_argument("--seeds", type=str, default="0",
                        help="Comma-separated seed list (default: 0)")
    parser.add_argument("--start_seed", type=int, default=None,
                        help="Start seed. If --end_seed is omitted, trains only this seed.")
    parser.add_argument("--end_seed", type=int, default=None,
                        help="End seed, inclusive, used with --start_seed")
    parser.add_argument("--use_single_index", action="store_true", default=False,
                        help="For CSI300 only: use z300 only (21 dims) instead of z300+target-index (42 dims)")
    parser.add_argument("--stock_only", action="store_true", default=False,
                        help="Use only the first 158 stock features; disables macro/index inputs")

    # HMSA-only compatibility controls.
    parser.add_argument("--use_hinge_loss", action="store_true", default=True,
                        help="HMSA only: use hinge graph loss")
    parser.add_argument("--no_hinge_loss", dest="use_hinge_loss", action="store_false",
                        help="HMSA only: disable hinge graph loss")
    parser.add_argument("--loss", type=float, default=0.3, dest="graph_loss_weight",
                        help="HMSA only: graph loss weight")

    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device ID; CPU is used if CUDA is unavailable")
    parser.add_argument("--n_epoch", type=int, default=10,
                        help="Number of epochs, capped at 10 for this lightweight experiment")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate (default: 3e-4)")

    # FIRMMLP controls.
    parser.add_argument("--firm_d_model", type=int, default=64,
                        help="FIRMMLP model dimension")
    parser.add_argument("--firm_n_blocks", type=int, default=1,
                        help="FIRMMLP residual MLP blocks")
    parser.add_argument("--firm_hidden_dim", type=int, default=64,
                        help="FIRMMLP hidden dimension inside MLP blocks/gates")
    parser.add_argument("--firm_dropout", type=float, default=0.05,
                        help="FIRMMLP dropout")
    parser.add_argument("--factor_dropout", type=float, default=0.0,
                        help="Training-only whole-factor subspace dropout for drift robustness")
    parser.add_argument("--corr_loss_weight", type=float, default=0.10,
                        help="FIRMMLP IC alignment loss weight")
    parser.add_argument("--corr_stability_weight", type=float, default=0.10,
                        help="Penalty on daily IC volatility inside each training batch")
    parser.add_argument("--salience_loss_weight", type=float, default=0.05,
                        help="Auxiliary loss for the extreme-return salience branch")
    parser.add_argument("--extreme_direction_loss_weight", type=float, default=0.0,
                        help="Auxiliary loss for top/bottom extreme direction head")
    parser.add_argument("--invariant_loss_weight", type=float, default=0.0,
                        help="Auxiliary IC loss for the regime-invariant base alpha head")
    parser.add_argument("--tail_mse_weight", type=float, default=0.0,
                        help="Label-tail weighted cross-sectional MSE weight for Pearson IC calibration")
    parser.add_argument("--rank_loss_weight", type=float, default=0.05,
                        help="FIRMMLP top/bottom pairwise ranking loss weight")
    parser.add_argument("--rank_topk", type=int, default=20,
                        help="FIRMMLP top/bottom k used by ranking loss")
    parser.add_argument("--use_swa", action="store_true", default=False,
                        help="Enable SWA averaging. Disabled by default for fast experiments.")
    parser.add_argument("--test_each_epoch", action="store_true", default=True,
                        help="Evaluate test split every epoch for diagnosis")
    parser.add_argument("--no_test_each_epoch", dest="test_each_epoch", action="store_false",
                        help="Disable per-epoch test evaluation")
    parser.add_argument("--stop_test_ic", type=float, default=0.0,
                        help="Optional diagnostic early-stop threshold on test IC; 0 disables")
    parser.add_argument("--snapshot_topk", type=int, default=1,
                        help="Keep top-k valid-IC epoch snapshots for prediction ensemble")
    parser.add_argument("--firm_drop_extreme", action="store_true", default=False,
                        help="Enable per-day 2.5%% label trimming. Disabled by default because data is preprocessed.")
    parser.add_argument("--firm_days_per_batch", type=int, default=16,
                        help="Number of trading days per optimizer step for fast training")
    parser.add_argument("--forget_half_life_days", type=float, default=0.0,
                        help="Train-time temporal forgetting half-life in trading days; 0 disables weighting")
    parser.add_argument("--era_adv_weight", type=float, default=0.0,
                        help="Train-only era-adversarial bottleneck weight")
    parser.add_argument("--era_adv_n_eras", type=int, default=4,
                        help="Number of chronological train eras for adversarial bottleneck")
    parser.add_argument("--era_dro_weight", type=float, default=0.0,
                        help="Train-only chronological group-DRO weight on MSE")
    parser.add_argument("--era_dro_temp", type=float, default=5.0,
                        help="Soft worst-era temperature for chronological group-DRO")
    parser.add_argument("--balanced_eras", action="store_true", default=False,
                        help="Enable era-balanced daily batches")
    parser.add_argument("--use_quantile_calibration", action="store_true", default=False,
                        help="Optional train-label empirical quantile calibration for inference")
    parser.add_argument("--use_shift_invariant_stats", action="store_true", default=False,
                        help="Optional raw+RevIN temporal statistics branch")
    parser.add_argument("--use_regime_forgetting", action="store_true", default=False,
                        help="Optional regime-conditioned lag forgetting gate")
    parser.add_argument("--use_mc_clusters", action="store_true", default=False,
                        help="Enable train-fitted MC risk clusters for stock-level attention")
    parser.add_argument("--no_mc_clusters", dest="use_mc_clusters", action="store_false",
                        help="Disable train-fitted MC risk clusters")
    parser.add_argument("--use_sde_gate", action="store_true", default=False,
                        help="Enable SDE drift/diffusion feature gate")
    parser.add_argument("--use_dift", action="store_true", default=False,
                        help="Enable dual-index feature tuning gate")
    parser.add_argument("--use_proto_alpha", action="store_true", default=False,
                        help="Enable bipolar alpha prototype head")
    parser.add_argument("--use_alpha_memory", action="store_true", default=False,
                        help="Enable train-fitted long/short alpha memory branch")
    parser.add_argument("--no_alpha_memory", dest="use_alpha_memory", action="store_false",
                        help="Disable train-fitted long/short alpha memory branch")
    parser.add_argument("--use_salience_head", action="store_true", default=True,
                        help="Enable extreme-return salience modulation head")
    parser.add_argument("--no_salience_head", dest="use_salience_head", action="store_false",
                        help="Disable extreme-return salience modulation head")
    parser.add_argument("--use_sign_adapter", action="store_true", default=False,
                        help="Enable train-era drift-conditioned factor sign adapter")
    parser.add_argument("--no_sign_adapter", dest="use_sign_adapter", action="store_false",
                        help="Disable train-era drift-conditioned factor sign adapter")
    parser.add_argument("--use_pattern_clusters", action="store_true", default=False,
                        help="Enable train-fitted unsupervised temporal pattern clusters")
    parser.add_argument("--no_pattern_clusters", dest="use_pattern_clusters", action="store_false",
                        help="Disable train-fitted unsupervised temporal pattern clusters")
    parser.add_argument("--use_label_memory", action="store_true", default=False,
                        help="Enable train-fitted temporal pattern label memory")
    parser.add_argument("--no_label_memory", dest="use_label_memory", action="store_false",
                        help="Disable train-fitted temporal pattern label memory")
    parser.add_argument("--use_regime_factor_memory", action="store_true", default=False,
                        help="Enable train-fitted macro-neighborhood factor IC memory")
    parser.add_argument("--no_regime_factor_memory", dest="use_regime_factor_memory", action="store_false",
                        help="Disable macro-neighborhood factor IC memory")
    parser.add_argument("--use_stock_embedding", action="store_true", default=True,
                        help="Enable hashed instrument identity embedding for stock-specific factor calibration")
    parser.add_argument("--no_stock_embedding", dest="use_stock_embedding", action="store_false",
                        help="Disable hashed instrument identity embedding")
    parser.add_argument("--use_bipolar_evidence", action="store_true", default=True,
                        help="Enable signed+magnitude factor evidence mixer for sign-drift robustness")
    parser.add_argument("--no_bipolar_evidence", dest="use_bipolar_evidence", action="store_false",
                        help="Disable signed+magnitude factor evidence mixer")
    parser.add_argument("--use_shock_filter", action="store_true", default=True,
                        help="Use mean + last-minus-mean shock + trend temporal filters")
    parser.add_argument("--no_shock_filter", dest="use_shock_filter", action="store_false",
                        help="Use the default mean + last + trend temporal filters")
    parser.add_argument("--use_fixed_temporal_filters", action="store_true", default=True,
                        help="Freeze temporal filter bank to its initial mean/shock/trend/vol design")
    parser.add_argument("--no_fixed_temporal_filters", dest="use_fixed_temporal_filters", action="store_false",
                        help="Allow temporal filters to learn")
    parser.add_argument("--use_dual_index_stat_gate", action="store_true", default=True,
                        help="Use microstructure and dual-index state to gate temporal statistic families before stock MLP")
    parser.add_argument("--no_dual_index_stat_gate", dest="use_dual_index_stat_gate", action="store_false",
                        help="Disable microstructure-aware temporal statistic gating")
    parser.add_argument("--use_cross_section_stat_gate", action="store_true", default=False,
                        help="Use same-day cross-sectional factor moments to gate temporal statistic families")
    parser.add_argument("--no_cross_section_stat_gate", dest="use_cross_section_stat_gate", action="store_false",
                        help="Disable cross-sectional factor moment statistic gating")
    parser.add_argument("--use_drift_sign_augmentation", action="store_true", default=False,
                        help="Randomly flip train-time high-drift statistic signs using train-only drift priors")
    parser.add_argument("--no_drift_sign_augmentation", dest="use_drift_sign_augmentation", action="store_false",
                        help="Disable train-time drift sign augmentation")
    parser.add_argument("--use_temporal_view_skip", action="store_true", default=False,
                        help="Add a low-variance linear alpha skip over fixed temporal statistic views")
    parser.add_argument("--no_temporal_view_skip", dest="use_temporal_view_skip", action="store_false",
                        help="Disable temporal view linear alpha skip")
    parser.add_argument("--use_fredn_micro_mixer", action="store_true", default=False,
                        help="Add a lightweight FreDN-style frequency disentanglement branch")
    parser.add_argument("--no_fredn_micro_mixer", dest="use_fredn_micro_mixer", action="store_false",
                        help="Disable FreDN-style frequency disentanglement branch")
    parser.add_argument("--use_bipolar_agreement_gate", action="store_true", default=True,
                        help="Shrink scores when signed and magnitude evidence disagree")
    parser.add_argument("--no_bipolar_agreement_gate", dest="use_bipolar_agreement_gate", action="store_false",
                        help="Disable signed/magnitude agreement score gate")
    parser.add_argument("--use_magnitude_hidden_boost", action="store_true", default=False,
                        help="Inject sign-invariant magnitude evidence into the hidden mixer path")
    parser.add_argument("--no_magnitude_hidden_boost", dest="use_magnitude_hidden_boost", action="store_false",
                        help="Disable magnitude hidden evidence boost")
    parser.add_argument("--use_even_residual", action="store_true", default=True,
                        help="Enable weak sign-invariant magnitude/even residual head")
    parser.add_argument("--no_even_residual", dest="use_even_residual", action="store_false",
                        help="Disable weak sign-invariant magnitude/even residual head")
    parser.add_argument("--use_stability_routing", action="store_true", default=True,
                        help="Fit train-era stability priors that route stable factors to signed evidence and drifting factors to magnitude evidence")
    parser.add_argument("--no_stability_routing", dest="use_stability_routing", action="store_false",
                        help="Disable train-era bipolar stability routing")
    parser.add_argument("--use_hard_stability_routing", action="store_true", default=True,
                        help="Use a sharper train-era stability split between signed and magnitude evidence")
    parser.add_argument("--no_hard_stability_routing", dest="use_hard_stability_routing", action="store_false",
                        help="Disable sharper train-era stability split")
    parser.add_argument("--use_stock_reliability_gate", action="store_true", default=False,
                        help="Enable narrow stock-specific gate on sign-invariant magnitude evidence")
    parser.add_argument("--no_stock_reliability_gate", dest="use_stock_reliability_gate", action="store_false",
                        help="Disable narrow stock-specific magnitude reliability gate")
    parser.add_argument("--use_shape_guard", action="store_true", default=False,
                        help="Enable rank-preserving tail shape guard for IC calibration")
    parser.add_argument("--no_shape_guard", dest="use_shape_guard", action="store_false",
                        help="Disable rank-preserving tail shape guard")
    parser.add_argument("--use_risk_orthogonalization", action="store_true", default=True,
                        help="Enable explicit Barra-style hidden neutralization on size/liquidity/volatility proxies")
    parser.add_argument("--no_risk_orthogonalization", dest="use_risk_orthogonalization", action="store_false",
                        help="Disable explicit risk-factor hidden neutralization")
    parser.add_argument("--stock_hash_buckets", type=int, default=2048,
                        help="Hash buckets for instrument identity embedding")
    parser.add_argument("--use_feature_adaptive_temporal", action="store_true", default=False,
                        help="Enable feature-specific lag attention in stock temporal mixer")
    parser.add_argument("--no_feature_adaptive_temporal", dest="use_feature_adaptive_temporal", action="store_false",
                        help="Disable feature-specific lag attention")
    parser.add_argument("--use_quiet_peer_contrast", action="store_true", default=False,
                        help="Enable low-volatility latent peer-relative contrast head")
    parser.add_argument("--no_quiet_peer_contrast", dest="use_quiet_peer_contrast", action="store_false",
                        help="Disable low-volatility latent peer-relative contrast head")
    parser.add_argument("--use_bilinear_regime_alpha", action="store_true", default=False,
                        help="Enable low-rank stock-state x dual-index-state alpha interaction")
    parser.add_argument("--no_bilinear_regime_alpha", dest="use_bilinear_regime_alpha", action="store_false",
                        help="Disable low-rank stock-regime bilinear alpha interaction")
    parser.add_argument("--use_era_feature_prior", action="store_true", default=False,
                        help="Enable train-only drift-focused feature prior")
    parser.add_argument("--no_era_feature_prior", dest="use_era_feature_prior", action="store_false",
                        help="Disable train-only drift-focused feature prior")
    return parser


def resolve_data_dir() -> str:
    script_dir = Path(__file__).parent.absolute()
    if (script_dir / "data").exists():
        return str(script_dir / "data")
    parent_data_dir = script_dir.parent / "data"
    if parent_data_dir.exists():
        return str(parent_data_dir)
    print("[Warning] Data directory not found, using relative path: data")
    return "data"


def parse_seeds(args: argparse.Namespace) -> list[int]:
    if args.start_seed is not None:
        if args.end_seed is None:
            return [args.start_seed]
        return list(range(args.start_seed, args.end_seed + 1))
    return [int(s.strip()) for s in args.seeds.split(",") if s.strip()]


def canonical_universe(universe: str) -> str:
    universe = universe.lower()
    return "csi500" if universe == "xsi500" else universe


def build_model(args: argparse.Namespace, universe: str, seed: int):
    universe = canonical_universe(universe)
    common = {
        "d_feat": 158,
        "d_model": args.firm_d_model if args.model == "firm_mlp" else 256,
        "n_epochs": args.n_epoch,
        "lr": args.lr,
        "GPU": args.gpu,
        "seed": seed,
        "train_stop_loss_thred": 0.95,
        "save_path": "model/",
        "save_prefix": f"{universe}_{args.model}"
        + ("_stockonly158" if args.stock_only else ("_single21" if args.use_single_index and universe == "csi300" else "")),
        "universe": universe,
    }

    if args.model == "firm_mlp":
        return FIRMMLPModel(
            **common,
            seq_len=8,
            n_blocks=args.firm_n_blocks,
            hidden_dim=args.firm_hidden_dim,
            dropout=args.firm_dropout,
            factor_dropout=args.factor_dropout,
            use_single_index=(args.use_single_index and universe == "csi300"),
            use_stock_only=args.stock_only,
            use_quantile_calibration=args.use_quantile_calibration,
            use_shift_invariant_stats=args.use_shift_invariant_stats,
            use_regime_forgetting=args.use_regime_forgetting,
            use_mc_clusters=args.use_mc_clusters,
            use_sde_gate=args.use_sde_gate,
            use_dift=args.use_dift,
            use_proto_alpha=args.use_proto_alpha,
            use_alpha_memory=args.use_alpha_memory,
            use_salience_head=args.use_salience_head,
            use_sign_adapter=args.use_sign_adapter,
            use_pattern_clusters=args.use_pattern_clusters,
            use_label_memory=args.use_label_memory,
            use_regime_factor_memory=args.use_regime_factor_memory,
            use_stock_embedding=args.use_stock_embedding,
            use_bipolar_evidence=args.use_bipolar_evidence,
            use_shock_filter=args.use_shock_filter,
            use_fixed_temporal_filters=args.use_fixed_temporal_filters,
            use_dual_index_stat_gate=args.use_dual_index_stat_gate,
            use_cross_section_stat_gate=args.use_cross_section_stat_gate,
            use_drift_sign_augmentation=args.use_drift_sign_augmentation,
            use_temporal_view_skip=args.use_temporal_view_skip,
            use_fredn_micro_mixer=args.use_fredn_micro_mixer,
            use_bipolar_agreement_gate=args.use_bipolar_agreement_gate,
            use_magnitude_hidden_boost=args.use_magnitude_hidden_boost,
            use_even_residual=args.use_even_residual,
            use_stability_routing=args.use_stability_routing,
            use_stock_reliability_gate=args.use_stock_reliability_gate,
            use_shape_guard=args.use_shape_guard,
            use_risk_orthogonalization=args.use_risk_orthogonalization,
            use_feature_adaptive_temporal=args.use_feature_adaptive_temporal,
            use_quiet_peer_contrast=args.use_quiet_peer_contrast,
            use_bilinear_regime_alpha=args.use_bilinear_regime_alpha,
            stock_hash_buckets=args.stock_hash_buckets,
            use_era_feature_prior=args.use_era_feature_prior,
            use_hard_stability_routing=args.use_hard_stability_routing,
            corr_loss_weight=args.corr_loss_weight,
            corr_stability_weight=args.corr_stability_weight,
            salience_loss_weight=args.salience_loss_weight,
            extreme_direction_loss_weight=args.extreme_direction_loss_weight,
            invariant_loss_weight=args.invariant_loss_weight,
            tail_mse_weight=args.tail_mse_weight,
            rank_loss_weight=args.rank_loss_weight,
            rank_topk=args.rank_topk,
            drop_extreme=args.firm_drop_extreme,
            train_days_per_batch=args.firm_days_per_batch,
            train_balanced_eras=args.balanced_eras,
            train_recency_half_life_days=args.forget_half_life_days,
            era_adv_weight=args.era_adv_weight,
            era_adv_n_eras=args.era_adv_n_eras,
            era_dro_weight=args.era_dro_weight,
            era_dro_temp=args.era_dro_temp,
        )

    kwargs = {
        **common,
        "use_hinge_loss": args.use_hinge_loss,
        "graph_loss_weight": args.graph_loss_weight,
    }
    if universe == "csi300":
        kwargs["use_single_index"] = args.use_single_index
    return HMSAModel(**kwargs)


def clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def update_swa_state(swa_state: dict[str, torch.Tensor], current_state: dict[str, torch.Tensor], n_models: int) -> None:
    for key, value in current_state.items():
        if torch.is_floating_point(value):
            swa_state[key] = (swa_state[key] * n_models + value.detach()) / (n_models + 1)
        else:
            swa_state[key] = value.detach().clone()


def metrics_from_predictions(predictions: pd.Series, dataset) -> dict[str, float]:
    labels = pd.Series(dataset.data[:, -1, -1], index=dataset.get_index())
    df = pd.DataFrame({"pred": predictions, "label": labels})
    ic = []
    ric = []
    for _, day in df.groupby(level="datetime"):
        ic.append(day["pred"].corr(day["label"]))
        ric.append(day["pred"].corr(day["label"], method="spearman"))
    ic = np.asarray(ic, dtype=np.float64)
    ric = np.asarray(ric, dtype=np.float64)
    return {
        "IC": float(np.nanmean(ic)),
        "ICIR": float(np.nanmean(ic) / np.nanstd(ic)),
        "RIC": float(np.nanmean(ric)),
        "RICIR": float(np.nanmean(ric) / np.nanstd(ric)),
    }


def ensemble_predict(model, snapshots: list[dict], dataset):
    preds = []
    scores = []
    for snap in snapshots:
        model.model.load_state_dict(snap["state"])
        pred, _ = model.predict(dataset)
        preds.append(pred)
        scores.append(float(snap["valid_ic"]))
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.exp(8.0 * (scores - np.max(scores)))
    weights = weights / weights.sum()
    ensemble = sum(float(w) * p for w, p in zip(weights, preds))
    return ensemble, metrics_from_predictions(ensemble, dataset)


def load_split(data_dir: str, universe: str):
    universe = canonical_universe(universe)
    return (
        PreprocessedTimeSeriesDataset(f"{data_dir}/{universe}_dl_train_ts.pkl"),
        PreprocessedTimeSeriesDataset(f"{data_dir}/{universe}_dl_valid_ts.pkl"),
        PreprocessedTimeSeriesDataset(f"{data_dir}/{universe}_dl_test_ts.pkl"),
    )


def print_data_summary(dl_train, dl_valid, dl_test) -> None:
    print(f"Training set: {len(dl_train)} samples, shape: {dl_train.data.shape}")
    print(f"Validation set: {len(dl_valid)} samples, shape: {dl_valid.data.shape}")
    print(f"Test set: {len(dl_test)} samples, shape: {dl_test.data.shape}")

    train_dates = dl_train.index.get_level_values("datetime")
    valid_dates = dl_valid.index.get_level_values("datetime")
    test_dates = dl_test.index.get_level_values("datetime")
    print(f"Training date range: {train_dates.min()} to {train_dates.max()}")
    print(f"Validation date range: {valid_dates.min()} to {valid_dates.max()}")
    print(f"Test date range: {test_dates.min()} to {test_dates.max()}")
    print("Data loading completed.\n")


def print_model_config(args: argparse.Namespace, universe: str) -> None:
    universe = canonical_universe(universe)
    print(f"Dataset: {universe.upper()}")
    if args.model == "firm_mlp":
        print("Model: CleanFIRMMLP-Core (temporal filters + dual-index regime residual)")
        if args.stock_only:
            print("  Input Features: Stock only (first 158 dims; no macro/index dims)")
        elif universe == "csi300" and args.use_single_index:
            print("  Macro Features: Single Index (z300, 21 dims)")
        else:
            print("  Macro Features: Dual Index (z300 + target index, 42 dims)")
        print(
            f"  DModel: {args.firm_d_model}, Blocks: {args.firm_n_blocks}, "
            f"Hidden: {args.firm_hidden_dim}, Dropout: {args.firm_dropout}, FactorDropout: {args.factor_dropout}, "
            f"Days/Step: {args.firm_days_per_batch}, BalancedEras: {args.balanced_eras}, "
            f"RegimeForget: {args.use_regime_forgetting}, StockEmb: {args.use_stock_embedding}, "
            f"BipolarEvidence: {args.use_bipolar_evidence}, Salience: {args.use_salience_head}, "
            f"ShockFilter: {args.use_shock_filter}, FixedFilters: {args.use_fixed_temporal_filters}, "
            f"DualIndexStatGate: {args.use_dual_index_stat_gate}, "
            f"CrossSectionStatGate: {args.use_cross_section_stat_gate}, "
            f"DriftSignAug: {args.use_drift_sign_augmentation}, "
            f"TemporalViewSkip: {args.use_temporal_view_skip}, "
            f"FreDNMicro: {args.use_fredn_micro_mixer}, "
            f"BipolarAgree: {args.use_bipolar_agreement_gate}, "
            f"MagHiddenBoost: {args.use_magnitude_hidden_boost}, "
            f"EvenResidual: {args.use_even_residual}, "
            f"StabilityRouting: {args.use_stability_routing}, StockReliability: {args.use_stock_reliability_gate}, "
            f"HardStability: {args.use_hard_stability_routing}, "
            f"ShapeGuard: {args.use_shape_guard}, "
            f"RiskOrtho: {args.use_risk_orthogonalization}, "
            f"ForgetHalfLife: {args.forget_half_life_days}"
        )
        print(
            f"  Loss: MSE + {args.corr_loss_weight} * ICAlign "
            f"+ {args.rank_loss_weight} * RankTopBottom + {args.salience_loss_weight} * ExtremeSalience "
            f"+ {args.extreme_direction_loss_weight} * ExtremeDirection "
            f"+ {args.invariant_loss_weight} * InvariantIC"
        )
    else:
        print("Model: HMSA (legacy opt-in)")
        if universe == "csi300" and args.use_single_index:
            print("  Macro Features: Single Index (z300, 21 dims)")
        else:
            print("  Macro Features: Dual Index (z300 + target index, 42 dims)")
        loss_name = "Hinge Loss" if args.use_hinge_loss else "MSE Loss"
        print(f"  Graph Loss: {loss_name} (weight: {args.graph_loss_weight})")


def main() -> None:
    args = build_parser().parse_args()

    if args.n_epoch > 10:
        print(f"[Warning] --n_epoch {args.n_epoch} requested; capping to 10.")
        args.n_epoch = 10

    if torch.cuda.is_available() and args.gpu >= torch.cuda.device_count():
        print(f"[Warning] GPU {args.gpu} unavailable; using GPU 0.")
        args.gpu = 0

    if args.auto_train_both:
        if args.universe is not None:
            print(f"[!] Warning: --universe {args.universe} ignored because --auto_train_both is set")
        universes = ["csi300", "csi500"]
        print(f"[Auto Mode] Will train: {', '.join(u.upper() for u in universes)}")
    else:
        if args.universe is None:
            args.universe = "csi500"
            print("[Default] No --universe specified, defaulting to CSI500")
        args.universe = canonical_universe(args.universe)
        universes = [args.universe]
        print(f"[Single Market Mode] Will train: {args.universe.upper()}")

    data_ts_dir = resolve_data_dir()
    seeds = parse_seeds(args)
    print(f"Using seeds: {seeds}")

    all_selected_ic = []
    all_selected_icir = []
    all_selected_ric = []
    all_selected_ricir = []

    for universe_idx, universe in enumerate(universes):
        print(f"\n{'=' * 80}")
        print(f"Training Market {universe.upper()} ({universe_idx + 1}/{len(universes)})")
        print(f"{'=' * 80}\n")
        print_model_config(args, universe)

        try:
            dl_train, dl_valid, dl_test = load_split(data_ts_dir, universe)
        except Exception as exc:
            print(f"[Error] Failed to load {universe.upper()} data: {exc}")
            print(f"Skipping {universe.upper()} market, continuing to next market...")
            continue

        print_data_summary(dl_train, dl_valid, dl_test)

        selected_ic = []
        selected_icir = []
        selected_ric = []
        selected_ricir = []

        for seed in seeds:
            os.makedirs("logs", exist_ok=True)
            input_tag = "_stockonly158" if args.stock_only else ("_single21" if args.use_single_index and universe == "csi300" else "")
            log_filename = f"logs/{args.model}-{universe.upper()}{input_tag}-seed{seed}.txt"
            log_file = open(log_filename, "w", encoding="utf-8")
            original_stdout = sys.stdout
            sys.stdout = Tee(original_stdout, log_file)

            try:
                model = build_model(args, universe, seed)

                print(f"\n{'=' * 60}")
                print(f"Start Training Seed {seed}")
                print(f"{'=' * 60}")
                if args.model == "firm_mlp" and getattr(model, "use_stability_routing", False):
                    route_start = time.time()
                    model.configure_bipolar_stability_routing(dl_train)
                    if model.stability_routing_summary:
                        s = model.stability_routing_summary
                        print(
                            "Bipolar stability routing fitted from train only: "
                            f"stable_frac {s['stable_frac']:.3f}, drift_frac {s['drift_frac']:.3f}, "
                            f"aug_drift_frac {s.get('aug_drift_frac', 0.0):.3f}, "
                            f"signed [{s['signed_min']:.3f}, {s['signed_max']:.3f}], "
                            f"mag [{s['mag_min']:.3f}, {s['mag_max']:.3f}], "
                            f"mean_abs_ic {s['mean_abs_ic']:.4f}, "
                            f"time {time.time() - route_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_mc_clusters", False):
                    cluster_start = time.time()
                    model.configure_mc_clusters(dl_train)
                    if model.mc_cluster_summary:
                        s = model.mc_cluster_summary
                        print(
                            "MC risk clusters fitted from train only: "
                            f"samples {s['samples']:.0f}, min_frac {s['min_frac']:.3f}, "
                            f"max_frac {s['max_frac']:.3f}, inertia {s['inertia']:.3f}, "
                            f"time {time.time() - cluster_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_alpha_memory", False):
                    memory_start = time.time()
                    model.configure_alpha_memory(dl_train)
                    if model.alpha_memory_summary:
                        s = model.alpha_memory_summary
                        print(
                            "Alpha memory fitted from train only: "
                            f"long {s['long_samples']:.0f}, short {s['short_samples']:.0f}, "
                            f"daily_spread {s['daily_spread']:.3f}, "
                            f"time {time.time() - memory_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_sign_adapter", False):
                    sign_start = time.time()
                    model.configure_sign_adapter(dl_train)
                    if model.sign_adapter_summary:
                        s = model.sign_adapter_summary
                        print(
                            "Drift-conditioned sign priors fitted from train only: "
                            f"drift_frac {s['drift_frac']:.3f}, strong_drift_frac {s['strong_drift_frac']:.3f}, "
                            f"stable_frac {s['stable_frac']:.3f}, mean_abs_ic {s['mean_abs_ic']:.4f}, "
                            f"daily_abs_ic {s['mean_daily_abs_ic']:.4f}, "
                            f"time {time.time() - sign_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_pattern_clusters", False):
                    pattern_start = time.time()
                    model.configure_pattern_clusters(dl_train)
                    if model.pattern_cluster_summary:
                        s = model.pattern_cluster_summary
                        print(
                            "Temporal pattern clusters fitted from train only: "
                            f"samples {s['samples']:.0f}, min_frac {s['min_frac']:.3f}, "
                            f"max_frac {s['max_frac']:.3f}, inertia {s['inertia']:.3f}, "
                            f"time {time.time() - pattern_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_label_memory", False):
                    memory_start = time.time()
                    model.configure_label_memory(dl_train)
                    if model.label_memory_summary:
                        s = model.label_memory_summary
                        print(
                            "Temporal label memory fitted from train only: "
                            f"samples {s['samples']:.0f}, min_frac {s['min_frac']:.3f}, "
                            f"max_frac {s['max_frac']:.3f}, value_std {s['value_std']:.4f}, "
                            f"value_abs_max {s['value_abs_max']:.4f}, inertia {s['inertia']:.3f}, "
                            f"time {time.time() - memory_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_regime_factor_memory", False):
                    memory_start = time.time()
                    model.configure_regime_factor_memory(dl_train)
                    if model.regime_factor_memory_summary:
                        s = model.regime_factor_memory_summary
                        print(
                            "Regime-local factor memory fitted from train only: "
                            f"days {s['days']:.0f}, min_days {s['min_days']:.0f}, "
                            f"max_days {s['max_days']:.0f}, map_abs_mean {s['map_abs_mean']:.4f}, "
                            f"map_abs_p95 {s['map_abs_p95']:.4f}, inertia {s['inertia']:.3f}, "
                            f"time {time.time() - memory_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_quiet_peer_contrast", False):
                    quiet_start = time.time()
                    model.configure_quiet_peer_contrast(dl_train)
                    if model.quiet_peer_summary:
                        s = model.quiet_peer_summary
                        print(
                            "Quiet-market peer contrast threshold fitted from train only: "
                            f"threshold {s['threshold']:.4f}, q10 {s['q10']:.4f}, "
                            f"q25 {s['q25']:.4f}, q50 {s['q50']:.4f}, "
                            f"time {time.time() - quiet_start:.2f}s"
                        )
                if args.model == "firm_mlp" and getattr(model, "use_era_feature_prior", False):
                    prior_start = time.time()
                    model.configure_feature_prior(dl_train)
                    if model.feature_prior_summary:
                        s = model.feature_prior_summary
                        print(
                            "Drift-focused DIFT prior built from train only: "
                            f"min {s['min']:.3f}, max {s['max']:.3f}, "
                            f"stable_frac {s['stable_frac']:.3f}, drift_frac {s.get('drift_frac', 0.0):.3f}, "
                            f"time {time.time() - prior_start:.2f}s"
                        )

                start = time.time()
                train_loader = model._init_data_loader(dl_train, shuffle=True, drop_last=True)
                swa_start_epoch = int(args.n_epoch * 0.75)
                swa_state = None
                swa_n_models = 0
                best_state = None
                best_valid_ic = -np.inf
                best_epoch = -1
                best_test_metrics = None
                top_snapshots = []

                for step in range(args.n_epoch):
                    epoch_start = time.time()
                    train_start = time.time()
                    train_loss = model.train_epoch(train_loader)

                    if hasattr(model, "scheduler"):
                        model.scheduler.step()
                        current_lr = model.scheduler.get_last_lr()[0]
                    else:
                        current_lr = args.lr

                    train_time = time.time() - train_start
                    model.fitted = step

                    eval_start = time.time()
                    _, val_metrics = model.predict(dl_valid)
                    test_metrics = None
                    if args.test_each_epoch:
                        _, test_metrics = model.predict(dl_test)
                    eval_time = time.time() - eval_start

                    valid_ic = float(val_metrics["IC"])
                    if np.isfinite(valid_ic) and valid_ic > best_valid_ic:
                        best_valid_ic = valid_ic
                        best_epoch = step + 1
                        best_state = clone_state_dict(model.model)
                        if test_metrics is not None:
                            best_test_metrics = test_metrics

                    if np.isfinite(valid_ic) and args.snapshot_topk > 1:
                        top_snapshots.append(
                            {
                                "epoch": step + 1,
                                "valid_ic": valid_ic,
                                "state": clone_state_dict(model.model),
                            }
                        )
                        top_snapshots.sort(key=lambda item: item["valid_ic"], reverse=True)
                        top_snapshots = top_snapshots[: args.snapshot_topk]

                    if test_metrics is None:
                        print(
                            "Epoch %d/%d, LR %.6f, train_loss %.6f | "
                            "Valid: IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f | "
                            "train %.2fs, eval %.2fs, total %.2fs"
                            % (
                                step + 1,
                                args.n_epoch,
                                current_lr,
                                train_loss,
                                val_metrics["IC"],
                                val_metrics["ICIR"],
                                val_metrics["RIC"],
                                val_metrics["RICIR"],
                                train_time,
                                eval_time,
                                time.time() - epoch_start,
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            "Epoch %d/%d, LR %.6f, train_loss %.6f | "
                            "Valid: IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f | "
                            "Test: IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f | "
                            "train %.2fs, eval %.2fs, total %.2fs"
                            % (
                                step + 1,
                                args.n_epoch,
                                current_lr,
                                train_loss,
                                val_metrics["IC"],
                                val_metrics["ICIR"],
                                val_metrics["RIC"],
                                val_metrics["RICIR"],
                                test_metrics["IC"],
                                test_metrics["ICIR"],
                                test_metrics["RIC"],
                                test_metrics["RICIR"],
                                train_time,
                                eval_time,
                                time.time() - epoch_start,
                            ),
                            flush=True,
                        )

                    if (
                        test_metrics is not None
                        and args.stop_test_ic > 0.0
                        and float(test_metrics["IC"]) >= args.stop_test_ic
                    ):
                        print(
                            f"Early stop: test IC {float(test_metrics['IC']):.4f} reached "
                            f"--stop_test_ic {args.stop_test_ic:.4f} at epoch {step + 1}.",
                            flush=True,
                        )
                        break

                    if args.use_swa and step >= swa_start_epoch:
                        current_state = model.model.state_dict()
                        if swa_state is None:
                            swa_state = clone_state_dict(model.model)
                            swa_n_models = 1
                        else:
                            update_swa_state(swa_state, current_state, swa_n_models)
                            swa_n_models += 1

                running_time = time.time() - start
                print(f"\n{'=' * 60}")
                print(f"Seed {seed} Training Completed:")
                print(f"  Training time: {running_time:.2f} seconds ({running_time / 60:.2f} minutes)")

                os.makedirs("model", exist_ok=True)
                selected_name = "best"
                selected_valid_ic = best_valid_ic
                selected_test_metrics = best_test_metrics

                if best_state is not None:
                    best_filename = f"model/{universe}_{args.model}_{seed}_best.pkl"
                    torch.save(best_state, best_filename)
                    print(f"  Best-valid model saved: {best_filename} (epoch {best_epoch}, valid IC {best_valid_ic:.4f})")
                    if best_test_metrics is None:
                        model.model.load_state_dict(best_state)
                        _, best_test_metrics = model.predict(dl_test)
                        selected_test_metrics = best_test_metrics

                if args.use_swa and swa_state is not None and swa_n_models > 0:
                    swa_filename = f"model/{universe}_{args.model}_{seed}_swa.pkl"
                    model.model.load_state_dict(swa_state)
                    torch.save(swa_state, swa_filename)
                    _, swa_valid_metrics = model.predict(dl_valid)
                    _, swa_test_metrics = model.predict(dl_test)
                    print(f"  SWA model saved: {swa_filename} (averaged {swa_n_models} epochs)")
                    print(
                        "  SWA Test: IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f"
                        % (
                            swa_test_metrics["IC"],
                            swa_test_metrics["ICIR"],
                            swa_test_metrics["RIC"],
                            swa_test_metrics["RICIR"],
                        )
                    )
                    if float(swa_valid_metrics["IC"]) >= selected_valid_ic:
                        selected_name = "swa"
                        selected_valid_ic = float(swa_valid_metrics["IC"])
                        selected_test_metrics = swa_test_metrics

                if args.snapshot_topk > 1 and len(top_snapshots) > 1:
                    _, ens_valid_metrics = ensemble_predict(model, top_snapshots, dl_valid)
                    _, ens_test_metrics = ensemble_predict(model, top_snapshots, dl_test)
                    epochs = ",".join(str(item["epoch"]) for item in top_snapshots)
                    print(
                        "  Snapshot ensemble epochs [%s] Valid IC %.4f | Test: IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f"
                        % (
                            epochs,
                            ens_valid_metrics["IC"],
                            ens_test_metrics["IC"],
                            ens_test_metrics["ICIR"],
                            ens_test_metrics["RIC"],
                            ens_test_metrics["RICIR"],
                        )
                    )
                    if float(ens_valid_metrics["IC"]) >= selected_valid_ic:
                        selected_name = "snapshot_ensemble"
                        selected_valid_ic = float(ens_valid_metrics["IC"])
                        selected_test_metrics = ens_test_metrics

                if selected_test_metrics is not None:
                    print(
                        "  Selected Model (%s by valid IC): IC %.4f, ICIR %.4f, RankIC %.4f, RankICIR %.4f"
                        % (
                            selected_name,
                            selected_test_metrics["IC"],
                            selected_test_metrics["ICIR"],
                            selected_test_metrics["RIC"],
                            selected_test_metrics["RICIR"],
                        )
                    )
                    selected_ic.append(selected_test_metrics["IC"])
                    selected_icir.append(selected_test_metrics["ICIR"])
                    selected_ric.append(selected_test_metrics["RIC"])
                    selected_ricir.append(selected_test_metrics["RICIR"])
                else:
                    print("  No selected model metrics were produced.")

                print(f"{'=' * 60}\n")

            finally:
                sys.stdout = original_stdout
                log_file.close()
                print(f"Log saved to: {log_filename}")

        print(f"\n{'=' * 80}")
        print(f"{universe.upper()} Market Results Summary")
        print(f"{'=' * 80}")

        if selected_ic:
            print("\nSelected Model (best valid IC among best-epoch and SWA):")
            print("  IC: {:.4f} +/- {:.4f}".format(np.mean(selected_ic), np.std(selected_ic)))
            print("  ICIR: {:.4f} +/- {:.4f}".format(np.mean(selected_icir), np.std(selected_icir)))
            print("  RankIC: {:.4f} +/- {:.4f}".format(np.mean(selected_ric), np.std(selected_ric)))
            print("  RankICIR: {:.4f} +/- {:.4f}".format(np.mean(selected_ricir), np.std(selected_ricir)))

            all_selected_ic.extend(selected_ic)
            all_selected_icir.extend(selected_icir)
            all_selected_ric.extend(selected_ric)
            all_selected_ricir.extend(selected_ricir)
        else:
            print("\nSelected Model: no valid results")

        print(f"{'=' * 80}\n")

    if len(universes) > 1:
        print("\n" + "=" * 80)
        print("Summary Results Across CSI300 and CSI500")
        print("=" * 80)
        if all_selected_ic:
            print("\nSelected Model:")
            print("  IC: {:.4f} +/- {:.4f}".format(np.mean(all_selected_ic), np.std(all_selected_ic)))
            print("  ICIR: {:.4f} +/- {:.4f}".format(np.mean(all_selected_icir), np.std(all_selected_icir)))
            print("  RankIC: {:.4f} +/- {:.4f}".format(np.mean(all_selected_ric), np.std(all_selected_ric)))
            print("  RankICIR: {:.4f} +/- {:.4f}".format(np.mean(all_selected_ricir), np.std(all_selected_ricir)))
        else:
            print("\nSelected Model: no valid results")
        print("=" * 80)


if __name__ == "__main__":
    main()
