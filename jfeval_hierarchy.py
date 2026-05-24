"""
JF-Eval hierarchy residualizer — reproduces Figure 6(b) from the paper.

The factor stack constructed by ``compute_factors_for_offset`` in
``run_reviewer_p0.py`` is a 6-column tensor of parameter-free price-and-volume
proxies, in column order::

    [market, size, value, momentum, low_vol, beta]

Paper §4.7 reports residualized IC across the hierarchy of factor sets

    F_0 = ∅                                            (Raw)
    F_1 = {MKT}                                        (CAPM-proxy)
    F_2 = F_1 ∪ {SMB, HML}                             (FF3-proxy)
    F_3 = F_2 ∪ {MOM}                                  (FF4-proxy)
    F_4 = F_3 ∪ {low-vol, beta}                        (six-factor style-proxy
                                                         set; equivalent to the
                                                         FF5+Mom+BAB step under
                                                         the price-and-volume
                                                         proxy interpretation
                                                         given in the §4.7
                                                         footnote — RMW/CMA
                                                         require fundamental
                                                         data and are not
                                                         constructible from
                                                         price/volume alone).

This script residualizes saved ``(pred, gt, mask, factors)`` runs against each
nested column subset and reports residualized IC per step, producing the data
that Figure 6(b) plots.

Usage
-----

    python jfeval_hierarchy.py --runs path/to/runs.npz [--ridge 1e-3]

where ``runs.npz`` is the artifact produced by ``run_reviewer_p0.py`` and
contains ``pred``, ``gt``, ``mask``, ``factors`` arrays plus an integer
``model_id`` per ranker.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# Column indices into the 6-column raw factor stack from
# `compute_factors_for_offset` (run_reviewer_p0.py:497):
#   0: market, 1: size, 2: value, 3: momentum, 4: low_vol, 5: beta
HIERARCHY: dict[str, list[int]] = {
    "Raw":          [],
    "CAPM-proxy":   [0],
    "FF3-proxy":    [0, 1, 2],
    "FF4-proxy":    [0, 1, 2, 3],
    "Six-factor":   [0, 1, 2, 3, 4, 5],
}


def residualize_panel(
    y: np.ndarray,
    factors: np.ndarray,
    mask: np.ndarray,
    cols: list[int],
    ridge: float,
) -> np.ndarray:
    """Cross-sectional ridge-OLS residualization (paper Eq. 18).

    For each day t, regress y[:, t] on factors[:, cols, t] with an intercept
    (ridge applied to non-intercept coefficients) over valid stocks; return the
    OLS residuals. If ``cols`` is empty, return y unchanged (the F_0=Raw step).
    """
    if not cols:
        return y.astype(np.float32, copy=True)

    out = np.zeros_like(y, dtype=np.float32)
    T = y.shape[1]
    for t in range(T):
        valid = mask[:, t] > 0.5
        if valid.sum() < len(cols) + 2:
            out[valid, t] = y[valid, t].astype(np.float32)
            continue
        f = factors[valid][:, cols, t].astype(np.float64)
        x = np.column_stack([np.ones(f.shape[0], dtype=np.float64), f])
        target = y[valid, t].astype(np.float64)
        gram = x.T @ x
        penalty = ridge * np.eye(gram.shape[0], dtype=np.float64)
        penalty[0, 0] = 0.0  # do not penalize the intercept
        try:
            coef = np.linalg.solve(gram + penalty, x.T @ target)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(gram + penalty, x.T @ target, rcond=None)
        resid = target - x @ coef
        out[valid, t] = resid.astype(np.float32)
    return out


def daily_cross_sectional_ic(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Per-day Pearson IC averaged over days (paper Eq. 17)."""
    ics: list[float] = []
    for t in range(pred.shape[1]):
        v = mask[:, t] > 0.5
        if v.sum() < 3:
            continue
        p = pred[v, t].astype(np.float64)
        g = gt[v, t].astype(np.float64)
        p = p - p.mean()
        g = g - g.mean()
        denom = np.sqrt((p * p).sum() * (g * g).sum())
        if denom < 1e-12:
            continue
        ics.append(float((p * g).sum() / denom))
    if not ics:
        return float("nan")
    return float(np.mean(ics))


def hierarchy_residualized_ic(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    factors: np.ndarray,
    ridge: float = 1e-3,
) -> dict[str, float]:
    """Compute residualized IC at each step of the JF-Eval hierarchy.

    Returns
    -------
    dict
        Mapping from hierarchy step label ("Raw", "CAPM-proxy", ...) to the
        residualized cross-sectional IC averaged over days, matching the y-axis
        of Figure 6(b).
    """
    out: dict[str, float] = {}
    for step, cols in HIERARCHY.items():
        pred_res = residualize_panel(pred, factors, mask, cols, ridge)
        gt_res = residualize_panel(gt, factors, mask, cols, ridge)
        out[step] = daily_cross_sectional_ic(pred_res, gt_res, mask)
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True,
                        help="NPZ file with pred/gt/mask/factors arrays.")
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=None,
                        help="Optional JSON output path.")
    args = parser.parse_args()

    blob = np.load(args.runs, allow_pickle=True)
    pred = blob["pred"]
    gt = blob["gt"]
    mask = blob["mask"]
    factors = blob["factors"]

    result = hierarchy_residualized_ic(pred, gt, mask, factors, ridge=args.ridge)
    pretty = {step: round(ic, 4) for step, ic in result.items()}
    print(json.dumps(pretty, indent=2))

    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
